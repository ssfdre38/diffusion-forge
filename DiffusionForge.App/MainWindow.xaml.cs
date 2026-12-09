// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-DiffusionForge-Commercial

using System.Collections.ObjectModel;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Controls.Primitives;
using System.Windows.Input;
using System.Windows.Interop;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using System.Windows.Shapes;
using DiffusionForge.Core;
using Microsoft.Win32;
using Path = System.IO.Path;

namespace DiffusionForge.App;

public partial class MainWindow : Window
{
    private sealed record TensorGridRow(string Component, string Dtype, string ShapeText, string Name);
    private sealed record PreviewThumbItem(string FilePath, string Label, BitmapImage Thumbnail);
    private readonly record struct LossPoint(int Step, double Loss);

    private readonly bool _isLoaded;
    private bool _suppressBackendChanged;
    private readonly string _defaultProjectsRoot;
    private readonly List<LossPoint> _lossHistory = new();
    private int _lossViewStart;
    private int _lossViewCount = 300; // 0 = Fit All
    private bool _lossFollowLive = true;
    private bool _lossDragging;
    private double _lossDragStartX;
    private int _lossDragStartIdx;
    private double? _lossHoverX;
    private bool _suppressLossScroll;
    private ColorScopeTelemetry? _latestColorScope;
    private int _scopeLayoutMode; // 0 = Split, 1 = Loss Only, 2 = Color Only
    private string _activeTelemetryPhase = "";
    private int _activeTelemetryStage;
    private readonly ObservableCollection<PreviewThumbItem> _datasetThumbs = new();
    private readonly ObservableCollection<PreviewThumbItem> _genHistory = new();
    private List<TensorGridRow> _allTensors = new();
    private CancellationTokenSource? _trainCts;
    private CancellationTokenSource? _thumbCts;
    private CancellationTokenSource? _captionCts;
    private string _activeTrainProjectDir = "";
    private bool _gracefulStopRequested;
    private bool _lastTrainStoppedCleanly;
    private string? _lastDetectedVlmSummary;
    private DiffusionForgeApiServer? _apiServer;

    public MainWindow()
    {
        InitializeComponent();
        _defaultProjectsRoot = FoundryPaths.GetDefaultProjectsRoot();
        string defaultDir = Path.Combine(_defaultProjectsRoot, "my_image_model");
        ProjectDirBox.Text = defaultDir;
        SyncProjectPaths(defaultDir, "my_image_model");

        ThumbStrip.ItemsSource = _datasetThumbs;
        GenHistoryStrip.ItemsSource = _genHistory;
        _isLoaded = true;
        ApplyCaptionBackendUiState(probeIfVlm: false);
        RefreshBlueprintPreview();
        RefreshCheckpointsList();
    }

    private const int WmGetMinMaxInfo = 0x0024;
    private const uint MonitorDefaultToNearest = 0x00000002;

    [StructLayout(LayoutKind.Sequential)]
    private struct NativePoint { public int X; public int Y; }

    [StructLayout(LayoutKind.Sequential)]
    private struct NativeRect { public int Left, Top, Right, Bottom; }

    [StructLayout(LayoutKind.Sequential)]
    private struct MinMaxInfo
    {
        public NativePoint PtReserved;
        public NativePoint PtMaxSize;
        public NativePoint PtMaxPosition;
        public NativePoint PtMinTrackSize;
        public NativePoint PtMaxTrackSize;
    }

    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Auto)]
    private struct MonitorInfo
    {
        public int CbSize;
        public NativeRect RcMonitor;
        public NativeRect RcWork;
        public uint DwFlags;
    }

    [DllImport("user32.dll")]
    private static extern IntPtr MonitorFromWindow(IntPtr hwnd, uint dwFlags);

    [DllImport("user32.dll", CharSet = CharSet.Auto)]
    private static extern bool GetMonitorInfo(IntPtr hMonitor, ref MonitorInfo lpmi);

    protected override void OnSourceInitialized(EventArgs e)
    {
        base.OnSourceInitialized(e);
        if (PresentationSource.FromVisual(this) is HwndSource source)
        {
            source.AddHook(WndProc);
        }
    }

    private IntPtr WndProc(IntPtr hwnd, int msg, IntPtr wParam, IntPtr lParam, ref bool handled)
    {
        if (msg == WmGetMinMaxInfo)
        {
            ClampMaximizedBoundsToWorkArea(hwnd, lParam);
            handled = true;
        }
        return IntPtr.Zero;
    }

    private void ClampMaximizedBoundsToWorkArea(IntPtr hwnd, IntPtr lParam)
    {
        var mmi = Marshal.PtrToStructure<MinMaxInfo>(lParam);
        IntPtr monitor = MonitorFromWindow(hwnd, MonitorDefaultToNearest);
        if (monitor != IntPtr.Zero)
        {
            var mi = new MonitorInfo { CbSize = Marshal.SizeOf<MonitorInfo>() };
            if (GetMonitorInfo(monitor, ref mi))
            {
                mmi.PtMaxPosition.X = Math.Abs(mi.RcWork.Left - mi.RcMonitor.Left);
                mmi.PtMaxPosition.Y = Math.Abs(mi.RcWork.Top - mi.RcMonitor.Top);
                mmi.PtMaxSize.X = Math.Abs(mi.RcWork.Right - mi.RcWork.Left);
                mmi.PtMaxSize.Y = Math.Abs(mi.RcWork.Bottom - mi.RcWork.Top);
            }
        }

        var dpi = VisualTreeHelper.GetDpi(this);
        if (MinWidth > 0) mmi.PtMinTrackSize.X = (int)Math.Round(MinWidth * dpi.DpiScaleX);
        if (MinHeight > 0) mmi.PtMinTrackSize.Y = (int)Math.Round(MinHeight * dpi.DpiScaleY);

        Marshal.StructureToPtr(mmi, lParam, fDeleteOld: true);
    }

    private async void Window_Loaded(object sender, RoutedEventArgs e)
    {
        RedrawColorScopes();
        string projDir = ProjectDirBox.Text.Trim();
        await Task.WhenAll(
            ProbeEnvQuietAsync(),
            AutoDetectVisionQuietAsync(),
            RefreshSidebarShardsAndMetricsAsync(projDir));
    }

    private void TitleBar_MouseDown(object sender, MouseButtonEventArgs e)
    {
        if (e.ChangedButton == MouseButton.Left)
        {
            if (e.ClickCount == 2) ToggleMaximize();
            else if (WindowState != WindowState.Maximized) DragMove();
        }
    }

    private void Minimize_Click(object sender, RoutedEventArgs e) => WindowState = WindowState.Minimized;
    private void Maximize_Click(object sender, RoutedEventArgs e) => ToggleMaximize();
    private async void Close_Click(object sender, RoutedEventArgs e)
    {
        _trainCts?.Cancel();
        _thumbCts?.Cancel();
        _captionCts?.Cancel();
        if (_apiServer is not null)
        {
            try { await _apiServer.DisposeAsync(); } catch { }
            _apiServer = null;
        }
        Close();
    }

    protected override void OnClosed(EventArgs e)
    {
        _trainCts?.Cancel();
        _thumbCts?.Cancel();
        _captionCts?.Cancel();
        var srv = _apiServer;
        _apiServer = null;
        if (srv is not null)
        {
            try { srv.DisposeAsync().AsTask().Wait(1500); } catch { }
        }
        base.OnClosed(e);
    }

    private void ToggleMaximize() =>
        WindowState = WindowState == WindowState.Maximized ? WindowState.Normal : WindowState.Maximized;

    private void Window_StateChanged(object? sender, EventArgs e)
    {
        bool isMax = WindowState == WindowState.Maximized;
        RootFrameBorder.CornerRadius = isMax ? new CornerRadius(0) : new CornerRadius(8);
        RootFrameBorder.BorderThickness = isMax ? new Thickness(0) : new Thickness(1);
        TitleBarBorder.CornerRadius = isMax ? new CornerRadius(0) : new CornerRadius(8, 8, 0, 0);
        StatusBarBorder.CornerRadius = isMax ? new CornerRadius(0) : new CornerRadius(0, 0, 8, 8);
        MaximizeBtn.Content = isMax ? "\u2750" : "\u25A1";
        MaximizeBtn.ToolTip = isMax ? "Restore Down" : "Maximize";
    }

    private void SetStatus(string text, string hexColor = "#10B981")
    {
        StatusText.Text = text;
        if (ColorConverter.ConvertFromString(hexColor) is Color c)
            StatusDot.Fill = new SolidColorBrush(c);
    }

    private void NavChanged(object sender, RoutedEventArgs e)
    {
        if (!_isLoaded) return;
        TabSetup.Visibility = NavSetup.IsChecked == true ? Visibility.Visible : Visibility.Collapsed;
        TabImages.Visibility = NavImages.IsChecked == true ? Visibility.Visible : Visibility.Collapsed;
        TabTrain.Visibility = NavTrain.IsChecked == true ? Visibility.Visible : Visibility.Collapsed;
        TabGenerate.Visibility = NavGenerate.IsChecked == true ? Visibility.Visible : Visibility.Collapsed;
        TabPackage.Visibility = NavPackage.IsChecked == true ? Visibility.Visible : Visibility.Collapsed;

        if (NavGenerate.IsChecked == true) RefreshCheckpointsList();
    }

    private void GoToImages_Click(object sender, RoutedEventArgs e) => NavImages.IsChecked = true;
    private void GoToTrain_Click(object sender, RoutedEventArgs e) => NavTrain.IsChecked = true;

    private void Window_Drop(object sender, DragEventArgs e)
    {
        if (e.Data.GetDataPresent(DataFormats.FileDrop) &&
            e.Data.GetData(DataFormats.FileDrop) is string[] items &&
            items.Length > 0)
        {
            string first = items[0];
            if (Directory.Exists(first))
            {
                if (File.Exists(Path.Combine(first, "project.json")))
                {
                    LoadProjectFromDir(first);
                }
                else
                {
                    RawImagesDirBox.Text = first;
                    NavImages.IsChecked = true;
                    _ = LoadDatasetThumbnailsAsync(first);
                    SetStatus($"Loaded training images folder: {first}", "#06B6D4");
                }
            }
            else if (File.Exists(first) && (first.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase) || first.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase)))
            {
                NavPackage.IsChecked = true;
                InspectModelPath(first);
            }
        }
    }

    private static void OpenFolderInExplorer(string path)
    {
        try
        {
            string resolved = FoundryPaths.ExpandPath(path);
            Directory.CreateDirectory(resolved);
            Process.Start(new ProcessStartInfo("explorer.exe", resolved) { UseShellExecute = true });
        }
        catch { }
    }

    /// <summary>
    /// Creates a standard Windows OpenFolderDialog safely without injecting SMB UNC CustomPlaces
    /// (which can trigger cross-process Shell COM AppHangXProcB1 deadlocks in elevated sessions).
    /// For mapped NAS / UNC shares, use PickNasFolder (zero-COM async browser).
    /// </summary>
    private static OpenFolderDialog CreateFolderDialog(string title, string? currentPath = null)
    {
        var dlg = new OpenFolderDialog { Title = title };
        if (!string.IsNullOrWhiteSpace(currentPath) && !currentPath.TrimStart().StartsWith(@"\\", StringComparison.Ordinal))
        {
            try
            {
                string trimmed = currentPath.Trim();
                if (trimmed.Length >= 2 && trimmed[1] == ':' && Directory.Exists(trimmed))
                    dlg.InitialDirectory = trimmed;
            }
            catch { }
        }
        return dlg;
    }

    private static OpenFileDialog CreateFileDialog(string title, string filter, string? currentDir = null)
    {
        var dlg = new OpenFileDialog { Title = title, Filter = filter };
        if (!string.IsNullOrWhiteSpace(currentDir) && !currentDir.TrimStart().StartsWith(@"\\", StringComparison.Ordinal))
        {
            try
            {
                string trimmed = currentDir.Trim();
                if (trimmed.Length >= 2 && trimmed[1] == ':' && Directory.Exists(trimmed))
                    dlg.InitialDirectory = trimmed;
            }
            catch { }
        }
        return dlg;
    }

    private string? PickNasFolder(string title, string? currentPath = null)
    {
        var picker = new NasFolderPickerWindow(title, currentPath) { Owner = this };
        return picker.ShowDialog() == true ? picker.SelectedPath : null;
    }

    private void OpenProjectFolder_Click(object sender, RoutedEventArgs e)
    {
        string dir = ProjectDirBox.Text.Trim();
        if (!string.IsNullOrWhiteSpace(dir)) OpenFolderInExplorer(dir);
    }

    private void OpenOutFolder_Click(object sender, RoutedEventArgs e)
    {
        string dir = Path.Combine(ProjectDirBox.Text.Trim(), "out");
        OpenFolderInExplorer(dir);
    }

    private void OpenGalleryFolder_Click(object sender, RoutedEventArgs e)
    {
        string dir = Path.Combine(ProjectDirBox.Text.Trim(), "out", "generated");
        OpenFolderInExplorer(dir);
    }

    // ==================== TAB 1: NEW MODEL & SETUP ====================

    private ScratchDitProfile BuildCurrentProfile()
    {
        FoundryMode mode = ModeHybridRadio.IsChecked == true
            ? FoundryMode.HybridOpenLatent
            : FoundryMode.CleanRoomScratch;

        DitPreset preset =
            PresetTinyRadio.IsChecked == true ? DitPreset.Tiny :
            PresetSmallRadio.IsChecked == true ? DitPreset.Small :
            PresetBaseRadio.IsChecked == true ? DitPreset.Base :
            PresetLargeRadio.IsChecked == true ? DitPreset.Large :
            PresetXlRadio.IsChecked == true ? DitPreset.Xl :
            DitPreset.Micro;

        ComputeTarget backend = SetupBackendBox.SelectedIndex == 1
            ? ComputeTarget.CloudTpuXla
            : ComputeTarget.LocalGpuOrCpu;

        int? vaeChannels = mode == FoundryMode.CleanRoomScratch
            ? (SetupVaeChannelsBox.SelectedIndex == 1 ? 16 : 4)
            : null;

        string name = string.IsNullOrWhiteSpace(ProjectNameBox.Text) ? "my_image_model" : ProjectNameBox.Text.Trim();
        string projDir = string.IsNullOrWhiteSpace(ProjectDirBox.Text) ? Path.GetFullPath("./" + name) : ProjectDirBox.Text.Trim();

        return DitBlueprint.CreatePreset(preset, mode, backend, name, cleanRoomVaeChannels: vaeChannels) with
        {
            ProjectDir = projDir,
            RawImagesDir = RawImagesDirBox.Text.Trim(),
            InjectCalibrationPriors = TrainCalibrationCheck.IsChecked != false,
            SmartAugmentations = TrainSmartAugCheck.IsChecked != false,
            EnableVaePatchGan = TrainPatchGanCheck.IsChecked != false,
            EnableAspectBucketing = TrainAspectBucketCheck.IsChecked != false
        };
    }

    private void SetupConfig_Changed(object sender, EventArgs e)
    {
        if (!_isLoaded) return;
        if (ReferenceEquals(sender, ProjectNameBox))
        {
            string safe = string.IsNullOrWhiteSpace(ProjectNameBox.Text) ? "my_image_model" : ProjectNameBox.Text.Trim();
            string curDir = ProjectDirBox.Text.Trim();
            if (curDir.StartsWith(_defaultProjectsRoot, StringComparison.OrdinalIgnoreCase))
            {
                string nextDir = Path.Combine(_defaultProjectsRoot, safe);
                ProjectDirBox.Text = nextDir;
                SyncProjectPaths(nextDir, safe);
            }
        }
        RefreshBlueprintPreview();
    }

    private void RefreshBlueprintPreview()
    {
        var profile = BuildCurrentProfile();
        var est = DitBlueprint.Estimate(profile);

        SetupKpiParams.Text = $"{est.TotalOwnedParameters / 1_000_000.0:0.0}M";
        SetupKpiGflops.Text = $"{est.GflopsPerImageAt256:0.0} GF";
        SetupKpiFootprint.Text = $"{CheckpointInspector.FormatBytes(est.TrainingStatesBytes)} / {CheckpointInspector.FormatBytes(est.InferenceBf16Bytes)} / {CheckpointInspector.FormatBytes(est.InferenceQ8Bytes)}";
        SetupKpiData.Text = est.RecommendedDatasetGuidance;

        SideModelLbl.Text = profile.ModelName;
        SideModeLbl.Text = profile.Mode == FoundryMode.CleanRoomScratch ? "CLEAN-ROOM" : "HYBRID";
        SideParamsLbl.Text = $"{est.TotalOwnedParameters / 1_000_000.0:0.0}M owned ({profile.Preset})";

        SetupPreviewBox.Text = DitBlueprint.FormatReport(profile, est);
    }

    private void BrowseProjectDir_Click(object sender, RoutedEventArgs e)
    {
        var dlg = CreateFolderDialog("Select Directory for Your Brand-New Model Project", ProjectDirBox.Text);
        if (dlg.ShowDialog(this) == true)
        {
            ProjectDirBox.Text = dlg.FolderName;
            SyncProjectPaths(dlg.FolderName, ProjectNameBox.Text.Trim());
        }
    }

    private void BrowseProjectDirNas_Click(object sender, RoutedEventArgs e)
    {
        string? picked = PickNasFolder("Select Model Project Folder on NAS / Network", ProjectDirBox.Text);
        if (!string.IsNullOrWhiteSpace(picked))
        {
            ProjectDirBox.Text = picked;
            SyncProjectPaths(picked, ProjectNameBox.Text.Trim());
            SetStatus($"Selected NAS project directory: {picked}", "#06B6D4");
        }
    }

    private void OpenProject_Click(object sender, RoutedEventArgs e)
    {
        var dlg = CreateFolderDialog("Open Existing Diffusion Forge Model Project", ProjectDirBox.Text);
        if (dlg.ShowDialog(this) == true)
        {
            LoadProjectFromDir(dlg.FolderName);
        }
    }

    private void LoadProjectFromDir(string dir)
    {
        try
        {
            var profile = DitBlueprint.LoadProject(dir);
            ProjectNameBox.Text = profile.ModelName;
            ProjectDirBox.Text = profile.ProjectDir;
            ModeCleanRoomRadio.IsChecked = profile.Mode == FoundryMode.CleanRoomScratch;
            ModeHybridRadio.IsChecked = profile.Mode == FoundryMode.HybridOpenLatent;
            PresetMicroRadio.IsChecked = profile.Preset == DitPreset.Micro;
            PresetTinyRadio.IsChecked = profile.Preset == DitPreset.Tiny;
            PresetSmallRadio.IsChecked = profile.Preset == DitPreset.Small;
            PresetBaseRadio.IsChecked = profile.Preset == DitPreset.Base;
            PresetLargeRadio.IsChecked = profile.Preset == DitPreset.Large;
            PresetXlRadio.IsChecked = profile.Preset == DitPreset.Xl;
            SetupBackendBox.SelectedIndex = profile.Backend == ComputeTarget.CloudTpuXla ? 1 : 0;
            SetupVaeChannelsBox.SelectedIndex = profile.LatentChannels == 16 ? 1 : 0;
            TrainCalibrationCheck.IsChecked = profile.InjectCalibrationPriors;
            TrainSmartAugCheck.IsChecked = profile.SmartAugmentations;
            TrainPatchGanCheck.IsChecked = profile.EnableVaePatchGan;
            TrainAspectBucketCheck.IsChecked = profile.EnableAspectBucketing;

            if (!string.IsNullOrWhiteSpace(profile.RawImagesDir) && Directory.Exists(profile.RawImagesDir))
            {
                RawImagesDirBox.Text = profile.RawImagesDir;
                _ = LoadDatasetThumbnailsAsync(profile.RawImagesDir);
            }
            SyncProjectPaths(profile.ProjectDir, profile.ModelName);
            RefreshBlueprintPreview();
            RefreshCheckpointsList();
            _ = RefreshSidebarShardsAndMetricsAsync(profile.ProjectDir);
            SetStatus($"Opened model project: {profile.ModelName} ({profile.ProjectDir})", "#10B981");
        }
        catch (Exception ex)
        {
            SetupPreviewBox.Text = $"Could not open project: {ex.Message}";
            SetStatus($"Open project failed: {ex.Message}", "#EF4444");
        }
    }

    private void SyncProjectPaths(string projectDir, string modelName)
    {
        string safe = string.IsNullOrWhiteSpace(modelName) ? "my_image_model" : modelName.Trim();
        ShardsDirBox.Text = Path.Combine(projectDir, "shards");
        PkgSafeTensorsBox.Text = Path.Combine(projectDir, "out", $"{safe}_bundle.safetensors");
        PkgGgufBox.Text = Path.Combine(projectDir, "out", $"{safe}-q8_0.gguf");
    }

    private void InitProject_Click(object sender, RoutedEventArgs e)
    {
        try
        {
            var profile = BuildCurrentProfile();
            var bundle = ScratchDitEmitter.Emit(profile, profile.ProjectDir);
            SyncProjectPaths(bundle.OutputDirectory, bundle.Profile.ModelName);
            SetupPreviewBox.Text =
                $"Created / Updated Model Project: {bundle.OutputDirectory}\nGenerated {bundle.Files.Count} workspace files:\n" +
                string.Join("\n", bundle.Files.Keys.Select(k => $"  - {k}")) +
                "\n\n" + DitBlueprint.FormatReport(bundle.Profile, bundle.Estimate);
            SetStatus($"Model project ready at {bundle.OutputDirectory}. Next: Step 2 (Training Images).", "#10B981");
        }
        catch (Exception ex)
        {
            SetupPreviewBox.Text = $"Project init failed: {ex.Message}";
            SetStatus($"Project init failed: {ex.Message}", "#EF4444");
        }
    }

    private async Task ProbeEnvQuietAsync(bool writeToPreview = false)
    {
        try
        {
            string? dir = Directory.Exists(ProjectDirBox.Text.Trim()) ? ProjectDirBox.Text.Trim() : null;
            var rep = await FoundryRuntime.ProbeEnvironmentAsync(dir);
            UpdateEnvBadge(rep);
            if (writeToPreview)
            {
                SetupPreviewBox.Text =
                    $"ENVIRONMENT DOCTOR\n" +
                    $"  Native C# Compute   : {rep.NativeGpuInfo.DeviceName} [{rep.NativeGpuInfo.Kind}] ({rep.NativeGpuInfo.DriverDetail}) — Zero-Python Ready\n" +
                    $"  Python (Optional)   : {rep.ResolvedPython ?? "(not installed — optional)"} ({rep.PythonVersion})\n" +
                    $"  PyTorch / CUDA      : torch={rep.HasTorch} ({rep.TorchVersion}) | CUDA={rep.CudaAvailable} {rep.GpuName}\n" +
                    $"  PyTorch Packages    : torchvision={rep.HasTorchvision} | safetensors={rep.HasSafetensors} | pillow={rep.HasPillow}\n" +
                    $"  Hybrid Packages     : diffusers={rep.HasDiffusers} | transformers={rep.HasTransformers}\n\n" +
                    $"  {rep.Summary}";
                SetStatus(rep.Summary, rep.IsCleanRoomReady ? "#10B981" : "#F59E0B");
            }
        }
        catch (Exception ex)
        {
            if (writeToPreview) SetupPreviewBox.Text = $"Doctor failed: {ex.Message}";
            if (SideEnvLbl.Text.Contains("Checking", StringComparison.OrdinalIgnoreCase))
            {
                SideEnvLbl.Text = "Env: Click to verify";
                if (EnvBadgeBtn.Template.FindName("EnvPillTxt", EnvBadgeBtn) is TextBlock tb) tb.Text = "Click to check Python/GPU";
            }
        }
    }

    private void SetLiveKernelEnvBadge(string line)
    {
        if (string.IsNullOrWhiteSpace(line) || !line.Contains("[Kernel] Device:", StringComparison.OrdinalIgnoreCase))
            return;
        bool isNativeCuda = line.Contains("Device: CUDA/cuBLAS", StringComparison.OrdinalIgnoreCase);
        bool isNativeVulkan = line.Contains("Device: Vulkan Compute", StringComparison.OrdinalIgnoreCase);
        bool isCuda = line.Contains("Device: CUDA", StringComparison.OrdinalIgnoreCase);
        bool isNative = isNativeCuda || isNativeVulkan || line.Contains("Native C#", StringComparison.OrdinalIgnoreCase);
        string shortLabel = isNativeCuda ? "Native CUDA/cuBLAS (Active)"
            : isNativeVulkan ? "Native Vulkan GPU (Active)"
            : isCuda ? "CUDA Ready (Active)"
            : (isNative ? "Native C# SIMD (Active)" : "CPU Ready (Active)");
        if (isCuda && !isNativeCuda)
        {
            int p0 = line.IndexOf('(');
            int p1 = p0 >= 0 ? line.IndexOf(')', p0 + 1) : -1;
            if (p0 >= 0 && p1 > p0 + 1)
                shortLabel = $"CUDA Ready ({line[(p0 + 1)..p1]})";
        }
        Color dotColor = (isCuda || isNative) ? Color.FromRgb(16, 185, 129) : Color.FromRgb(6, 182, 212);
        SideEnvLbl.Text = $"Env: {shortLabel}";
        if (EnvBadgeBtn.Template.FindName("EnvPillTxt", EnvBadgeBtn) is TextBlock tb) tb.Text = shortLabel;
        if (EnvBadgeBtn.Template.FindName("EnvDot", EnvBadgeBtn) is Ellipse dot) dot.Fill = new SolidColorBrush(dotColor);
    }

    private async Task RefreshSidebarShardsAndMetricsAsync(string projectDir)
    {
        if (string.IsNullOrWhiteSpace(projectDir)) return;
        try
        {
            var (tarCount, history) = await Task.Run(() =>
            {
                string resolved = FoundryPaths.ExpandPath(projectDir);
                string shardsPath = Path.Combine(resolved, "shards");
                int tars = Directory.Exists(shardsPath) ? Directory.GetFiles(shardsPath, "*.tar").Length : 0;
                var hist = FoundryRuntime.LoadMetricsHistory(resolved);
                return (tars, hist);
            });

            if (tarCount > 0)
            {
                SideShardsLbl.Text = $"Shards: {tarCount:N0} .tar";
            }

            if (history.Count > 0 && _trainCts is null)
            {
                var lastEv = history[^1];
                _activeTelemetryPhase = lastEv.Phase;
                _activeTelemetryStage = lastEv.Stage;
                _lossHistory.Clear();
                foreach (var ev in history)
                {
                    if (!ev.Phase.Equals(lastEv.Phase, StringComparison.OrdinalIgnoreCase) || ev.Stage != lastEv.Stage)
                        continue;
                    if (ev.Loss > 0 && double.IsFinite(ev.Loss))
                        _lossHistory.Add(new LossPoint(ev.Step, ev.Loss));
                    if (ev.Color is not null)
                        _latestColorScope = ev.Color;
                }
                _lossFollowLive = true;
                RedrawLossChart();
                RedrawColorScopes();
            }
        }
        catch { }
    }

    private void UpdateEnvBadge(FoundryEnvironmentReport rep)
    {
        string shortLabel = rep.CudaAvailable && rep.IsPyTorchCleanRoomReady
            ? $"CUDA Ready ({rep.GpuName})"
            : rep.NativeGpuInfo.IsGpuAccelerated
                ? $"Native {rep.NativeGpuInfo.Kind} ({rep.NativeGpuInfo.DeviceName})"
                : rep.IsPyTorchCleanRoomReady
                    ? $"Native C# + PyTorch {rep.TorchVersion}"
                    : "Native C# Ready (Zero Python)";
        Color dotColor = ((rep.CudaAvailable && rep.IsPyTorchCleanRoomReady) || rep.NativeGpuInfo.IsGpuAccelerated)
            ? Color.FromRgb(16, 185, 129)
            : Color.FromRgb(6, 182, 212);

        SideEnvLbl.Text = $"Env: {shortLabel}";
        if (EnvBadgeBtn.Template.FindName("EnvPillTxt", EnvBadgeBtn) is TextBlock tb) tb.Text = shortLabel;
        if (EnvBadgeBtn.Template.FindName("EnvDot", EnvBadgeBtn) is Ellipse dot) dot.Fill = new SolidColorBrush(dotColor);
    }

    private async void RunDoctor_Click(object sender, RoutedEventArgs e)
    {
        SetStatus("Probing local Python / PyTorch / CUDA environment...", "#06B6D4");
        await ProbeEnvQuietAsync(writeToPreview: true);
    }

    private async void SetupVenv_Click(object sender, RoutedEventArgs e)
    {
        string dir = ProjectDirBox.Text.Trim();
        if (!File.Exists(Path.Combine(dir, "requirements.txt")))
        {
            InitProject_Click(sender, e);
        }

        try
        {
            SetupVenvBtn.IsEnabled = false;
            SetupPreviewBox.Clear();
            SetStatus($"Setting up isolated project .venv in {dir}...", "#06B6D4");
            var log = new Progress<string>(line =>
            {
                SetupPreviewBox.AppendText(line + Environment.NewLine);
                SetupPreviewBox.ScrollToEnd();
            });
            int rc = await FoundryRuntime.BootstrapProjectVenvAsync(dir, null, log);
            SetStatus(rc == 0 ? $"Isolated project .venv ready in {dir}" : $"venv setup exited with code {rc}", rc == 0 ? "#10B981" : "#EF4444");
            if (rc == 0) await ProbeEnvQuietAsync(writeToPreview: true);
        }
        catch (Exception ex)
        {
            SetupPreviewBox.AppendText($"\nError: {ex.Message}\n");
            SetStatus($"venv setup failed: {ex.Message}", "#EF4444");
        }
        finally
        {
            SetupVenvBtn.IsEnabled = true;
        }
    }

    // ==================== TAB 2: TRAINING IMAGES ====================

    private void BrowseRawImages_Click(object sender, RoutedEventArgs e)
    {
        var dlg = CreateFolderDialog("Select Raw Training Images Folder", RawImagesDirBox.Text);
        if (dlg.ShowDialog(this) == true)
        {
            RawImagesDirBox.Text = dlg.FolderName;
            _ = LoadDatasetThumbnailsAsync(dlg.FolderName);
        }
    }

    private void BrowseRawImagesNas_Click(object sender, RoutedEventArgs e)
    {
        string? picked = PickNasFolder("Select Raw Training Images Folder on NAS / Network", RawImagesDirBox.Text);
        if (!string.IsNullOrWhiteSpace(picked))
        {
            RawImagesDirBox.Text = picked;
            _ = LoadDatasetThumbnailsAsync(picked);
            SetStatus($"Selected NAS images folder: {picked}", "#06B6D4");
        }
    }

    private void BrowseShardsDir_Click(object sender, RoutedEventArgs e)
    {
        var dlg = CreateFolderDialog("Select Output Shards Folder", ShardsDirBox.Text);
        if (dlg.ShowDialog(this) == true) ShardsDirBox.Text = dlg.FolderName;
    }

    private void BrowseShardsDirNas_Click(object sender, RoutedEventArgs e)
    {
        string? picked = PickNasFolder("Select Output Shards Folder on NAS / Network", ShardsDirBox.Text);
        if (!string.IsNullOrWhiteSpace(picked))
        {
            ShardsDirBox.Text = picked;
            SetStatus($"Selected NAS shards folder: {picked}", "#06B6D4");
        }
    }

    private async Task LoadDatasetThumbnailsAsync(string dir)
    {
        _thumbCts?.Cancel();
        _thumbCts = new CancellationTokenSource();
        var token = _thumbCts.Token;

        _datasetThumbs.Clear();
        ThumbEmptyHint.Visibility = Visibility.Visible;
        if (string.IsNullOrWhiteSpace(dir)) return;
        ImagesCountBadge.Text = "Scanning folder...";

        try
        {
            var (totalCount, truncated, loaded) = await Task.Run(() =>
            {
                string resolvedDir = FoundryPaths.ExpandPath(dir);
                if (!Directory.Exists(resolvedDir)) return (0, false, new List<PreviewThumbItem>());

                var items = new List<PreviewThumbItem>();
                int count = 0;
                bool capped = false;
                var sw = Stopwatch.StartNew();

                foreach (string f in FoundryPaths.SafeEnumerateFiles(resolvedDir))
                {
                    if (token.IsCancellationRequested) break;
                    if (Path.GetExtension(f).ToLowerInvariant() is not (".png" or ".jpg" or ".jpeg" or ".webp" or ".bmp"))
                        continue;

                    count++;
                    if (items.Count < 20)
                    {
                        try
                        {
                            var bmp = LoadThumbnailUnlocked(f, 96);
                            items.Add(new PreviewThumbItem(f, Path.GetFileName(f), bmp));
                        }
                        catch { }
                    }

                    // Keep NAS/SMB previews snappy: cap preview count scan once 20 thumbs are ready & 2.5s or 5,000 files elapsed
                    if (items.Count >= 20 && (count >= 5000 || sw.ElapsedMilliseconds > 2500))
                    {
                        capped = true;
                        break;
                    }
                }
                return (count, capped, items);
            }, token);

            if (token.IsCancellationRequested) return;
            foreach (var item in loaded) _datasetThumbs.Add(item);
            ThumbEmptyHint.Visibility = loaded.Count > 0 ? Visibility.Collapsed : Visibility.Visible;
            string plus = truncated ? "+" : "";
            ImagesCountBadge.Text = totalCount > 0 ? $"Found {totalCount:N0}{plus} images (previewing {loaded.Count})" : "No images found";
            SideShardsLbl.Text = $"Images: {totalCount:N0}{plus} in raw folder";
        }
        catch (OperationCanceledException) { }
        catch (Exception ex)
        {
            ImagesCountBadge.Text = $"Scan error: {ex.Message}";
        }
    }

    private async void FallbackCaptions_Click(object sender, RoutedEventArgs e)
    {
        string rawInput = RawImagesDirBox.Text.Trim();
        if (string.IsNullOrWhiteSpace(rawInput))
        {
            ImagesLogBox.Text = "Select an existing Raw Training Images Folder first.";
            return;
        }
        try
        {
            SetStatus("Scanning folder & generating filename captions...", "#06B6D4");
            var (written, skipped) = await DatasetFoundry.GenerateFallbackCaptionsAsync(rawInput, overwriteExisting: CaptionOverwriteCheck.IsChecked == true);
            ImagesLogBox.AppendText($"[Captions] Auto-generated {written:N0} filename/folder .txt captions (skipped {skipped:N0} existing).\n");
            SetStatus($"Generated {written:N0} filename captions cleanly.", "#10B981");
        }
        catch (Exception ex)
        {
            ImagesLogBox.AppendText($"[Error] {ex.Message}\n");
            SetStatus($"Fallback captioning failed: {ex.Message}", "#EF4444");
        }
    }

    private async void RunCurate_Click(object sender, RoutedEventArgs e)
    {
        try
        {
            string rawInput = RawImagesDirBox.Text.Trim();
            if (string.IsNullOrWhiteSpace(rawInput))
            {
                ImagesLogBox.Text = "Select an existing Raw Training Images Folder first.";
                return;
            }
            string shardsDir = string.IsNullOrWhiteSpace(ShardsDirBox.Text)
                ? Path.Combine(ProjectDirBox.Text.Trim(), "shards")
                : ShardsDirBox.Text.Trim();
            ShardsDirBox.Text = shardsDir;

            int res = CurateResBox.SelectedIndex switch { 0 => 128, 2 => 512, 3 => 1024, _ => 256 };
            int minSide = int.TryParse(CurateMinSideBox.Text, CultureInfo.InvariantCulture, out int ms) ? ms : 128;
            int shardSize = int.TryParse(CurateShardSizeBox.Text, CultureInfo.InvariantCulture, out int ss) ? ss : 1000;

            RunCurateBtn.IsEnabled = false;
            ImagesLogBox.Clear();
            SetStatus("Auditing & packing training images into POSIX .tar shards...", "#06B6D4");
            var progress = new Progress<string>(msg =>
            {
                if (ImagesLogBox.Text.Length > 140_000) ImagesLogBox.Text = ImagesLogBox.Text[^70_000..];
                ImagesLogBox.AppendText(msg + Environment.NewLine);
                ImagesLogBox.ScrollToEnd();
            });

            var summary = await DatasetFoundry.CurateAndShardAsync(new DatasetFoundryOptions
            {
                InputDirectory = rawInput,
                OutputShardsDirectory = shardsDir,
                TargetResolution = res,
                MinShortSide = minSide,
                SamplesPerShard = shardSize,
                DeduplicateSha256 = CurateDedupeCheck.IsChecked == true,
                RequireCaption = CurateRequireCapCheck.IsChecked == true
            }, progress);

            ImagesLogBox.AppendText($"\nSHARDING COMPLETE: {summary.KeptSamples:N0} / {summary.TotalFilesScanned:N0} kept ({summary.CaptionedSamples:N0} captioned) -> {summary.Shards.Count:N0} POSIX .tar shards ({CheckpointInspector.FormatBytes(summary.TotalPackedBytes)})\n");
            ImagesLogBox.AppendText($"Rejected: corrupt={summary.RejectedCorrupt}, animated={summary.RejectedAnimatedOrUnsupported}, lowRes={summary.RejectedLowRes}, aspect={summary.RejectedExtremeAspect}, dupes={summary.RejectedDuplicates}, noCap={summary.RejectedMissingCaption}\n");
            SideShardsLbl.Text = $"Shards: {summary.KeptSamples:N0} imgs ({summary.Shards.Count} .tar)";
            SetStatus($"Packed {summary.KeptSamples:N0} training images into {summary.Shards.Count:N0} shards. Next: Step 3 (Train).", "#10B981");
        }
        catch (Exception ex)
        {
            ImagesLogBox.AppendText($"\nError: {ex.Message}\n");
            SetStatus($"Sharding failed: {ex.Message}", "#EF4444");
        }
        finally
        {
            RunCurateBtn.IsEnabled = true;
        }
    }

    private bool IsWd14Backend => CaptionBackendBox.SelectedIndex == 0;

    private Wd14TaggerOptions BuildWd14Options() => new()
    {
        ModelId = Wd14OnnxTagger.ResolveModelId(CaptionModelBox.SelectedItem as string),
        GeneralThreshold = double.TryParse(Wd14ThresholdBox.Text, NumberStyles.Float, CultureInfo.InvariantCulture, out double th)
            ? Math.Clamp(th, 0.05, 0.99)
            : 0.35,
        MaxTags = int.TryParse(Wd14MaxTagsBox.Text, NumberStyles.Integer, CultureInfo.InvariantCulture, out int mt)
            ? Math.Clamp(mt, 1, 200)
            : 45,
        TriggerWord = string.IsNullOrWhiteSpace(Wd14PrefixBox.Text) ? null : Wd14PrefixBox.Text.Trim(),
        IncludeRating = Wd14RatingCheck.IsChecked == true,
        OverwriteExisting = CaptionOverwriteCheck.IsChecked == true
    };

    private VisionCaptionOptions BuildCaptionOptions() => new()
    {
        EndpointUrl = string.IsNullOrWhiteSpace(CaptionEndpointBox.Text) ? "http://127.0.0.1:11434" : CaptionEndpointBox.Text.Trim(),
        ModelName = CaptionModelBox.SelectedItem is string m && !string.IsNullOrWhiteSpace(m) ? m.Trim() : "auto",
        Style = CaptionStyleBox.SelectedIndex == 1 ? FoundryCaptionStyle.ShortTags : FoundryCaptionStyle.DenseProse,
        OverwriteExisting = CaptionOverwriteCheck.IsChecked == true
    };

    private void ApplyCaptionBackendUiState(bool probeIfVlm)
    {
        if (IsWd14Backend)
        {
            Wd14OptionsPanel.Visibility = Visibility.Visible;
            VlmEndpointPanel.Visibility = Visibility.Collapsed;
            VlmStylePanel.Visibility = Visibility.Collapsed;
            RunCaptionBtn.Content = "WD14 ONNX Tag Folder";

            var labels = Wd14OnnxTagger.Presets.Select(p => p.Label).ToList();
            CaptionModelBox.ItemsSource = labels;
            CaptionModelBox.SelectedIndex = 0;

            var env = Wd14OnnxTagger.GetEnvironmentStatus();
            string vlmSuffix = string.IsNullOrWhiteSpace(_lastDetectedVlmSummary) ? "" : $" • {_lastDetectedVlmSummary}";
            VisionStatusBadge.Text = env.Summary + vlmSuffix;
            VisionStatusBadge.Foreground = new SolidColorBrush(env.IsVenvPresent
                ? Color.FromRgb(52, 211, 153)
                : Color.FromRgb(34, 211, 238));
            return;
        }

        Wd14OptionsPanel.Visibility = Visibility.Collapsed;
        VlmEndpointPanel.Visibility = Visibility.Visible;
        VlmStylePanel.Visibility = Visibility.Visible;
        RunCaptionBtn.Content = "Vision Caption Folder";

        string? url = CaptionBackendBox.SelectedIndex switch
        {
            1 => "http://127.0.0.1:11434",
            2 => "http://127.0.0.1:11436",
            3 => "http://127.0.0.1:8080",
            4 => "http://127.0.0.1:1234",
            _ => null
        };
        if (url is not null)
        {
            CaptionEndpointBox.Text = url;
        }
        if (probeIfVlm && !string.IsNullOrWhiteSpace(CaptionEndpointBox.Text))
        {
            _ = ProbeVisionEndpointAsync(CaptionEndpointBox.Text.Trim(), logToBox: false);
        }
    }

    private void CaptionBackend_Changed(object sender, SelectionChangedEventArgs e)
    {
        if (!_isLoaded || _suppressBackendChanged) return;
        ApplyCaptionBackendUiState(probeIfVlm: true);
    }

    private async void AutoDetectVision_Click(object sender, RoutedEventArgs e) =>
        await AutoDetectVisionQuietAsync(logToBox: true);

    private async Task AutoDetectVisionQuietAsync(bool logToBox = false)
    {
        try
        {
            var wdEnv = Wd14OnnxTagger.GetEnvironmentStatus();
            var detected = await VisionShardCaptioner.AutoDetectEndpointAsync();
            _lastDetectedVlmSummary = detected is not null ? $"{detected.ProviderName} live ({detected.Models.Count})" : null;

            // On silent startup: prefer Local WD14 ONNX when its venv is already installed (250x faster on CPU, zero OOM).
            if (!logToBox && wdEnv.IsVenvPresent)
            {
                _suppressBackendChanged = true;
                try { CaptionBackendBox.SelectedIndex = 0; } finally { _suppressBackendChanged = false; }
                ApplyCaptionBackendUiState(probeIfVlm: false);
                return;
            }

            if (detected is null)
            {
                if (!logToBox)
                {
                    _suppressBackendChanged = true;
                    try { CaptionBackendBox.SelectedIndex = 0; } finally { _suppressBackendChanged = false; }
                    ApplyCaptionBackendUiState(probeIfVlm: false);
                    return;
                }

                VisionStatusBadge.Text = "No local Vision server found (use Local WD14 ONNX or start Ollama)";
                VisionStatusBadge.Foreground = new SolidColorBrush(Color.FromRgb(245, 158, 11));
                PopulateVisionModels(Array.Empty<string>());
                ImagesLogBox.Text = "No local Vision LLM detected on :11436 (Haven), :11434 (Ollama), or :8080 (llama-server).\nSwitch Backend to 'Local WD14 ONNX (Fast CPU/GPU)', start Ollama/Haven, or click 'Filenames (Zero Server)'.";
                return;
            }

            _suppressBackendChanged = true;
            try
            {
                CaptionEndpointBox.Text = detected.EndpointUrl;
                CaptionBackendBox.SelectedIndex = detected.EndpointUrl switch
                {
                    "http://127.0.0.1:11434" => 1,
                    "http://127.0.0.1:11436" => 2,
                    "http://127.0.0.1:8080" => 3,
                    "http://127.0.0.1:1234" => 4,
                    _ => 5
                };
            }
            finally
            {
                _suppressBackendChanged = false;
            }
            ApplyCaptionBackendUiState(probeIfVlm: false);
            PopulateVisionModels(detected.Models);
            VisionStatusBadge.Text = $"{detected.ProviderName} live ({detected.Models.Count} models)";
            VisionStatusBadge.Foreground = new SolidColorBrush(Color.FromRgb(52, 211, 153));

            if (logToBox)
            {
                ImagesLogBox.Text = $"Auto-Detected Vision Server: {detected.ProviderName} ({detected.EndpointUrl}) | {detected.Models.Count} models\nTop Models (vision-ranked first):\n" +
                                    string.Join("\n", detected.Models.Take(20).Select(m => $"  - {m}"));
            }
        }
        catch (Exception ex)
        {
            if (logToBox) ImagesLogBox.Text = $"Auto-detect error: {ex.Message}";
        }
    }

    private async void ProbeVision_Click(object sender, RoutedEventArgs e) =>
        await ProbeVisionEndpointAsync(CaptionEndpointBox.Text.Trim(), logToBox: true);

    private async Task ProbeVisionEndpointAsync(string url, bool logToBox)
    {
        try
        {
            var (vision, models) = await VisionShardCaptioner.DiscoverVisionModelsAsync(url);
            if (IsWd14Backend) return; // User switched back to WD14 while probe was in flight.
            PopulateVisionModels(models);
            if (models.Count > 0 || vision)
            {
                VisionStatusBadge.Text = $"Connected ({models.Count} models)";
                VisionStatusBadge.Foreground = new SolidColorBrush(Color.FromRgb(52, 211, 153));
            }
            else
            {
                VisionStatusBadge.Text = $"No response from {url}";
                VisionStatusBadge.Foreground = new SolidColorBrush(Color.FromRgb(245, 158, 11));
            }

            if (logToBox)
            {
                ImagesLogBox.Text = $"Vision Server: {url} | /health vision={vision} | found={models.Count}\nModels (vision-ranked first):\n" +
                                    (models.Count == 0
                                        ? "  (none found — switch Backend to Local WD14 ONNX or Ollama :11434)"
                                        : string.Join("\n", models.Take(30).Select(m => $"  - {m}")));
            }
        }
        catch (Exception ex)
        {
            if (IsWd14Backend) return;
            VisionStatusBadge.Text = "Probe failed";
            VisionStatusBadge.Foreground = new SolidColorBrush(Color.FromRgb(239, 68, 68));
            if (logToBox) ImagesLogBox.Text = $"Probe error: {ex.Message}";
        }
    }

    private void PopulateVisionModels(IReadOnlyList<string> models)
    {
        var items = new List<string>();
        if (models.Count > 0)
        {
            items.AddRange(models);
        }
        else
        {
            items.Add("auto");
        }
        CaptionModelBox.ItemsSource = items;
        CaptionModelBox.SelectedIndex = 0;
    }

    private async void TestCaptionImage_Click(object sender, RoutedEventArgs e)
    {
        var dlg = CreateFileDialog("Select Test Image to Caption", "Images (*.png;*.jpg;*.jpeg;*.webp;*.bmp)|*.png;*.jpg;*.jpeg;*.webp;*.bmp", RawImagesDirBox.Text);
        if (dlg.ShowDialog(this) != true) return;
        try
        {
            TestCaptionBtn.IsEnabled = false;
            RunCaptionBtn.IsEnabled = false;
            ImagesLogBox.Clear();

            if (IsWd14Backend)
            {
                var wdOpts = BuildWd14Options();
                SetStatus($"Running Local WD14 ONNX on {Path.GetFileName(dlg.FileName)}...", "#06B6D4");
                var status = new Progress<string>(msg =>
                {
                    ImagesLogBox.AppendText(msg + Environment.NewLine);
                    ImagesLogBox.ScrollToEnd();
                });
                var prev = await Wd14OnnxTagger.TestSingleImageAsync(dlg.FileName, wdOpts, status);
                ImagesLogBox.AppendText(
                    $"\nWD14 ONNX Preview ({prev.ResolvedModel} | {prev.ElapsedMs} ms):\n" +
                    (string.IsNullOrWhiteSpace(prev.RawOutput) ? "" : $"{prev.RawOutput}\n\n") +
                    $"Final .txt Caption:\n{prev.CleanedCaption}\n");
                ImagesLogBox.ScrollToEnd();
                ApplyCaptionBackendUiState(probeIfVlm: false);
                SetStatus($"WD14 ONNX tagged preview in {prev.ElapsedMs} ms.", "#10B981");
            }
            else
            {
                SetStatus($"Captioning preview {Path.GetFileName(dlg.FileName)}...", "#06B6D4");
                var prev = await VisionShardCaptioner.TestSingleImageAsync(dlg.FileName, BuildCaptionOptions());
                ImagesLogBox.Text = $"Vision Preview ({prev.ResolvedModel} | {prev.ElapsedMs} ms):\n\n{prev.CleanedCaption}";
                SetStatus($"Preview caption finished in {prev.ElapsedMs} ms.", "#10B981");
            }
        }
        catch (Exception ex)
        {
            ImagesLogBox.AppendText($"\nPreview failed: {ex.Message}\n");
            SetStatus($"Preview failed: {ex.Message}", "#EF4444");
        }
        finally
        {
            TestCaptionBtn.IsEnabled = true;
            RunCaptionBtn.IsEnabled = true;
        }
    }

    private async void RunCaptionDir_Click(object sender, RoutedEventArgs e)
    {
        string rawInput = RawImagesDirBox.Text.Trim();
        if (string.IsNullOrWhiteSpace(rawInput))
        {
            ImagesLogBox.Text = "Select an existing Raw Training Images Folder first.";
            return;
        }

        _captionCts?.Cancel();
        _captionCts = new CancellationTokenSource();
        var token = _captionCts.Token;

        try
        {
            RunCaptionBtn.IsEnabled = false;
            TestCaptionBtn.IsEnabled = false;
            StopCaptionBtn.IsEnabled = true;
            ImagesLogBox.Clear();

            var progress = new Progress<string>(msg =>
            {
                if (ImagesLogBox.Text.Length > 140_000) ImagesLogBox.Text = ImagesLogBox.Text[^70_000..];
                ImagesLogBox.AppendText(msg + Environment.NewLine);
                ImagesLogBox.ScrollToEnd();
            });

            VisionCaptionBatchSummary summary;
            if (IsWd14Backend)
            {
                SetStatus("Running Local WD14 ONNX batch tagging...", "#06B6D4");
                summary = await Wd14OnnxTagger.TagDirectoryAsync(rawInput, BuildWd14Options(), progress, token);
                ImagesLogBox.AppendText($"\nWD14 ONNX Tagging Done ({summary.ResolvedModel}): written={summary.Captioned:N0}, skipped={summary.SkippedExisting:N0}, failed={summary.Failed:N0}\n");
                ApplyCaptionBackendUiState(probeIfVlm: false);
                SetStatus($"WD14 ONNX tagged {summary.Captioned:N0} images cleanly.", "#10B981");
            }
            else
            {
                SetStatus("Running Vision LLM batch captioning...", "#06B6D4");
                summary = await VisionShardCaptioner.CaptionDirectoryAsync(rawInput, BuildCaptionOptions(), progress, token);
                ImagesLogBox.AppendText($"\nVision Captioning Done ({summary.ResolvedModel}): written={summary.Captioned:N0}, skipped={summary.SkippedExisting:N0}, refused={summary.SkippedRefusals:N0}, failed={summary.Failed:N0}\n");
                SetStatus($"Captioned {summary.Captioned:N0} images cleanly.", "#10B981");
            }
            ImagesLogBox.ScrollToEnd();
        }
        catch (OperationCanceledException)
        {
            ImagesLogBox.AppendText("\n[Cancelled] Batch tagging/captioning stopped by user.\n");
            SetStatus("Batch captioning cancelled.", "#F59E0B");
        }
        catch (Exception ex)
        {
            ImagesLogBox.AppendText($"\nError: {ex.Message}\n");
            SetStatus($"Captioning failed: {ex.Message}", "#EF4444");
        }
        finally
        {
            RunCaptionBtn.IsEnabled = true;
            TestCaptionBtn.IsEnabled = true;
            StopCaptionBtn.IsEnabled = false;
        }
    }

    private void StopCaption_Click(object sender, RoutedEventArgs e)
    {
        _captionCts?.Cancel();
        StopCaptionBtn.IsEnabled = false;
        SetStatus("Stopping batch captioning...", "#F59E0B");
    }

    // ==================== TAB 3: TRAIN FROM SCRATCH ====================

    private async void StartTrain_Click(object sender, RoutedEventArgs e)
    {
        string projDir = ProjectDirBox.Text.Trim();
        var currentProfile = BuildCurrentProfile();

        (string phase, int stage) = TrainPhaseBox.SelectedIndex switch
        {
            1 => ("vae", 1),
            2 => ("dit", 1),
            3 => ("dit", 2),
            4 => ("dit", 3),
            5 => ("precache", 1),
            _ => ("all", 1)
        };
        TrainingEnginePreference engine = TrainEngineBox.SelectedIndex switch
        {
            1 => TrainingEnginePreference.NativeCSharp,
            2 => TrainingEnginePreference.PyTorchKernel,
            _ => TrainingEnginePreference.Auto
        };
        int maxSteps = int.TryParse(TrainStepsOverrideBox.Text, CultureInfo.InvariantCulture, out int ms) ? ms : 0;
        bool synthetic = TrainSyntheticCheck.IsChecked == true;
        bool useCalibration = TrainCalibrationCheck.IsChecked != false;
        bool useSmartAug = TrainSmartAugCheck.IsChecked != false;
        bool usePatchGan = TrainPatchGanCheck.IsChecked != false;
        bool useAspectBucket = TrainAspectBucketCheck.IsChecked != false;
        string? shardsOverride = string.IsNullOrWhiteSpace(ShardsDirBox.Text) ? null : ShardsDirBox.Text.Trim();
        string? rawOverride = string.IsNullOrWhiteSpace(RawImagesDirBox.Text) ? null : RawImagesDirBox.Text.Trim();
        string? valPrompt = string.IsNullOrWhiteSpace(TrainValPromptBox.Text) ? null : TrainValPromptBox.Text.Trim();

        _lossHistory.Clear();
        _lossViewStart = 0;
        _lossViewCount = 300;
        _lossFollowLive = true;
        _lossHoverX = null;
        _latestColorScope = null;
        _activeTelemetryPhase = "";
        _activeTelemetryStage = 0;
        RedrawLossChart();
        RedrawColorScopes();
        TrainLogBox.Clear();
        TrainProgressBar.Value = 0;
        LiveStepLbl.Text = "Preparing...";
        StartTrainBtn.IsEnabled = false;
        StopTrainBtn.Content = "Stop";
        StopTrainBtn.IsEnabled = true;
        _activeTrainProjectDir = projDir;
        _gracefulStopRequested = false;
        _lastTrainStoppedCleanly = false;
        _trainCts = new CancellationTokenSource();
        var token = _trainCts.Token;
        SetStatus($"Preparing & starting training ({phase})...", "#06B6D4");

        var log = new Progress<string>(line =>
        {
            if (TrainLogBox.Text.Length > 140_000)
            {
                TrainLogBox.Text = TrainLogBox.Text[^70_000..];
            }
            TrainLogBox.AppendText(line + Environment.NewLine);
            TrainLogBox.ScrollToEnd();
            SetLiveKernelEnvBadge(line);
        });
        var telemetry = new Progress<TrainingTelemetryEvent>(HandleTelemetry);

        try
        {
            // Ensure project.json & train_kernel.py exist off the UI thread (safe even for NAS project dirs)
            // and load any persisted metrics.jsonl history so resuming keeps the full loss curve!
            List<TrainingTelemetryEvent> priorHistory = await Task.Run(() =>
            {
                string resolvedProj = FoundryPaths.ExpandPath(projDir);
                if (!File.Exists(Path.Combine(resolvedProj, "project.json")))
                {
                    ScratchDitEmitter.Emit(currentProfile, resolvedProj);
                }
                return synthetic ? new List<TrainingTelemetryEvent>() : FoundryRuntime.LoadMetricsHistory(resolvedProj);
            }, token);

            if (priorHistory.Count > 0)
            {
                var lastEv = priorHistory[^1];
                _activeTelemetryPhase = lastEv.Phase;
                _activeTelemetryStage = lastEv.Stage;
                foreach (var pev in priorHistory)
                {
                    if (!pev.Phase.Equals(lastEv.Phase, StringComparison.OrdinalIgnoreCase) || pev.Stage != lastEv.Stage)
                        continue;
                    if (pev.Loss > 0 && double.IsFinite(pev.Loss))
                        _lossHistory.Add(new LossPoint(pev.Step, pev.Loss));
                    if (pev.Color is not null)
                        _latestColorScope = pev.Color;
                }
                RedrawLossChart();
                RedrawColorScopes();
            }

            int rc = await FoundryRuntime.RunTrainingAsync(new TrainingRunOptions
            {
                ProjectDirectory = projDir,
                Phase = phase,
                Stage = stage,
                Engine = engine,
                SyntheticSmokeTest = synthetic,
                MaxStepsOverride = maxSteps,
                ShardsDirOverride = shardsOverride,
                RawImagesDirOverride = rawOverride,
                ValidationPrompt = valPrompt,
                InjectCalibrationPriorsOverride = useCalibration,
                SmartAugmentationsOverride = useSmartAug,
                EnableVaePatchGanOverride = usePatchGan,
                EnableAspectBucketingOverride = useAspectBucket
            }, log, telemetry, token);

            RefreshCheckpointsList();
            if (_lastTrainStoppedCleanly)
            {
                SetStatus("Training paused cleanly — resumable checkpoint saved! Click Start Training to resume.", "#F59E0B");
            }
            else
            {
                SetStatus(rc == 0
                    ? "Training complete! Jump to Step 4 (Generate & Test) or Step 5 (Package & Export)."
                    : $"Training exited with code {rc}.", rc == 0 ? "#10B981" : "#F59E0B");
            }
        }
        catch (OperationCanceledException)
        {
            TrainLogBox.AppendText("\n[Train] Force-stopped by user.\n");
            SetStatus("Training force-stopped by user.", "#F59E0B");
        }
        catch (Exception ex)
        {
            TrainLogBox.AppendText($"\n[Train Error] {ex.Message}\n");
            SetStatus($"Training failed: {ex.Message}", "#EF4444");
        }
        finally
        {
            StartTrainBtn.IsEnabled = true;
            StopTrainBtn.Content = "Stop";
            StopTrainBtn.IsEnabled = false;
            _gracefulStopRequested = false;
            _trainCts?.Dispose();
            _trainCts = null;
        }
    }

    private void StopTrain_Click(object sender, RoutedEventArgs e)
    {
        if (!_gracefulStopRequested)
        {
            _gracefulStopRequested = true;
            FoundryRuntime.RequestGracefulStop(_activeTrainProjectDir);
            StopTrainBtn.Content = "Force Kill";
            TrainLogBox.AppendText("\n[Train] Graceful stop requested — finishing current step & saving resumable checkpoint (click 'Force Kill' to abort immediately)...\n");
            TrainLogBox.ScrollToEnd();
            SetStatus("Saving resumable checkpoint after current step (click Force Kill to abort immediately)...", "#F59E0B");
        }
        else
        {
            _trainCts?.Cancel();
        }
    }

    private void HandleTelemetry(TrainingTelemetryEvent ev)
    {
        string tag = ev.Phase.ToUpperInvariant() + (ev.Stage > 0 ? $" S{ev.Stage}" : "");
        if (ev.EventType == "start")
        {
            bool phaseChanged = !string.Equals(_activeTelemetryPhase, ev.Phase, StringComparison.OrdinalIgnoreCase) || _activeTelemetryStage != ev.Stage;
            if (ev.Step == 0 || phaseChanged)
            {
                _lossHistory.Clear();
                _lossViewStart = 0;
                _lossFollowLive = true;
                _lossHoverX = null;
                _activeTelemetryPhase = ev.Phase;
                _activeTelemetryStage = ev.Stage;
                if (ev.Step > 0 && !string.IsNullOrWhiteSpace(_activeTrainProjectDir))
                {
                    foreach (var pev in FoundryRuntime.LoadMetricsHistory(_activeTrainProjectDir, ev.Phase, ev.Stage))
                    {
                        if (pev.Step <= ev.Step && pev.Loss > 0 && double.IsFinite(pev.Loss))
                            _lossHistory.Add(new LossPoint(pev.Step, pev.Loss));
                        if (pev.Color is not null)
                            _latestColorScope = pev.Color;
                    }
                }
                else
                {
                    _latestColorScope = null;
                }
                RedrawLossChart();
                RedrawColorScopes();
            }

            LiveStepLbl.Text = $"{tag} {ev.Step:N0}/{ev.TotalSteps:N0}";
            TrainProgressBar.Value = ev.TotalSteps > 0 ? Math.Clamp(100.0 * ev.Step / ev.TotalSteps, 0, 100) : 0;
            SetStatus($"Training {tag} ({ev.Step:N0}/{ev.TotalSteps:N0} steps)...", "#06B6D4");
        }
        else if (ev.EventType == "step")
        {
            LiveStepLbl.Text = $"{tag} {ev.Step:N0}/{ev.TotalSteps:N0}";
            LiveLossLbl.Text = $"{ev.Loss:0.00000}";
            LiveSpeedLbl.Text = $"{ev.StepsPerSec:0.00} step/s";
            LiveLrLbl.Text = $"{ev.LearningRate:0.##E-0}";
            if (ev.TotalSteps > 0) TrainProgressBar.Value = Math.Clamp(100.0 * ev.Step / ev.TotalSteps, 0, 100);
            if (!_gracefulStopRequested)
            {
                string colorTag = ev.Color is { ColorAccuracyPct: >= 0 } ? $" | color {ev.Color.ColorAccuracyPct:0.0}%" : "";
                SetStatus($"Training {tag} — step {ev.Step:N0}/{ev.TotalSteps:N0} | loss {ev.Loss:0.00000}{colorTag} | {ev.StepsPerSec:0.00} step/s", "#10B981");
            }

            if (ev.Loss > 0 && double.IsFinite(ev.Loss))
            {
                _lossHistory.Add(new LossPoint(ev.Step, ev.Loss));
                if (_lossHistory.Count > 250_000)
                {
                    _lossHistory.RemoveAt(0);
                    if (_lossViewStart > 0) _lossViewStart--;
                }
                RedrawLossChart();
            }

            if (ev.Color is not null)
            {
                _latestColorScope = ev.Color;
                RedrawColorScopes();
            }

            if (!string.IsNullOrWhiteSpace(ev.SampleImagePath) && File.Exists(ev.SampleImagePath))
            {
                TrainSampleImage.Source = LoadBitmapUnlocked(ev.SampleImagePath);
                SamplePreviewTitle.Text = $"LIVE SAMPLE — {tag} STEP {ev.Step:N0}";
                UpdateSamplePreviewVisibility();
            }
        }
        else if (ev.EventType == "stopped")
        {
            _lastTrainStoppedCleanly = true;
            LiveStepLbl.Text = $"{tag} PAUSED ({ev.Step:N0})";
            SetStatus($"{tag} paused cleanly at step {ev.Step:N0}/{ev.TotalSteps:N0} — checkpoint saved.", "#F59E0B");
        }
        else if (ev.EventType == "done")
        {
            TrainProgressBar.Value = 100;
            LiveStepLbl.Text = $"{ev.Phase.ToUpperInvariant()} DONE";
            SetStatus($"{tag} complete!", "#10B981");
        }
    }

    private void HidePreviewToggle_Changed(object sender, RoutedEventArgs e)
    {
        if (!_isLoaded) return;
        UpdateSamplePreviewVisibility();
    }

    private void UpdateSamplePreviewVisibility()
    {
        bool hidden = HidePreviewToggle.IsChecked == true;
        HidePreviewToggle.Content = hidden ? "Show Preview" : "Hide Preview";
        if (hidden)
        {
            TrainSampleImage.Visibility = Visibility.Collapsed;
            TrainSampleEmptyHint.Visibility = Visibility.Collapsed;
            TrainSamplePrivacyOverlay.Visibility = Visibility.Visible;
        }
        else
        {
            TrainSamplePrivacyOverlay.Visibility = Visibility.Collapsed;
            TrainSampleImage.Visibility = Visibility.Visible;
            TrainSampleEmptyHint.Visibility = TrainSampleImage.Source is null ? Visibility.Visible : Visibility.Collapsed;
        }
    }

    private (int Start, int Count) GetLossViewport()
    {
        int total = _lossHistory.Count;
        if (total < 2) return (0, total);
        int count = _lossViewCount <= 0 ? total : Math.Clamp(_lossViewCount, Math.Min(20, total), total);
        int maxStart = Math.Max(0, total - count);
        int start = _lossFollowLive ? maxStart : Math.Clamp(_lossViewStart, 0, maxStart);
        _lossViewStart = start;
        return (start, count);
    }

    private void SyncLossScrollbar(int start, int count, int total)
    {
        _suppressLossScroll = true;
        try
        {
            if (total <= count || count < 2)
            {
                LossChartScroll.IsEnabled = false;
                LossChartScroll.Minimum = 0;
                LossChartScroll.Maximum = 0;
                LossChartScroll.ViewportSize = 1;
                LossChartScroll.Value = 0;
            }
            else
            {
                LossChartScroll.IsEnabled = true;
                LossChartScroll.Minimum = 0;
                LossChartScroll.Maximum = total - count;
                LossChartScroll.ViewportSize = count;
                LossChartScroll.SmallChange = Math.Max(1, count / 10);
                LossChartScroll.LargeChange = Math.Max(1, count / 2);
                LossChartScroll.Value = start;
            }
        }
        finally
        {
            _suppressLossScroll = false;
        }

        LossLiveBtn.BorderBrush = new SolidColorBrush(_lossFollowLive
            ? Color.FromRgb(6, 182, 212)
            : Color.FromRgb(38, 44, 58));
        LossLiveBtn.Foreground = new SolidColorBrush(_lossFollowLive
            ? Color.FromRgb(34, 211, 238)
            : Color.FromRgb(203, 213, 225));
    }

    private void LossChartScroll_ValueChanged(object sender, RoutedPropertyChangedEventArgs<double> e)
    {
        if (!_isLoaded || _suppressLossScroll || _lossHistory.Count < 2) return;
        var (_, count) = GetLossViewport();
        int maxStart = Math.Max(0, _lossHistory.Count - count);
        _lossViewStart = Math.Clamp((int)Math.Round(e.NewValue), 0, maxStart);
        _lossFollowLive = _lossViewStart >= maxStart;
        RedrawLossChart();
    }

    private void LossZoomIn_Click(object sender, RoutedEventArgs e) => ZoomLossChart(0.65, 0.5);
    private void LossZoomOut_Click(object sender, RoutedEventArgs e) => ZoomLossChart(1.5, 0.5);

    private void LossFitAll_Click(object sender, RoutedEventArgs e)
    {
        _lossViewCount = 0;
        _lossFollowLive = true;
        RedrawLossChart();
    }

    private void LossLive_Click(object sender, RoutedEventArgs e)
    {
        if (_lossViewCount == 0 && _lossHistory.Count > 300)
        {
            _lossViewCount = 300;
        }
        _lossFollowLive = true;
        RedrawLossChart();
    }

    private void ZoomLossChart(double factor, double anchorFrac)
    {
        int total = _lossHistory.Count;
        if (total < 3) return;
        var (start, count) = GetLossViewport();
        double anchorIdx = start + Math.Clamp(anchorFrac, 0.0, 1.0) * (count - 1);
        int minWin = Math.Min(30, total);
        int nextCount = (int)Math.Round(count * factor);
        if (nextCount == count) nextCount += factor < 1.0 ? -1 : 1;

        if (nextCount >= total)
        {
            _lossViewCount = 0;
            _lossViewStart = 0;
            _lossFollowLive = true;
        }
        else
        {
            _lossViewCount = Math.Clamp(nextCount, minWin, total);
            int maxStart = Math.Max(0, total - _lossViewCount);
            _lossViewStart = Math.Clamp((int)Math.Round(anchorIdx - Math.Clamp(anchorFrac, 0.0, 1.0) * (_lossViewCount - 1)), 0, maxStart);
            _lossFollowLive = _lossViewStart >= maxStart;
        }
        RedrawLossChart();
    }

    private void LossChart_MouseWheel(object sender, MouseWheelEventArgs e)
    {
        int total = _lossHistory.Count;
        if (total < 3) return;
        e.Handled = true;

        var (start, count) = GetLossViewport();
        if (Keyboard.Modifiers.HasFlag(ModifierKeys.Shift))
        {
            int delta = Math.Max(5, count / 6) * (e.Delta > 0 ? -1 : 1);
            int maxStart = Math.Max(0, total - count);
            _lossViewStart = Math.Clamp(start + delta, 0, maxStart);
            _lossFollowLive = _lossViewStart >= maxStart;
            RedrawLossChart();
            return;
        }

        double w = LossChartCanvas.ActualWidth;
        double mx = e.GetPosition(LossChartCanvas).X;
        double anchorFrac = w > 20 ? Math.Clamp((mx - 8.0) / (w - 16.0), 0.0, 1.0) : 0.5;
        ZoomLossChart(e.Delta > 0 ? 0.75 : 1.35, anchorFrac);
    }

    private void LossChart_MouseLeftButtonDown(object sender, MouseButtonEventArgs e)
    {
        if (_lossHistory.Count < 3) return;
        var (start, count) = GetLossViewport();
        if (count >= _lossHistory.Count) return;
        _lossDragging = true;
        _lossDragStartX = e.GetPosition(LossChartCanvas).X;
        _lossDragStartIdx = start;
        LossChartCanvas.CaptureMouse();
    }

    private void LossChart_MouseMove(object sender, MouseEventArgs e)
    {
        if (_lossHistory.Count < 2) return;
        double mx = e.GetPosition(LossChartCanvas).X;
        _lossHoverX = mx;

        if (_lossDragging)
        {
            var (_, count) = GetLossViewport();
            double plotW = Math.Max(1.0, LossChartCanvas.ActualWidth - 16.0);
            double dx = mx - _lossDragStartX;
            int shift = (int)Math.Round(dx * count / plotW);
            int maxStart = Math.Max(0, _lossHistory.Count - count);
            _lossViewStart = Math.Clamp(_lossDragStartIdx - shift, 0, maxStart);
            _lossFollowLive = _lossViewStart >= maxStart;
        }

        RedrawLossChart();
    }

    private void LossChart_MouseLeftButtonUp(object sender, MouseButtonEventArgs e)
    {
        if (_lossDragging)
        {
            _lossDragging = false;
            LossChartCanvas.ReleaseMouseCapture();
        }
    }

    private void LossChart_MouseLeave(object sender, MouseEventArgs e)
    {
        if (!_lossDragging)
        {
            _lossHoverX = null;
            RedrawLossChart();
        }
    }

    private void LossChart_SizeChanged(object sender, SizeChangedEventArgs e) => RedrawLossChart();

    private void RedrawLossChart()
    {
        LossChartCanvas.Children.Clear();
        double w = LossChartCanvas.ActualWidth;
        double h = LossChartCanvas.ActualHeight;
        if (w < 30 || h < 24) return;

        // Subtle horizontal gridlines
        for (int g = 1; g <= 3; g++)
        {
            double gy = h * g / 4.0;
            LossChartCanvas.Children.Add(new Line
            {
                X1 = 0, X2 = w, Y1 = gy, Y2 = gy,
                Stroke = new SolidColorBrush(Color.FromRgb(26, 33, 48)),
                StrokeThickness = 1
            });
        }

        int total = _lossHistory.Count;
        if (total < 2)
        {
            SyncLossScrollbar(0, total, total);
            LossRangeLbl.Text = "Waiting for telemetry...";
            LossRangeLbl.Foreground = new SolidColorBrush(Color.FromRgb(100, 116, 139));
            return;
        }

        var (start, count) = GetLossViewport();
        SyncLossScrollbar(start, count, total);
        int endIdx = start + count - 1;

        double min = double.MaxValue;
        double max = double.MinValue;
        for (int i = start; i <= endIdx; i++)
        {
            double v = _lossHistory[i].Loss;
            if (v < min) min = v;
            if (v > max) max = v;
        }
        double span = Math.Max(1e-6, max - min);
        double plotW = Math.Max(1.0, w - 16.0);

        var line = new Polyline
        {
            Stroke = new SolidColorBrush(Color.FromRgb(6, 182, 212)),
            StrokeThickness = 2.0,
            StrokeLineJoin = PenLineJoin.Round
        };
        var area = new Polygon
        {
            Fill = new LinearGradientBrush(
                Color.FromArgb(80, 6, 182, 212),
                Color.FromArgb(5, 139, 92, 246),
                new Point(0, 0), new Point(0, 1))
        };

        double MapX(int idx) => 8.0 + plotW * (idx - start) / Math.Max(1, count - 1);
        double MapY(double loss) => (h - 10.0) - (h - 20.0) * ((loss - min) / span);

        area.Points.Add(new Point(8, h - 6));

        int maxBuckets = Math.Max(120, Math.Min(600, (int)plotW));
        if (count <= maxBuckets)
        {
            for (int i = start; i <= endIdx; i++)
            {
                var pt = new Point(MapX(i), MapY(_lossHistory[i].Loss));
                line.Points.Add(pt);
                area.Points.Add(pt);
            }
        }
        else
        {
            // Fast min/max pixel-column envelope decimation keeps spikes sharp at 60 FPS even with 100K+ steps
            for (int b = 0; b < maxBuckets; b++)
            {
                int bStart = start + (int)((long)b * count / maxBuckets);
                int bEnd = start + (int)((long)(b + 1) * count / maxBuckets) - 1;
                if (bEnd < bStart) bEnd = bStart;
                if (bEnd > endIdx) bEnd = endIdx;

                int minIdx = bStart, maxIdx = bStart;
                double bMin = _lossHistory[bStart].Loss, bMax = bMin;
                for (int i = bStart + 1; i <= bEnd; i++)
                {
                    double v = _lossHistory[i].Loss;
                    if (v < bMin) { bMin = v; minIdx = i; }
                    if (v > bMax) { bMax = v; maxIdx = i; }
                }

                int firstIdx = Math.Min(minIdx, maxIdx);
                int secondIdx = Math.Max(minIdx, maxIdx);
                var pt1 = new Point(MapX(firstIdx), MapY(_lossHistory[firstIdx].Loss));
                line.Points.Add(pt1);
                area.Points.Add(pt1);
                if (secondIdx != firstIdx)
                {
                    var pt2 = new Point(MapX(secondIdx), MapY(_lossHistory[secondIdx].Loss));
                    line.Points.Add(pt2);
                    area.Points.Add(pt2);
                }
            }
        }

        area.Points.Add(new Point(w - 8, h - 6));
        LossChartCanvas.Children.Add(area);
        LossChartCanvas.Children.Add(line);

        // Hover crosshair + exact step/loss inspection readout
        if (_lossHoverX is double hx && hx >= 8.0 && hx <= w - 8.0)
        {
            int hIdx = Math.Clamp(start + (int)Math.Round(((hx - 8.0) / plotW) * (count - 1)), start, endIdx);
            var hp = _lossHistory[hIdx];
            double cx = MapX(hIdx);
            double cy = MapY(hp.Loss);

            LossChartCanvas.Children.Add(new Line
            {
                X1 = cx, X2 = cx, Y1 = 4, Y2 = h - 4,
                Stroke = new SolidColorBrush(Color.FromArgb(140, 34, 211, 238)),
                StrokeThickness = 1,
                StrokeDashArray = [3, 3]
            });
            var dot = new Ellipse
            {
                Width = 7, Height = 7,
                Fill = new SolidColorBrush(Color.FromRgb(34, 211, 238)),
                Stroke = new SolidColorBrush(Color.FromRgb(15, 19, 28)),
                StrokeThickness = 1.5
            };
            Canvas.SetLeft(dot, cx - 3.5);
            Canvas.SetTop(dot, cy - 3.5);
            LossChartCanvas.Children.Add(dot);

            LossRangeLbl.Text = $"step {hp.Step:N0} • loss {hp.Loss:0.00000}   |   view {_lossHistory[start].Step:N0}–{_lossHistory[endIdx].Step:N0}";
            LossRangeLbl.Foreground = new SolidColorBrush(Color.FromRgb(34, 211, 238));
        }
        else
        {
            LossRangeLbl.Text = $"steps {_lossHistory[start].Step:N0}–{_lossHistory[endIdx].Step:N0} • min {min:0.0000} • max {max:0.0000} • latest {_lossHistory[^1].Loss:0.0000}";
            LossRangeLbl.Foreground = new SolidColorBrush(Color.FromRgb(148, 163, 184));
        }
    }

    private void CycleScopeMode_Click(object sender, RoutedEventArgs e)
    {
        _scopeLayoutMode = (_scopeLayoutMode + 1) % 3;
        ApplyScopeLayoutMode();
    }

    private void ApplyScopeLayoutMode()
    {
        if (_scopeLayoutMode == 0) // Split: Loss + Color Scope
        {
            LossPanelBorder.Visibility = Visibility.Visible;
            ScopeColSplitter.Visibility = Visibility.Visible;
            ColorScopeBorder.Visibility = Visibility.Visible;
            LossPanelCol.Width = new GridLength(1.15, GridUnitType.Star);
            ScopeGapCol.Width = new GridLength(10);
            ColorScopeCol.Width = new GridLength(1.0, GridUnitType.Star);
            ScopeModeBtn.Content = "Scope: Split";
            ScopeModeBtnAlt.Visibility = Visibility.Collapsed;
        }
        else if (_scopeLayoutMode == 1) // Loss Only
        {
            LossPanelBorder.Visibility = Visibility.Visible;
            ScopeColSplitter.Visibility = Visibility.Collapsed;
            ColorScopeBorder.Visibility = Visibility.Collapsed;
            LossPanelCol.Width = new GridLength(1.0, GridUnitType.Star);
            ScopeGapCol.Width = new GridLength(0);
            ColorScopeCol.Width = new GridLength(0);
            ScopeModeBtn.Content = "Scope: Loss";
            ScopeModeBtnAlt.Visibility = Visibility.Collapsed;
        }
        else // Color Only (Full-Width Vectorscope + RGB Spectrum)
        {
            LossPanelBorder.Visibility = Visibility.Collapsed;
            ScopeColSplitter.Visibility = Visibility.Collapsed;
            ColorScopeBorder.Visibility = Visibility.Visible;
            LossPanelCol.Width = new GridLength(0);
            ScopeGapCol.Width = new GridLength(0);
            ColorScopeCol.Width = new GridLength(1.0, GridUnitType.Star);
            ScopeModeBtnAlt.Visibility = Visibility.Visible;
            ScopeModeBtnAlt.Content = "Scope: Color";
        }
        RedrawLossChart();
        RedrawColorScopes();
    }

    private void ColorScope_SizeChanged(object sender, SizeChangedEventArgs e) => RedrawColorScopes();

    private void RedrawColorScopes()
    {
        RedrawColorWheel();
        RedrawColorSpectrum();
        UpdateColorScopeStatsHeader();
    }

    private void UpdateColorScopeStatsHeader()
    {
        var c = _latestColorScope;
        if (c is null)
        {
            ColorScopeStatsLbl.Text = "Awaiting color telemetry...";
            ColorScopeStatsLbl.Foreground = new SolidColorBrush(Color.FromRgb(100, 116, 139));
            return;
        }

        if (c.ColorAccuracyPct >= 0)
        {
            string deltaTxt = c.RgbDelta.Length == 3
                ? $" • ΔRGB {c.RgbDelta[0]:+0.00;-0.00;0.00}/{c.RgbDelta[1]:+0.00;-0.00;0.00}/{c.RgbDelta[2]:+0.00;-0.00;0.00}"
                : "";
            ColorScopeStatsLbl.Text = $"{c.ColorAccuracyPct:0.0}% fidelity{deltaTxt}";
            ColorScopeStatsLbl.Foreground = new SolidColorBrush(
                c.ColorAccuracyPct >= 85.0 ? Color.FromRgb(52, 211, 153)
                : c.ColorAccuracyPct >= 70.0 ? Color.FromRgb(34, 211, 238)
                : Color.FromRgb(251, 191, 36));
        }
        else
        {
            ColorScopeStatsLbl.Text = $"Generated palette • Cb {c.WhiteBalanceCb:+0.00;-0.00;0.00} / Cr {c.WhiteBalanceCr:+0.00;-0.00;0.00}";
            ColorScopeStatsLbl.Foreground = new SolidColorBrush(Color.FromRgb(148, 163, 184));
        }
    }

    private static Color HsvToColor(double hueDeg, double sat = 0.92, double val = 0.96, byte alpha = 255)
    {
        double h = ((hueDeg % 360.0) + 360.0) % 360.0;
        double c = val * sat;
        double x = c * (1.0 - Math.Abs((h / 60.0) % 2.0 - 1.0));
        double m = val - c;
        (double r, double g, double b) = h switch
        {
            < 60 => (c, x, 0.0),
            < 120 => (x, c, 0.0),
            < 180 => (0.0, c, x),
            < 240 => (0.0, x, c),
            < 300 => (x, 0.0, c),
            _ => (c, 0.0, x)
        };
        return Color.FromArgb(alpha, (byte)Math.Round((r + m) * 255), (byte)Math.Round((g + m) * 255), (byte)Math.Round((b + m) * 255));
    }

    private void RedrawColorWheel()
    {
        ColorWheelCanvas.Children.Clear();
        double w = ColorWheelCanvas.ActualWidth;
        double h = ColorWheelCanvas.ActualHeight;
        if (w < 40 || h < 40) return;

        double cx = w * 0.5;
        double cy = h * 0.5;
        double outerR = Math.Max(16.0, Math.Min(w, h) * 0.5 - 14.0);
        double innerR = outerR - 5.0;

        // Concentric radar rings (33%, 66%, 100%)
        foreach (double frac in new[] { 0.33, 0.66, 1.0 })
        {
            double r = innerR * frac;
            var ring = new Ellipse
            {
                Width = r * 2.0,
                Height = r * 2.0,
                Stroke = new SolidColorBrush(Color.FromRgb(30, 38, 54)),
                StrokeThickness = 1
            };
            Canvas.SetLeft(ring, cx - r);
            Canvas.SetTop(ring, cy - r);
            ColorWheelCanvas.Children.Add(ring);
        }

        // Crosshair axes
        ColorWheelCanvas.Children.Add(new Line { X1 = cx - innerR, X2 = cx + innerR, Y1 = cy, Y2 = cy, Stroke = new SolidColorBrush(Color.FromRgb(26, 33, 48)), StrokeThickness = 1 });
        ColorWheelCanvas.Children.Add(new Line { X1 = cx, X2 = cx, Y1 = cy - innerR, Y2 = cy + innerR, Stroke = new SolidColorBrush(Color.FromRgb(26, 33, 48)), StrokeThickness = 1 });

        // True 360-degree 12-sector HSV rainbow perimeter ring
        const int segsPerSector = 4;
        for (int s = 0; s < 12; s++)
        {
            double startDeg = s * 30.0 - 15.0;
            var arc = new Polyline
            {
                Stroke = new SolidColorBrush(HsvToColor(s * 30.0, 0.90, 0.95, 225)),
                StrokeThickness = 4.5,
                StrokeStartLineCap = PenLineCap.Flat,
                StrokeEndLineCap = PenLineCap.Flat
            };
            for (int k = 0; k <= segsPerSector; k++)
            {
                double deg = startDeg + 30.0 * k / segsPerSector;
                double rad = (deg - 90.0) * Math.PI / 180.0;
                arc.Points.Add(new Point(cx + outerR * Math.Cos(rad), cy + outerR * Math.Sin(rad)));
            }
            ColorWheelCanvas.Children.Add(arc);
        }

        // Primary & Secondary hue labels (R, Y, G, C, B, M)
        (string Lbl, double Deg)[] hueLabels = [("R", 0), ("Y", 60), ("G", 120), ("C", 180), ("B", 240), ("M", 300)];
        foreach (var (lbl, deg) in hueLabels)
        {
            double rad = (deg - 90.0) * Math.PI / 180.0;
            double lx = cx + (outerR + 8.5) * Math.Cos(rad);
            double ly = cy + (outerR + 8.5) * Math.Sin(rad);
            var tb = new TextBlock
            {
                Text = lbl,
                FontSize = 8.5,
                FontWeight = FontWeights.Bold,
                Foreground = new SolidColorBrush(HsvToColor(deg, 0.80, 0.95, 220))
            };
            Canvas.SetLeft(tb, lx - 4.0);
            Canvas.SetTop(tb, ly - 5.5);
            ColorWheelCanvas.Children.Add(tb);
        }

        var c = _latestColorScope;
        if (c is null)
        {
            // Idle calibration dot in center
            var idleDot = new Ellipse { Width = 6, Height = 6, Fill = new SolidColorBrush(Color.FromRgb(71, 85, 105)) };
            Canvas.SetLeft(idleDot, cx - 3);
            Canvas.SetTop(idleDot, cy - 3);
            ColorWheelCanvas.Children.Add(idleDot);
            return;
        }

        // Target 12-sector hue/chroma polygon (dashed reference)
        if (c.HueTarget.Length == 12)
        {
            var tPoly = new Polygon
            {
                Stroke = new SolidColorBrush(Color.FromArgb(190, 226, 232, 240)),
                StrokeThickness = 1.25,
                StrokeDashArray = [3, 2],
                Fill = new SolidColorBrush(Color.FromArgb(22, 226, 232, 240))
            };
            for (int i = 0; i < 12; i++)
            {
                double rad = (i * 30.0 - 90.0) * Math.PI / 180.0;
                double r = Math.Max(4.0, innerR * 0.92 * Math.Clamp(c.HueTarget[i], 0.0, 1.0));
                tPoly.Points.Add(new Point(cx + r * Math.Cos(rad), cy + r * Math.Sin(rad)));
            }
            ColorWheelCanvas.Children.Add(tPoly);
        }

        // Model reconstruction 12-sector hue/chroma polygon + hue-colored vertex dots
        if (c.HueRecon.Length == 12)
        {
            var rPoly = new Polygon
            {
                Stroke = new SolidColorBrush(Color.FromRgb(34, 211, 238)),
                StrokeThickness = 1.75,
                StrokeLineJoin = PenLineJoin.Round,
                Fill = new SolidColorBrush(Color.FromArgb(55, 6, 182, 212))
            };
            for (int i = 0; i < 12; i++)
            {
                double rad = (i * 30.0 - 90.0) * Math.PI / 180.0;
                double r = Math.Max(4.0, innerR * 0.92 * Math.Clamp(c.HueRecon[i], 0.0, 1.0));
                double px = cx + r * Math.Cos(rad);
                double py = cy + r * Math.Sin(rad);
                rPoly.Points.Add(new Point(px, py));
            }
            ColorWheelCanvas.Children.Add(rPoly);

            for (int i = 0; i < 12; i++)
            {
                double rad = (i * 30.0 - 90.0) * Math.PI / 180.0;
                double r = Math.Max(4.0, innerR * 0.92 * Math.Clamp(c.HueRecon[i], 0.0, 1.0));
                var vDot = new Ellipse
                {
                    Width = 4.5,
                    Height = 4.5,
                    Fill = new SolidColorBrush(HsvToColor(i * 30.0, 0.92, 1.0))
                };
                Canvas.SetLeft(vDot, cx + r * Math.Cos(rad) - 2.25);
                Canvas.SetTop(vDot, cy + r * Math.Sin(rad) - 2.25);
                ColorWheelCanvas.Children.Add(vDot);
            }
        }

        // White-Balance drift needle from center aligned to R(0 deg), G(120 deg), B(240 deg)
        double vx = 0.0, vy = 0.0;
        if (c.RgbDelta.Length == 3)
        {
            double[] primDeg = [0.0, 120.0, 240.0];
            for (int ch = 0; ch < 3; ch++)
            {
                double rad = (primDeg[ch] - 90.0) * Math.PI / 180.0;
                vx += c.RgbDelta[ch] * Math.Cos(rad);
                vy += c.RgbDelta[ch] * Math.Sin(rad);
            }
        }
        else
        {
            vx = -c.WhiteBalanceCb;
            vy = -c.WhiteBalanceCr;
        }
        double mag = Math.Sqrt(vx * vx + vy * vy);
        double scale = Math.Min(innerR * 0.72, mag * innerR * 4.5);
        double wx = mag > 1e-6 ? cx + (vx / mag) * scale : cx;
        double wy = mag > 1e-6 ? cy + (vy / mag) * scale : cy;
        bool balanced = mag < 0.025;
        Color wbColor = balanced ? Color.FromRgb(16, 185, 129) : Color.FromRgb(245, 158, 11);

        if (scale > 2.5)
        {
            ColorWheelCanvas.Children.Add(new Line
            {
                X1 = cx, Y1 = cy, X2 = wx, Y2 = wy,
                Stroke = new SolidColorBrush(wbColor),
                StrokeThickness = 1.6
            });
        }
        var wbDot = new Ellipse
        {
            Width = 7.5,
            Height = 7.5,
            Fill = new SolidColorBrush(wbColor),
            Stroke = new SolidColorBrush(Color.FromRgb(15, 19, 28)),
            StrokeThickness = 1.4
        };
        Canvas.SetLeft(wbDot, wx - 3.75);
        Canvas.SetTop(wbDot, wy - 3.75);
        ColorWheelCanvas.Children.Add(wbDot);
    }

    private void RedrawColorSpectrum()
    {
        ColorSpectrumCanvas.Children.Clear();
        double w = ColorSpectrumCanvas.ActualWidth;
        double h = ColorSpectrumCanvas.ActualHeight;
        if (w < 40 || h < 32) return;

        double left = 6.0;
        double right = w - 6.0;
        double top = 16.0;
        double bottom = h - 14.0;
        double plotW = Math.Max(1.0, right - left);
        double plotH = Math.Max(1.0, bottom - top);

        // Subtle horizontal + vertical tonal gridlines (Shadows / Midtones / Highlights)
        for (int g = 0; g <= 2; g++)
        {
            double gy = top + plotH * g / 2.0;
            ColorSpectrumCanvas.Children.Add(new Line { X1 = left, X2 = right, Y1 = gy, Y2 = gy, Stroke = new SolidColorBrush(Color.FromRgb(26, 33, 48)), StrokeThickness = 1 });
        }
        foreach (double fx in new[] { 0.25, 0.5, 0.75 })
        {
            double gx = left + plotW * fx;
            ColorSpectrumCanvas.Children.Add(new Line { X1 = gx, X2 = gx, Y1 = top, Y2 = bottom, Stroke = new SolidColorBrush(Color.FromRgb(24, 30, 44)), StrokeThickness = 1 });
        }

        // Bottom luminance + spectrum reference strip
        var strip = new Rectangle
        {
            Width = plotW,
            Height = 4,
            RadiusX = 2,
            RadiusY = 2,
            Fill = new LinearGradientBrush(new GradientStopCollection
            {
                new GradientStop(Color.FromRgb(20, 24, 34), 0.0),
                new GradientStop(Color.FromRgb(239, 68, 68), 0.22),
                new GradientStop(Color.FromRgb(245, 158, 11), 0.38),
                new GradientStop(Color.FromRgb(16, 185, 129), 0.56),
                new GradientStop(Color.FromRgb(6, 182, 212), 0.72),
                new GradientStop(Color.FromRgb(59, 130, 246), 0.86),
                new GradientStop(Color.FromRgb(241, 245, 249), 1.0)
            }, new Point(0, 0), new Point(1, 0))
        };
        Canvas.SetLeft(strip, left);
        Canvas.SetTop(strip, h - 8.5);
        ColorSpectrumCanvas.Children.Add(strip);

        // Compact header legend
        var legend = new TextBlock
        {
            Text = "RGB SPECTRUM   — Recon   -- Target",
            FontSize = 8.5,
            Foreground = new SolidColorBrush(Color.FromRgb(100, 116, 139))
        };
        Canvas.SetLeft(legend, left);
        Canvas.SetTop(legend, 2);
        ColorSpectrumCanvas.Children.Add(legend);

        var c = _latestColorScope;
        if (c is null || c.SpecRRecon.Length < 2)
        {
            var hint = new TextBlock
            {
                Text = "Waiting for step color spectrum...",
                FontSize = 10,
                Foreground = new SolidColorBrush(Color.FromRgb(71, 85, 105))
            };
            Canvas.SetLeft(hint, left + 8);
            Canvas.SetTop(hint, top + plotH * 0.4);
            ColorSpectrumCanvas.Children.Add(hint);
            return;
        }

        void DrawChannel(double[] reconBins, double[] targetBins, Color strokeCol)
        {
            int n = reconBins.Length;
            if (n < 2) return;

            if (targetBins.Length == n)
            {
                var tLine = new Polyline
                {
                    Stroke = new SolidColorBrush(Color.FromArgb(145, strokeCol.R, strokeCol.G, strokeCol.B)),
                    StrokeThickness = 1.15,
                    StrokeDashArray = [3, 2],
                    StrokeLineJoin = PenLineJoin.Round
                };
                for (int i = 0; i < n; i++)
                {
                    double x = left + plotW * i / (n - 1);
                    double y = bottom - plotH * Math.Clamp(targetBins[i], 0.0, 1.0);
                    tLine.Points.Add(new Point(x, y));
                }
                ColorSpectrumCanvas.Children.Add(tLine);
            }

            var fill = new Polygon
            {
                Fill = new SolidColorBrush(Color.FromArgb(34, strokeCol.R, strokeCol.G, strokeCol.B))
            };
            var line = new Polyline
            {
                Stroke = new SolidColorBrush(strokeCol),
                StrokeThickness = 1.75,
                StrokeLineJoin = PenLineJoin.Round
            };
            fill.Points.Add(new Point(left, bottom));
            for (int i = 0; i < n; i++)
            {
                double x = left + plotW * i / (n - 1);
                double y = bottom - plotH * Math.Clamp(reconBins[i], 0.0, 1.0);
                var pt = new Point(x, y);
                fill.Points.Add(pt);
                line.Points.Add(pt);
            }
            fill.Points.Add(new Point(right, bottom));
            ColorSpectrumCanvas.Children.Add(fill);
            ColorSpectrumCanvas.Children.Add(line);
        }

        DrawChannel(c.SpecRRecon, c.SpecRTarget, Color.FromRgb(239, 68, 68));
        DrawChannel(c.SpecGRecon, c.SpecGTarget, Color.FromRgb(16, 185, 129));
        DrawChannel(c.SpecBRecon, c.SpecBTarget, Color.FromRgb(59, 130, 246));
    }

    // ==================== TAB 4: GENERATE & TEST ====================

    private void RefreshCheckpoints_Click(object sender, RoutedEventArgs e) => RefreshCheckpointsList();

    private void BrowseGenBundle_Click(object sender, RoutedEventArgs e)
    {
        var dlg = CreateFileDialog(
            "Select a Clean-Room HavenBundle or DiT SafeTensors Checkpoint",
            "SafeTensors Models (*.safetensors)|*.safetensors",
            Path.Combine(ProjectDirBox.Text.Trim(), "out"));
        if (dlg.ShowDialog(this) != true) return;

        var list = (GenCheckpointBox.ItemsSource as IEnumerable<string>)?.ToList() ?? new List<string> { "(Auto — Latest Trained DiT)" };
        if (!list.Contains(dlg.FileName, StringComparer.OrdinalIgnoreCase))
        {
            list.Add(dlg.FileName);
            GenCheckpointBox.ItemsSource = list;
        }
        GenCheckpointBox.SelectedItem = dlg.FileName;
        SetStatus($"Selected weights for Native C# generation: {Path.GetFileName(dlg.FileName)}", "#10B981");
    }

    private void RefreshCheckpointsList() => _ = RefreshCheckpointsListAsync();

    private async Task RefreshCheckpointsListAsync()
    {
        string projInput = ProjectDirBox.Text.Trim();
        var items = await Task.Run(() =>
        {
            var list = new List<string> { "(Auto — Latest Trained DiT)" };
            if (string.IsNullOrWhiteSpace(projInput)) return list;
            try
            {
                string outDir = Path.Combine(FoundryPaths.ExpandPath(projInput), "out");
                if (Directory.Exists(outDir))
                {
                    var found = FoundryPaths.SafeEnumerateFiles(outDir, "*.safetensors")
                        .Where(f => (f.EndsWith("_ema.safetensors", StringComparison.OrdinalIgnoreCase) && !f.EndsWith("_text_ema.safetensors", StringComparison.OrdinalIgnoreCase))
                                    || f.EndsWith("_bundle.safetensors", StringComparison.OrdinalIgnoreCase))
                        .OrderByDescending(File.GetLastWriteTimeUtc)
                        .Select(f => Path.GetRelativePath(outDir, f));
                    list.AddRange(found);
                }
            }
            catch { }
            return list;
        });

        GenCheckpointBox.ItemsSource = items;
        GenCheckpointBox.SelectedIndex = 0;
    }

    private void RandomSeed_Click(object sender, RoutedEventArgs e)
    {
        GenSeedBox.Text = Random.Shared.Next(1, 999999).ToString(CultureInfo.InvariantCulture);
    }

    private void HistoryThumb_Click(object sender, RoutedEventArgs e)
    {
        if (sender is Button btn && btn.Tag is string path && File.Exists(path))
        {
            GeneratedPreviewImage.Source = LoadBitmapUnlocked(path);
            GenEmptyHint.Visibility = Visibility.Collapsed;
            SetStatus($"Viewing generated image: {Path.GetFileName(path)}", "#06B6D4");
        }
    }

    private async void RunGenerate_Click(object sender, RoutedEventArgs e)
    {
        string projDir = ProjectDirBox.Text.Trim();
        string prompt = GenPromptBox.Text.Trim();
        if (string.IsNullOrWhiteSpace(prompt)) return;

        int steps = int.TryParse(GenStepsBox.Text, CultureInfo.InvariantCulture, out int st) ? st : 28;
        double cfg = double.TryParse(GenCfgBox.Text, CultureInfo.InvariantCulture, out double cf) ? cf : 5.0;
        int seed = int.TryParse(GenSeedBox.Text, CultureInfo.InvariantCulture, out int sd) ? sd : 42;
        int res = 0, reqW = 0, reqH = 0;
        string rawSize = GenResBox.Text.Trim();
        if (rawSize.Contains('x', StringComparison.OrdinalIgnoreCase))
        {
            string[] parts = rawSize.Split(['x', 'X'], StringSplitOptions.RemoveEmptyEntries);
            if (parts.Length >= 2)
            {
                _ = int.TryParse(parts[0], CultureInfo.InvariantCulture, out reqW);
                _ = int.TryParse(parts[1], CultureInfo.InvariantCulture, out reqH);
            }
        }
        else
        {
            _ = int.TryParse(rawSize, CultureInfo.InvariantCulture, out res);
        }

        string? selectedCkpt = GenCheckpointBox.SelectedIndex > 0 && GenCheckpointBox.SelectedItem is string sel
            ? (Path.IsPathRooted(sel) ? sel : Path.Combine(projDir, "out", sel))
            : null;

        try
        {
            RunGenerateBtn.IsEnabled = false;
            GenLogBox.Clear();
            SetStatus($"Generating image (steps={steps}, cfg={cfg:0.0}, seed={seed})...", "#8B5CF6");
            var log = new Progress<string>(line =>
            {
                GenLogBox.AppendText(line + Environment.NewLine);
                GenLogBox.ScrollToEnd();
            });
            string imgPath = await FoundryRuntime.RunGenerateAsync(new GenerateImageOptions
            {
                ProjectDirectory = projDir,
                Prompt = prompt,
                NegativePrompt = GenNegativeBox.Text.Trim(),
                DitCheckpointPath = selectedCkpt,
                Steps = steps,
                CfgScale = cfg,
                Seed = seed,
                Resolution = res,
                Width = reqW,
                Height = reqH
            }, log);

            if (File.Exists(imgPath))
            {
                GeneratedPreviewImage.Source = LoadBitmapUnlocked(imgPath);
                GenEmptyHint.Visibility = Visibility.Collapsed;
                _genHistory.Insert(0, new PreviewThumbItem(imgPath, $"seed={seed} | {prompt}", LoadThumbnailUnlocked(imgPath, 80)));
                GenHistoryStripPanel.Visibility = Visibility.Visible;
                SetStatus($"Generated image -> {imgPath}", "#10B981");
            }
        }
        catch (Exception ex)
        {
            GenLogBox.AppendText($"\nError: {ex.Message}\n");
            SetStatus($"Generation failed: {ex.Message}", "#EF4444");
        }
        finally
        {
            RunGenerateBtn.IsEnabled = true;
        }
    }

    private async void ToggleApiServer_Click(object sender, RoutedEventArgs e)
    {
        if (_apiServer is not null)
        {
            try
            {
                await _apiServer.DisposeAsync();
            }
            catch { }
            _apiServer = null;
            UpdateApiUi(running: false, url: "");
            GenLogBox.AppendText("[API] Stopped local HTTP API server.\n");
            SetStatus("Local HTTP API server stopped.", "#94A3B8");
            return;
        }

        try
        {
            string projDir = ProjectDirBox.Text.Trim();
            if (string.IsNullOrWhiteSpace(projDir)) projDir = _defaultProjectsRoot;
            Directory.CreateDirectory(projDir);

            int port = int.TryParse(ApiPortBox.Text, CultureInfo.InvariantCulture, out int p) && p is > 0 and <= 65535 ? p : 18810;
            string? apiKey = string.IsNullOrWhiteSpace(ApiKeyBox.Text) ? null : ApiKeyBox.Text.Trim();
            string? selectedCkpt = GenCheckpointBox.SelectedIndex > 0 && GenCheckpointBox.SelectedItem is string sel
                ? (Path.IsPathRooted(sel) ? sel : Path.Combine(projDir, "out", sel))
                : null;

            var log = new Progress<string>(line =>
            {
                Dispatcher.InvokeAsync(() =>
                {
                    GenLogBox.AppendText(line + Environment.NewLine);
                    GenLogBox.ScrollToEnd();
                });
            });

            var server = new DiffusionForgeApiServer(new DiffusionForgeApiOptions
            {
                TargetPath = projDir,
                Host = "127.0.0.1",
                Port = port,
                ApiKey = apiKey,
                DefaultModelPath = selectedCkpt,
                EnableForgeEndpoints = true,
                EnableCors = true
            }, log);
            server.Start();
            _apiServer = server;

            UpdateApiUi(running: true, url: server.BaseUrl);
            SetStatus($"Native HTTP API Server live at {server.BaseUrl}/v1/images/generations", "#10B981");
        }
        catch (Exception ex)
        {
            GenLogBox.AppendText($"[API Error] {ex.Message}\n");
            SetStatus($"Failed to start API server: {ex.Message}", "#EF4444");
        }
    }

    private void CopyApiUrl_Click(object sender, RoutedEventArgs e)
    {
        string url = _apiServer?.BaseUrl ?? $"http://127.0.0.1:{(int.TryParse(ApiPortBox.Text, out int p) ? p : 18810)}";
        Clipboard.SetText($"{url}/v1/images/generations");
        SetStatus($"Copied API endpoint to clipboard: {url}/v1/images/generations", "#06B6D4");
    }

    private void UpdateApiUi(bool running, string url)
    {
        ApiToggleBtn.Content = running ? "Stop API Server" : "Start API Server";
        ApiPortBox.IsEnabled = !running;
        ApiKeyBox.IsEnabled = !running;
        ApiStatusInlineLbl.Text = running
            ? $"Live: {url}/v1/images/generations"
            : "Stopped — POST /v1/images/generations & /v1/forge/*";
        ApiStatusInlineLbl.Foreground = new SolidColorBrush(running ? Color.FromRgb(52, 211, 153) : Color.FromRgb(100, 116, 139));

        if (ApiBadgeBtn.Template.FindName("ApiPillTxt", ApiBadgeBtn) is TextBlock tb)
            tb.Text = running ? $"API: {url.Replace("http://127.0.0.1", "")}" : "API: Off";
        if (ApiBadgeBtn.Template.FindName("ApiDot", ApiBadgeBtn) is Ellipse dot)
            dot.Fill = new SolidColorBrush(running ? Color.FromRgb(16, 185, 129) : Color.FromRgb(100, 116, 139));
    }

    // ==================== TAB 5: PACKAGE & EXPORT ====================

    private async void RunPackage_Click(object sender, RoutedEventArgs e)
    {
        try
        {
            string projDir = ProjectDirBox.Text.Trim();
            string outSt = PkgSafeTensorsBox.Text.Trim();
            string? outGguf = string.IsNullOrWhiteSpace(PkgGgufBox.Text) ? null : PkgGgufBox.Text.Trim();
            ScalarPrecision prec = PkgPrecBox.SelectedIndex switch { 1 => ScalarPrecision.Fp16, 2 => ScalarPrecision.Fp32, _ => ScalarPrecision.Bf16 };
            GgufQuantType qt = PkgQuantBox.SelectedIndex switch { 1 => GgufQuantType.BF16, 2 => GgufQuantType.F16, 3 => GgufQuantType.F32, _ => GgufQuantType.Q8_0 };

            RunPackageBtn.IsEnabled = false;
            SetStatus("Packaging brand-new model into portable SafeTensors / GGUF...", "#06B6D4");
            var progress = new Progress<string>(msg => SetStatus(msg, "#06B6D4"));
            var summary = await Task.Run(() => ModelPackager.PackageProject(new ModelPackageOptions
            {
                ProjectDirectory = projDir,
                OutputSafeTensorsPath = outSt,
                BackbonePrecision = prec,
                OutputGgufPath = outGguf,
                GgufQuant = qt
            }, progress));

            InspectModelPath(summary.SafeTensorsPath);
            PkgSummaryBox.AppendText(
                $"\n\nPACKAGED SUCCESSFULLY:\n  Bundle : {summary.SafeTensorsPath} ({CheckpointInspector.FormatBytes(summary.SafeTensorsBytes)})\n" +
                $"  DiT={summary.IncludedDit} | VAE={summary.IncludedVae} | Text={summary.IncludedTextEncoder} | Tokenizer={summary.EmbeddedTokenizer}\n" +
                (summary.GgufExport is not null ? $"  GGUF   : {summary.GgufExport.OutputPath} ({summary.GgufExport.EffectiveQuant}, {CheckpointInspector.FormatBytes(summary.GgufExport.OutputFileBytes)})\n" : ""));
            RefreshCheckpointsList();
            SetStatus($"Packaged brand-new model cleanly -> {Path.GetFileName(summary.SafeTensorsPath)}", "#10B981");
        }
        catch (Exception ex)
        {
            PkgSummaryBox.Text = $"Package failed: {ex.Message}";
            SetStatus($"Package failed: {ex.Message}", "#EF4444");
        }
        finally
        {
            RunPackageBtn.IsEnabled = true;
        }
    }

    private void InspectModelFile_Click(object sender, RoutedEventArgs e)
    {
        var dlg = CreateFileDialog("Inspect Model File (SafeTensors or GGUF)", "Model Files (*.safetensors;*.gguf)|*.safetensors;*.gguf", Path.Combine(ProjectDirBox.Text.Trim(), "out"));
        if (dlg.ShowDialog(this) == true) InspectModelPath(dlg.FileName);
    }

    private void InspectModelPath(string path)
    {
        try
        {
            var rep = CheckpointInspector.Inspect(path);
            var sb = new StringBuilder();
            sb.AppendLine($"File      : {Path.GetFileName(rep.FilePath)}");
            sb.AppendLine($"Format    : {rep.Format} v{rep.FormatVersion}");
            sb.AppendLine($"Arch      : {rep.DetectedArchitecture} ({rep.DetectedPrediction})");
            sb.AppendLine($"Params    : {rep.TotalParameters:N0} ({CheckpointInspector.FormatBytes(rep.FileSizeBytes)})");
            sb.AppendLine("\nCOMPONENTS:");
            foreach (var c in rep.ComponentBreakdown)
                sb.AppendLine($"  {c.Component,-12} {c.TensorCount,4:N0} tensors  {CheckpointInspector.FormatBytes(c.TotalBytes),9} [{c.PrimaryDtype}]");
            PkgSummaryBox.Text = sb.ToString();

            _allTensors = rep.Tensors
                .Select(t => new TensorGridRow(t.Component.ToString(), t.Dtype, $"[{string.Join(", ", t.Shape)}]", t.Name))
                .ToList();
            ApplyTensorFilter();
            SetStatus($"Inspected {Path.GetFileName(path)} ({rep.TensorCount:N0} tensors).", "#10B981");
        }
        catch (Exception ex)
        {
            PkgSummaryBox.Text = $"Inspect failed: {ex.Message}";
            SetStatus($"Inspect failed: {ex.Message}", "#EF4444");
        }
    }

    private void TensorFilter_Changed(object sender, TextChangedEventArgs e) => ApplyTensorFilter();

    private void ApplyTensorFilter()
    {
        string q = TensorFilterBox.Text.Trim();
        TensorGrid.ItemsSource = string.IsNullOrEmpty(q)
            ? _allTensors
            : _allTensors.Where(t => t.Name.Contains(q, StringComparison.OrdinalIgnoreCase) || t.Component.Contains(q, StringComparison.OrdinalIgnoreCase)).ToList();
    }

    private static BitmapImage LoadBitmapUnlocked(string filePath)
    {
        var bmp = new BitmapImage();
        bmp.BeginInit();
        bmp.CacheOption = BitmapCacheOption.OnLoad;
        bmp.CreateOptions = BitmapCreateOptions.IgnoreImageCache;
        bmp.UriSource = new Uri(Path.GetFullPath(filePath), UriKind.Absolute);
        bmp.EndInit();
        bmp.Freeze();
        return bmp;
    }

    private static BitmapImage LoadThumbnailUnlocked(string filePath, int decodeWidth)
    {
        var bmp = new BitmapImage();
        bmp.BeginInit();
        bmp.CacheOption = BitmapCacheOption.OnLoad;
        bmp.DecodePixelWidth = decodeWidth;
        bmp.UriSource = new Uri(Path.GetFullPath(filePath), UriKind.Absolute);
        bmp.EndInit();
        bmp.Freeze();
        return bmp;
    }
}
