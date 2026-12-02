// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-DiffusionForge-Commercial

using System.Globalization;
using System.IO;
using System.Text;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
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

    private readonly bool _isLoaded;
    private readonly string _defaultProjectsRoot;
    private readonly List<double> _lossHistory = new();
    private CancellationTokenSource? _trainCts;

    public MainWindow()
    {
        InitializeComponent();
        _defaultProjectsRoot = Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.UserProfile),
            "diffusion-forge-models");
        string defaultDir = Path.Combine(_defaultProjectsRoot, "my_image_model");
        ProjectDirBox.Text = defaultDir;
        SyncProjectPaths(defaultDir, "my_image_model");
        _isLoaded = true;
        RefreshBlueprintPreview();
    }

    private void TitleBar_MouseDown(object sender, MouseButtonEventArgs e)
    {
        if (e.ChangedButton == MouseButton.Left)
        {
            if (e.ClickCount == 2) ToggleMaximize();
            else DragMove();
        }
    }

    private void Minimize_Click(object sender, RoutedEventArgs e) => WindowState = WindowState.Minimized;
    private void Maximize_Click(object sender, RoutedEventArgs e) => ToggleMaximize();
    private void Close_Click(object sender, RoutedEventArgs e)
    {
        _trainCts?.Cancel();
        Close();
    }

    private void ToggleMaximize() =>
        WindowState = WindowState == WindowState.Maximized ? WindowState.Normal : WindowState.Maximized;

    private void Window_StateChanged(object? sender, EventArgs e)
    {
        RootFrameBorder.CornerRadius = WindowState == WindowState.Maximized ? new CornerRadius(0) : new CornerRadius(8);
    }

    private void NavChanged(object sender, RoutedEventArgs e)
    {
        if (!_isLoaded) return;
        TabSetup.Visibility = NavSetup.IsChecked == true ? Visibility.Visible : Visibility.Collapsed;
        TabImages.Visibility = NavImages.IsChecked == true ? Visibility.Visible : Visibility.Collapsed;
        TabTrain.Visibility = NavTrain.IsChecked == true ? Visibility.Visible : Visibility.Collapsed;
        TabGenerate.Visibility = NavGenerate.IsChecked == true ? Visibility.Visible : Visibility.Collapsed;
        TabPackage.Visibility = NavPackage.IsChecked == true ? Visibility.Visible : Visibility.Collapsed;
    }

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
                    StatusText.Text = $"Loaded training images folder: {first}";
                }
            }
            else if (File.Exists(first) && (first.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase) || first.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase)))
            {
                NavPackage.IsChecked = true;
                InspectModelPath(first);
            }
        }
    }

    // ==================== TAB 1: NEW MODEL & SETUP ====================

    private ScratchDitProfile BuildCurrentProfile()
    {
        FoundryMode mode = SetupModeBox.SelectedIndex == 1
            ? FoundryMode.HybridOpenLatent
            : FoundryMode.CleanRoomScratch;

        DitPreset preset = SetupPresetBox.SelectedIndex switch
        {
            1 => DitPreset.Tiny,
            2 => DitPreset.Small,
            3 => DitPreset.Base,
            4 => DitPreset.Large,
            5 => DitPreset.Xl,
            _ => DitPreset.Micro
        };

        ComputeTarget backend = SetupBackendBox.SelectedIndex == 1
            ? ComputeTarget.CloudTpuXla
            : ComputeTarget.LocalGpuOrCpu;

        string name = string.IsNullOrWhiteSpace(ProjectNameBox.Text) ? "my_image_model" : ProjectNameBox.Text.Trim();
        string projDir = string.IsNullOrWhiteSpace(ProjectDirBox.Text) ? Path.GetFullPath("./" + name) : ProjectDirBox.Text.Trim();

        return DitBlueprint.CreatePreset(preset, mode, backend, name) with
        {
            ProjectDir = projDir,
            RawImagesDir = RawImagesDirBox.Text.Trim()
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

        SideModelLbl.Text = $"Model: {profile.ModelName}";
        SideModeLbl.Text = $"Mode: {(profile.Mode == FoundryMode.CleanRoomScratch ? "100% Clean-Room" : "Hybrid Latent")}";
        SideParamsLbl.Text = $"Params: {est.TotalOwnedParameters / 1_000_000.0:0.0}M ({profile.Preset})";

        SetupPreviewBox.Text = DitBlueprint.FormatReport(profile, est);
    }

    private void BrowseProjectDir_Click(object sender, RoutedEventArgs e)
    {
        var dlg = new OpenFolderDialog { Title = "Select Directory for Your Brand-New Model Project" };
        if (dlg.ShowDialog() == true)
        {
            ProjectDirBox.Text = dlg.FolderName;
            SyncProjectPaths(dlg.FolderName, ProjectNameBox.Text.Trim());
        }
    }

    private void OpenProject_Click(object sender, RoutedEventArgs e)
    {
        var dlg = new OpenFolderDialog { Title = "Open Existing Diffusion Forge Model Project" };
        if (dlg.ShowDialog() == true)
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
            SetupModeBox.SelectedIndex = profile.Mode == FoundryMode.HybridOpenLatent ? 1 : 0;
            SetupPresetBox.SelectedIndex = profile.Preset switch
            {
                DitPreset.Tiny => 1,
                DitPreset.Small => 2,
                DitPreset.Base => 3,
                DitPreset.Large => 4,
                DitPreset.Xl => 5,
                _ => 0
            };
            SetupBackendBox.SelectedIndex = profile.Backend == ComputeTarget.CloudTpuXla ? 1 : 0;
            if (!string.IsNullOrWhiteSpace(profile.RawImagesDir)) RawImagesDirBox.Text = profile.RawImagesDir;
            SyncProjectPaths(profile.ProjectDir, profile.ModelName);
            RefreshBlueprintPreview();
            StatusText.Text = $"Opened model project: {profile.ModelName} ({profile.ProjectDir})";
        }
        catch (Exception ex)
        {
            SetupPreviewBox.Text = $"Could not open project: {ex.Message}";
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
                $"Created/Updated Model Project: {bundle.OutputDirectory}\nFiles generated ({bundle.Files.Count}):\n" +
                string.Join("\n", bundle.Files.Keys.Select(k => $"  - {k}")) +
                "\n\n" + DitBlueprint.FormatReport(bundle.Profile, bundle.Estimate);
            StatusText.Text = $"Model project ready at {bundle.OutputDirectory}. Next: Step 2 (Training Images).";
        }
        catch (Exception ex)
        {
            SetupPreviewBox.Text = $"Project init failed: {ex.Message}";
        }
    }

    private async void RunDoctor_Click(object sender, RoutedEventArgs e)
    {
        try
        {
            StatusText.Text = "Probing local Python / PyTorch / GPU environment...";
            string? dir = Directory.Exists(ProjectDirBox.Text.Trim()) ? ProjectDirBox.Text.Trim() : null;
            var rep = await FoundryRuntime.ProbeEnvironmentAsync(dir);
            SideEnvLbl.Text = rep.IsCleanRoomReady
                ? (rep.CudaAvailable ? $"Env: GPU ({rep.GpuName})" : "Env: CPU Ready")
                : "Env: Setup Needed";
            SetupPreviewBox.Text =
                $"ENVIRONMENT DOCTOR\n" +
                $"  Python              : {rep.ResolvedPython ?? "(not found)"} ({rep.PythonVersion})\n" +
                $"  PyTorch / CUDA      : torch={rep.HasTorch} ({rep.TorchVersion}) | CUDA={rep.CudaAvailable} {rep.GpuName}\n" +
                $"  Clean-Room Packages : torchvision={rep.HasTorchvision} | safetensors={rep.HasSafetensors} | pillow={rep.HasPillow}\n" +
                $"  Hybrid Packages     : diffusers={rep.HasDiffusers} | transformers={rep.HasTransformers}\n\n" +
                $"  {rep.Summary}";
            StatusText.Text = rep.Summary;
        }
        catch (Exception ex)
        {
            SetupPreviewBox.Text = $"Doctor failed: {ex.Message}";
        }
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
            var log = new Progress<string>(line =>
            {
                SetupPreviewBox.AppendText(line + Environment.NewLine);
                SetupPreviewBox.ScrollToEnd();
            });
            int rc = await FoundryRuntime.BootstrapProjectVenvAsync(dir, null, log);
            StatusText.Text = rc == 0 ? $"Isolated project .venv ready in {dir}" : $"venv setup exited with code {rc}";
            if (rc == 0) RunDoctor_Click(sender, e);
        }
        catch (Exception ex)
        {
            SetupPreviewBox.AppendText($"\nError: {ex.Message}\n");
        }
        finally
        {
            SetupVenvBtn.IsEnabled = true;
        }
    }

    // ==================== TAB 2: TRAINING IMAGES ====================

    private void BrowseRawImages_Click(object sender, RoutedEventArgs e)
    {
        var dlg = new OpenFolderDialog { Title = "Select Raw Training Images Folder" };
        if (dlg.ShowDialog() == true) RawImagesDirBox.Text = dlg.FolderName;
    }

    private void BrowseShardsDir_Click(object sender, RoutedEventArgs e)
    {
        var dlg = new OpenFolderDialog { Title = "Select Output Shards Folder" };
        if (dlg.ShowDialog() == true) ShardsDirBox.Text = dlg.FolderName;
    }

    private async void FallbackCaptions_Click(object sender, RoutedEventArgs e)
    {
        string rawDir = RawImagesDirBox.Text.Trim();
        if (string.IsNullOrWhiteSpace(rawDir) || !Directory.Exists(rawDir))
        {
            ImagesLogBox.Text = "Select an existing Raw Training Images Folder first.";
            return;
        }
        try
        {
            var (written, skipped) = await DatasetFoundry.GenerateFallbackCaptionsAsync(rawDir, overwriteExisting: false);
            ImagesLogBox.AppendText($"[Captions] Auto-generated {written:N0} filename/folder .txt captions (skipped {skipped:N0} existing).\n");
            StatusText.Text = $"Generated {written:N0} fallback captions cleanly.";
        }
        catch (Exception ex)
        {
            ImagesLogBox.AppendText($"[Error] {ex.Message}\n");
        }
    }

    private async void RunCurate_Click(object sender, RoutedEventArgs e)
    {
        try
        {
            string rawDir = RawImagesDirBox.Text.Trim();
            if (string.IsNullOrWhiteSpace(rawDir) || !Directory.Exists(rawDir))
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
            var progress = new Progress<string>(msg =>
            {
                StatusText.Text = msg;
                ImagesLogBox.AppendText(msg + Environment.NewLine);
            });

            var summary = await DatasetFoundry.CurateAndShardAsync(new DatasetFoundryOptions
            {
                InputDirectory = rawDir,
                OutputShardsDirectory = shardsDir,
                TargetResolution = res,
                MinShortSide = minSide,
                SamplesPerShard = shardSize,
                DeduplicateSha256 = CurateDedupeCheck.IsChecked == true,
                RequireCaption = CurateRequireCapCheck.IsChecked == true
            }, progress);

            ImagesLogBox.AppendText($"\nSHARDING COMPLETE: {summary.KeptSamples:N0} / {summary.TotalFilesScanned:N0} kept ({summary.CaptionedSamples:N0} captioned) -> {summary.Shards.Count:N0} POSIX .tar shards ({CheckpointInspector.FormatBytes(summary.TotalPackedBytes)})\n");
            ImagesLogBox.AppendText($"Rejected: corrupt={summary.RejectedCorrupt}, animated={summary.RejectedAnimatedOrUnsupported}, lowRes={summary.RejectedLowRes}, aspect={summary.RejectedExtremeAspect}, dupes={summary.RejectedDuplicates}, noCap={summary.RejectedMissingCaption}\n");
            StatusText.Text = $"Packed {summary.KeptSamples:N0} training images into {summary.Shards.Count:N0} shards. Next: Step 3 (Train).";
        }
        catch (Exception ex)
        {
            ImagesLogBox.AppendText($"\nError: {ex.Message}\n");
        }
        finally
        {
            RunCurateBtn.IsEnabled = true;
        }
    }

    private VisionCaptionOptions BuildCaptionOptions() => new()
    {
        EndpointUrl = string.IsNullOrWhiteSpace(CaptionEndpointBox.Text) ? "http://127.0.0.1:11436" : CaptionEndpointBox.Text.Trim(),
        ModelName = string.IsNullOrWhiteSpace(CaptionModelBox.Text) ? "auto" : CaptionModelBox.Text.Trim(),
        Style = CaptionStyleBox.SelectedIndex == 1 ? FoundryCaptionStyle.ShortTags : FoundryCaptionStyle.DenseProse
    };

    private async void ProbeVision_Click(object sender, RoutedEventArgs e)
    {
        try
        {
            var (vision, models) = await VisionShardCaptioner.DiscoverVisionModelsAsync(CaptionEndpointBox.Text.Trim());
            if (models.Count > 0 && CaptionModelBox.Text.Trim().Equals("auto", StringComparison.OrdinalIgnoreCase))
                CaptionModelBox.Text = models[0];
            ImagesLogBox.Text = $"Vision Server: {CaptionEndpointBox.Text.Trim()} | /health vision={vision}\nModels:\n" +
                                (models.Count == 0 ? "  (none found — or click 'Auto-Caption From Filenames')" : string.Join("\n", models.Select(m => $"  - {m}")));
        }
        catch (Exception ex)
        {
            ImagesLogBox.Text = $"Probe error: {ex.Message}";
        }
    }

    private async void TestCaptionImage_Click(object sender, RoutedEventArgs e)
    {
        var dlg = new OpenFileDialog { Filter = "Images (*.png;*.jpg;*.jpeg;*.webp;*.bmp)|*.png;*.jpg;*.jpeg;*.webp;*.bmp" };
        if (dlg.ShowDialog() != true) return;
        try
        {
            var prev = await VisionShardCaptioner.TestSingleImageAsync(dlg.FileName, BuildCaptionOptions());
            ImagesLogBox.Text = $"Vision Preview ({prev.ResolvedModel} | {prev.ElapsedMs} ms):\n\n{prev.CleanedCaption}";
        }
        catch (Exception ex)
        {
            ImagesLogBox.Text = $"Preview failed: {ex.Message}";
        }
    }

    private async void RunCaptionDir_Click(object sender, RoutedEventArgs e)
    {
        string rawDir = RawImagesDirBox.Text.Trim();
        if (string.IsNullOrWhiteSpace(rawDir) || !Directory.Exists(rawDir))
        {
            ImagesLogBox.Text = "Select an existing Raw Training Images Folder first.";
            return;
        }
        try
        {
            RunCaptionBtn.IsEnabled = false;
            var progress = new Progress<string>(msg => ImagesLogBox.AppendText(msg + Environment.NewLine));
            var summary = await VisionShardCaptioner.CaptionDirectoryAsync(rawDir, BuildCaptionOptions(), progress);
            ImagesLogBox.AppendText($"\nVision Captioning Done ({summary.ResolvedModel}): written={summary.Captioned:N0}, skipped={summary.SkippedExisting:N0}, refused={summary.SkippedRefusals:N0}, failed={summary.Failed:N0}\n");
        }
        catch (Exception ex)
        {
            ImagesLogBox.AppendText($"\nError: {ex.Message}\n");
        }
        finally
        {
            RunCaptionBtn.IsEnabled = true;
        }
    }

    // ==================== TAB 3: TRAIN FROM SCRATCH ====================

    private async void StartTrain_Click(object sender, RoutedEventArgs e)
    {
        string projDir = ProjectDirBox.Text.Trim();
        if (!File.Exists(Path.Combine(projDir, "project.json")))
        {
            InitProject_Click(sender, e);
        }

        (string phase, int stage) = TrainPhaseBox.SelectedIndex switch
        {
            1 => ("vae", 1),
            2 => ("dit", 1),
            3 => ("dit", 2),
            4 => ("dit", 3),
            5 => ("precache", 1),
            _ => ("all", 1)
        };
        int maxSteps = int.TryParse(TrainStepsOverrideBox.Text, CultureInfo.InvariantCulture, out int ms) ? ms : 0;

        _lossHistory.Clear();
        RedrawLossChart();
        TrainLogBox.Clear();
        TrainProgressBar.Value = 0;
        StartTrainBtn.IsEnabled = false;
        StopTrainBtn.IsEnabled = true;
        _trainCts = new CancellationTokenSource();

        var log = new Progress<string>(line =>
        {
            TrainLogBox.AppendText(line + Environment.NewLine);
            TrainLogBox.ScrollToEnd();
        });
        var telemetry = new Progress<TrainingTelemetryEvent>(HandleTelemetry);

        try
        {
            int rc = await FoundryRuntime.RunTrainingAsync(new TrainingRunOptions
            {
                ProjectDirectory = projDir,
                Phase = phase,
                Stage = stage,
                SyntheticSmokeTest = TrainSyntheticCheck.IsChecked == true,
                MaxStepsOverride = maxSteps,
                ShardsDirOverride = string.IsNullOrWhiteSpace(ShardsDirBox.Text) ? null : ShardsDirBox.Text.Trim(),
                RawImagesDirOverride = string.IsNullOrWhiteSpace(RawImagesDirBox.Text) ? null : RawImagesDirBox.Text.Trim(),
                ValidationPrompt = string.IsNullOrWhiteSpace(TrainValPromptBox.Text) ? null : TrainValPromptBox.Text.Trim()
            }, log, telemetry, _trainCts.Token);

            StatusText.Text = rc == 0
                ? "Training complete! Jump to Step 4 (Generate & Test) or Step 5 (Package & Export)."
                : $"Training stopped with exit code {rc}.";
        }
        catch (OperationCanceledException)
        {
            TrainLogBox.AppendText("\n[Train] Stopped by user.\n");
            StatusText.Text = "Training stopped by user.";
        }
        catch (Exception ex)
        {
            TrainLogBox.AppendText($"\n[Train Error] {ex.Message}\n");
            StatusText.Text = $"Training failed: {ex.Message}";
        }
        finally
        {
            StartTrainBtn.IsEnabled = true;
            StopTrainBtn.IsEnabled = false;
            _trainCts?.Dispose();
            _trainCts = null;
        }
    }

    private void StopTrain_Click(object sender, RoutedEventArgs e) => _trainCts?.Cancel();

    private void HandleTelemetry(TrainingTelemetryEvent ev)
    {
        if (ev.EventType == "step")
        {
            string tag = ev.Phase.ToUpperInvariant() + (ev.Stage > 0 ? $" S{ev.Stage}" : "");
            LiveStepLbl.Text = $"{tag} {ev.Step:N0}/{ev.TotalSteps:N0}";
            LiveLossLbl.Text = $"{ev.Loss:0.00000}";
            LiveSpeedLbl.Text = $"{ev.StepsPerSec:0.00} step/s";
            LiveLrLbl.Text = $"{ev.LearningRate:0.##E-0}";
            if (ev.TotalSteps > 0) TrainProgressBar.Value = Math.Clamp(100.0 * ev.Step / ev.TotalSteps, 0, 100);

            if (ev.Loss > 0 && double.IsFinite(ev.Loss))
            {
                _lossHistory.Add(ev.Loss);
                if (_lossHistory.Count > 300) _lossHistory.RemoveAt(0);
                RedrawLossChart();
            }

            if (!string.IsNullOrWhiteSpace(ev.SampleImagePath) && File.Exists(ev.SampleImagePath))
            {
                TrainSampleImage.Source = LoadBitmapUnlocked(ev.SampleImagePath);
                SamplePreviewTitle.Text = $"LIVE SAMPLE — {tag} STEP {ev.Step:N0}";
            }
        }
        else if (ev.EventType == "done")
        {
            TrainProgressBar.Value = 100;
            LiveStepLbl.Text = $"{ev.Phase.ToUpperInvariant()} DONE";
        }
    }

    private void LossChart_SizeChanged(object sender, SizeChangedEventArgs e) => RedrawLossChart();

    private void RedrawLossChart()
    {
        LossChartCanvas.Children.Clear();
        double w = LossChartCanvas.ActualWidth;
        double h = LossChartCanvas.ActualHeight;
        if (w < 20 || h < 20 || _lossHistory.Count < 2) return;

        double min = _lossHistory.Min();
        double max = _lossHistory.Max();
        double span = Math.Max(1e-6, max - min);

        var line = new Polyline
        {
            Stroke = new SolidColorBrush(Color.FromRgb(6, 182, 212)),
            StrokeThickness = 2.0
        };
        for (int i = 0; i < _lossHistory.Count; i++)
        {
            double x = 8 + (w - 16) * i / (_lossHistory.Count - 1);
            double y = (h - 10) - (h - 20) * ((_lossHistory[i] - min) / span);
            line.Points.Add(new Point(x, y));
        }
        LossChartCanvas.Children.Add(line);
    }

    // ==================== TAB 4: GENERATE & TEST ====================

    private void RandomSeed_Click(object sender, RoutedEventArgs e)
    {
        GenSeedBox.Text = Random.Shared.Next(1, 999999).ToString(CultureInfo.InvariantCulture);
    }

    private async void RunGenerate_Click(object sender, RoutedEventArgs e)
    {
        string projDir = ProjectDirBox.Text.Trim();
        string prompt = GenPromptBox.Text.Trim();
        if (string.IsNullOrWhiteSpace(prompt)) return;

        int steps = int.TryParse(GenStepsBox.Text, CultureInfo.InvariantCulture, out int st) ? st : 28;
        double cfg = double.TryParse(GenCfgBox.Text, CultureInfo.InvariantCulture, out double cf) ? cf : 5.0;
        int seed = int.TryParse(GenSeedBox.Text, CultureInfo.InvariantCulture, out int sd) ? sd : 42;
        int res = int.TryParse(GenResBox.Text, CultureInfo.InvariantCulture, out int rs) ? rs : 0;

        try
        {
            RunGenerateBtn.IsEnabled = false;
            GenLogBox.Clear();
            var log = new Progress<string>(line => GenLogBox.AppendText(line + Environment.NewLine));
            string imgPath = await FoundryRuntime.RunGenerateAsync(new GenerateImageOptions
            {
                ProjectDirectory = projDir,
                Prompt = prompt,
                Steps = steps,
                CfgScale = cfg,
                Seed = seed,
                Resolution = res
            }, log);

            if (File.Exists(imgPath))
            {
                GeneratedPreviewImage.Source = LoadBitmapUnlocked(imgPath);
                StatusText.Text = $"Generated image -> {imgPath}";
            }
        }
        catch (Exception ex)
        {
            GenLogBox.AppendText($"\nError: {ex.Message}\n");
            StatusText.Text = $"Generation failed: {ex.Message}";
        }
        finally
        {
            RunGenerateBtn.IsEnabled = true;
        }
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
            var progress = new Progress<string>(msg => StatusText.Text = msg);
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
            StatusText.Text = $"Packaged brand-new model cleanly -> {Path.GetFileName(summary.SafeTensorsPath)}";
        }
        catch (Exception ex)
        {
            PkgSummaryBox.Text = $"Package failed: {ex.Message}";
            StatusText.Text = $"Package failed: {ex.Message}";
        }
        finally
        {
            RunPackageBtn.IsEnabled = true;
        }
    }

    private void InspectModelFile_Click(object sender, RoutedEventArgs e)
    {
        var dlg = new OpenFileDialog { Filter = "Model Files (*.safetensors;*.gguf)|*.safetensors;*.gguf" };
        if (dlg.ShowDialog() == true) InspectModelPath(dlg.FileName);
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
            TensorGrid.ItemsSource = rep.Tensors
                .Select(t => new TensorGridRow(t.Component.ToString(), t.Dtype, $"[{string.Join(", ", t.Shape)}]", t.Name))
                .ToList();
        }
        catch (Exception ex)
        {
            PkgSummaryBox.Text = $"Inspect failed: {ex.Message}";
        }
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
}
