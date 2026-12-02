using System.Globalization;
using System.IO;
using System.Text;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using DiffusionForge.Core;
using Microsoft.Win32;

namespace DiffusionForge.App;

public partial class MainWindow : Window
{
    private sealed record TensorGridRow(
        string Component,
        string BlockGroup,
        string Dtype,
        string ShapeText,
        string Name);

    private readonly bool _isLoaded;
    private List<TensorGridRow> _allTensors = new();

    public MainWindow()
    {
        InitializeComponent();
        _isLoaded = true;
        RefreshScratchBlueprint();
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
    private void Close_Click(object sender, RoutedEventArgs e) => Close();

    private void ToggleMaximize() =>
        WindowState = WindowState == WindowState.Maximized ? WindowState.Normal : WindowState.Maximized;

    private void Window_StateChanged(object? sender, EventArgs e)
    {
        RootFrameBorder.CornerRadius = WindowState == WindowState.Maximized ? new CornerRadius(0) : new CornerRadius(8);
    }

    private void NavChanged(object sender, RoutedEventArgs e)
    {
        if (!_isLoaded) return;
        TabInspect.Visibility = NavInspect.IsChecked == true ? Visibility.Visible : Visibility.Collapsed;
        TabForge.Visibility = NavForge.IsChecked == true ? Visibility.Visible : Visibility.Collapsed;
        TabMerge.Visibility = NavMerge.IsChecked == true ? Visibility.Visible : Visibility.Collapsed;
        TabGguf.Visibility = NavGguf.IsChecked == true ? Visibility.Visible : Visibility.Collapsed;
        TabTrain.Visibility = NavTrain.IsChecked == true ? Visibility.Visible : Visibility.Collapsed;
        TabFoundry.Visibility = NavFoundry.IsChecked == true ? Visibility.Visible : Visibility.Collapsed;
        TabScratch.Visibility = NavScratch.IsChecked == true ? Visibility.Visible : Visibility.Collapsed;
    }

    private async void Window_Drop(object sender, DragEventArgs e)
    {
        if (e.Data.GetDataPresent(DataFormats.FileDrop) &&
            e.Data.GetData(DataFormats.FileDrop) is string[] files &&
            files.Length > 0 &&
            File.Exists(files[0]))
        {
            InspectPathBox.Text = files[0];
            await InspectFileAsync(files[0]);
        }
    }

    private void BrowseInspect_Click(object sender, RoutedEventArgs e)
    {
        var dlg = new OpenFileDialog { Filter = "Checkpoints (*.safetensors;*.gguf)|*.safetensors;*.gguf|All Files (*.*)|*.*" };
        if (dlg.ShowDialog() == true) InspectPathBox.Text = dlg.FileName;
    }

    private void BrowseVae_Click(object sender, RoutedEventArgs e)
    {
        var dlg = new OpenFileDialog { Filter = "VAE SafeTensors (*.safetensors)|*.safetensors" };
        if (dlg.ShowDialog() == true) ForgeVaeBox.Text = dlg.FileName;
    }

    private async void RunInspect_Click(object sender, RoutedEventArgs e)
    {
        if (!string.IsNullOrWhiteSpace(InspectPathBox.Text))
        {
            await InspectFileAsync(InspectPathBox.Text.Trim());
        }
    }

    private async Task InspectFileAsync(string path)
    {
        try
        {
            StatusText.Text = $"Inspecting {path}...";
            var report = await Task.Run(() => CheckpointInspector.Inspect(path));

            KpiArch.Text = $"{report.DetectedArchitecture}";
            KpiTensors.Text = report.TensorCount.ToString("N0");
            KpiParams.Text = $"{report.TotalParameters / 1_000_000.0:0.0}M";
            KpiComps.Text = $"{(report.HasBackbone ? "Net " : "")}{(report.HasVae ? "VAE " : "")}{(report.HasTextEncoder ? "TE" : "")}".Trim();

            SideArchLbl.Text = $"Arch: {report.DetectedArchitecture}";
            SideSizeLbl.Text = $"Size: {CheckpointInspector.FormatBytes(report.FileSizeBytes)}";
            SideEmaLbl.Text = $"EMA Bloat: {CheckpointInspector.FormatBytes(report.EmaBytes)}";

            var sb = new StringBuilder();
            sb.AppendLine($"Format    : {report.Format} v{report.FormatVersion}");
            sb.AppendLine($"Pred Type : {report.DetectedPrediction}");
            sb.AppendLine($"File Size : {CheckpointInspector.FormatBytes(report.FileSizeBytes)}");
            sb.AppendLine("\nCOMPONENTS:");
            foreach (var c in report.ComponentBreakdown)
            {
                sb.AppendLine($"  {c.Component,-12} {c.TensorCount,4:N0} tensors  {CheckpointInspector.FormatBytes(c.TotalBytes),9}  [{c.PrimaryDtype}]");
            }
            if (report.Warnings.Count > 0)
            {
                sb.AppendLine("\nWARNINGS:");
                foreach (string w in report.Warnings) sb.AppendLine($"  ! {w}");
            }
            InspectSummaryBox.Text = sb.ToString();

            _allTensors = report.Tensors
                .Select(t => new TensorGridRow(
                    t.Component.ToString(),
                    t.BlockGroup.ToString(),
                    t.Dtype,
                    $"[{string.Join(", ", t.Shape)}]",
                    t.Name))
                .ToList();
            ApplyTensorFilter();

            if (string.IsNullOrWhiteSpace(ForgeInBox.Text)) ForgeInBox.Text = path;
            if (string.IsNullOrWhiteSpace(MergeABox.Text)) MergeABox.Text = path;
            if (string.IsNullOrWhiteSpace(GgufInBox.Text)) GgufInBox.Text = path;

            StatusText.Text = $"Inspected {Path.GetFileName(path)}: {report.DetectedArchitecture} ({report.TensorCount:N0} tensors).";
        }
        catch (Exception ex)
        {
            StatusText.Text = $"Inspect failed: {ex.Message}";
        }
    }

    private void TensorFilter_Changed(object sender, TextChangedEventArgs e) => ApplyTensorFilter();

    private void ApplyTensorFilter()
    {
        string q = TensorFilterBox.Text.Trim();
        TensorGrid.ItemsSource = string.IsNullOrEmpty(q)
            ? _allTensors
            : _allTensors.Where(t => t.Name.Contains(q, StringComparison.OrdinalIgnoreCase)).ToList();
    }

    private async void RunForge_Click(object sender, RoutedEventArgs e)
    {
        try
        {
            string input = ForgeInBox.Text.Trim();
            string output = string.IsNullOrWhiteSpace(ForgeOutBox.Text)
                ? Path.Combine(Path.GetDirectoryName(input) ?? ".", Path.GetFileNameWithoutExtension(input) + "_forged.safetensors")
                : ForgeOutBox.Text.Trim();
            ForgeOutBox.Text = output;

            ScalarPrecision prec = ForgePrecisionBox.SelectedIndex switch
            {
                1 => ScalarPrecision.Fp16,
                2 => ScalarPrecision.Fp32,
                3 => ScalarPrecision.Preserve,
                _ => ScalarPrecision.Bf16
            };

            RunForgeBtn.IsEnabled = false;
            var progress = new Progress<string>(msg => StatusText.Text = msg);
            var summary = await Task.Run(() => CheckpointBuilder.Forge(new CheckpointForgeRecipe
            {
                PrimaryCheckpointPath = input,
                OutputPath = output,
                SwapVaePath = string.IsNullOrWhiteSpace(ForgeVaeBox.Text) ? null : ForgeVaeBox.Text.Trim(),
                PruneEmaWeights = ForgePruneEmaCheck.IsChecked == true,
                KeepVaeFp32 = ForgeKeepVaeFp32Check.IsChecked == true,
                TargetPrecision = prec
            }, progress));

            ForgeLogBox.Text = $"Forged: {summary.OutputPath}\nSize: {CheckpointInspector.FormatBytes(summary.OutputFileBytes)}\nWritten: {summary.WrittenTensors:N0} tensors\nPruned EMA: {summary.PrunedEmaTensors:N0} ({CheckpointInspector.FormatBytes(summary.PrunedEmaBytes)})\nSwapped VAE: {summary.SwappedVaeTensors:N0}";
            StatusText.Text = $"Forged {Path.GetFileName(output)} cleanly.";
        }
        catch (Exception ex)
        {
            ForgeLogBox.Text = $"Error: {ex.Message}";
            StatusText.Text = $"Forge failed: {ex.Message}";
        }
        finally
        {
            RunForgeBtn.IsEnabled = true;
        }
    }

    private async void RunMerge_Click(object sender, RoutedEventArgs e)
    {
        try
        {
            string modelA = MergeABox.Text.Trim();
            string modelB = MergeBBox.Text.Trim();
            string lora = BakeLoraPathBox.Text.Trim();
            string outPath = string.IsNullOrWhiteSpace(MergeOutBox.Text)
                ? Path.Combine(Path.GetDirectoryName(modelA) ?? ".", Path.GetFileNameWithoutExtension(modelA) + "_merged.safetensors")
                : MergeOutBox.Text.Trim();
            MergeOutBox.Text = outPath;

            double inA = double.TryParse(MergeInAlphaBox.Text, CultureInfo.InvariantCulture, out double ia) ? ia : 0.5;
            double midA = double.TryParse(MergeMidAlphaBox.Text, CultureInfo.InvariantCulture, out double ma) ? ma : 0.5;
            double outA = double.TryParse(MergeOutAlphaBox.Text, CultureInfo.InvariantCulture, out double oa) ? oa : 0.5;
            double loraStr = double.TryParse(BakeLoraStrengthBox.Text, CultureInfo.InvariantCulture, out double ls) ? ls : 1.0;

            RunMergeBtn.IsEnabled = false;
            var progress = new Progress<string>(msg => StatusText.Text = msg);
            var summary = await Task.Run(() => CheckpointBuilder.Forge(new CheckpointForgeRecipe
            {
                PrimaryCheckpointPath = modelA,
                SecondaryCheckpointPath = string.IsNullOrWhiteSpace(modelB) ? null : modelB,
                OutputPath = outPath,
                MergeWeights = new BlockWeightProfile
                {
                    BaseAlpha = midA,
                    InputBlocksAlpha = inA,
                    MiddleBlockAlpha = midA,
                    OutputBlocksAlpha = outA,
                    Method = MergeSlerpCheck.IsChecked == true ? MergeMethod.Slerp : MergeMethod.LinearWeightedSum
                },
                LorasToBake = string.IsNullOrWhiteSpace(lora) ? Array.Empty<LoraBakeSpec>() : [new LoraBakeSpec { LoraPath = lora, Strength = loraStr }]
            }, progress));

            MergeLogBox.Text = $"Built: {summary.OutputPath}\nSize: {CheckpointInspector.FormatBytes(summary.OutputFileBytes)}\nMerged Tensors: {summary.MergedTensors:N0}\nBaked LoRA Mats: {summary.BakedLoraTargets:N0}";
            StatusText.Text = $"Merge / Bake complete -> {Path.GetFileName(outPath)}";
        }
        catch (Exception ex)
        {
            MergeLogBox.Text = $"Error: {ex.Message}";
            StatusText.Text = $"Merge failed: {ex.Message}";
        }
        finally
        {
            RunMergeBtn.IsEnabled = true;
        }
    }

    private async void RunExportGguf_Click(object sender, RoutedEventArgs e)
    {
        try
        {
            string inPath = GgufInBox.Text.Trim();
            string outPath = string.IsNullOrWhiteSpace(GgufOutBox.Text)
                ? Path.ChangeExtension(inPath, ".gguf")
                : GgufOutBox.Text.Trim();
            GgufOutBox.Text = outPath;

            GgufQuantType qt = GgufQuantBox.SelectedIndex switch
            {
                1 => GgufQuantType.BF16,
                2 => GgufQuantType.F16,
                3 => GgufQuantType.F32,
                _ => GgufQuantType.Q8_0
            };

            ExportGgufBtn.IsEnabled = false;
            var progress = new Progress<string>(msg => StatusText.Text = msg);
            var summary = await Task.Run(() => GgufDiffusionExporter.Export(new GgufExportOptions
            {
                InputSafeTensorsPath = inPath,
                OutputGgufPath = outPath,
                QuantType = qt,
                BackboneOnly = GgufBackboneOnlyCheck.IsChecked == true
            }, progress));

            GgufLogBox.Text = $"Exported GGUF: {summary.OutputPath}\nArch: {summary.ArchTag} ({summary.EffectiveQuant})\nTensors: {summary.ExportedTensors:N0} ({summary.QuantizedTensors:N0} Q8_0 quantized)\nSize: {CheckpointInspector.FormatBytes(summary.OutputFileBytes)}";
            StatusText.Text = $"GGUF exported cleanly -> {Path.GetFileName(outPath)}";
        }
        catch (Exception ex)
        {
            GgufLogBox.Text = $"Error: {ex.Message}";
            StatusText.Text = $"GGUF export failed: {ex.Message}";
        }
        finally
        {
            ExportGgufBtn.IsEnabled = true;
        }
    }

    private async void ProbeHaven_Click(object sender, RoutedEventArgs e)
    {
        var snap = await HavenDiffusionClient.ProbeAsync(HavenUrlBox.Text.Trim());
        GgufLogBox.Text = snap.IsReachable
            ? $"Haven Diffusion Online: {snap.ServerUrl}\nModels ({snap.Models.Count}):\n" + string.Join("\n", snap.Models.Select(m => $"  - {m}"))
            : $"Haven Diffusion Unreachable ({snap.ServerUrl}): {snap.ErrorMessage}";
    }

    private CheckpointTrainProfile BuildTrainProfile()
    {
        DiffusionArch arch = TrainArchBox.SelectedIndex switch
        {
            0 => DiffusionArch.Sd15,
            2 => DiffusionArch.PonyXl,
            3 => DiffusionArch.Flux1,
            _ => DiffusionArch.Sdxl
        };
        ComputeTarget backend = TrainBackendBox.SelectedIndex == 1 ? ComputeTarget.CloudTpuXla : ComputeTarget.CudaDiffusers;
        string name = string.IsNullOrWhiteSpace(TrainNameBox.Text) ? "custom_ckpt_v1" : TrainNameBox.Text.Trim();
        return TrainingPipelineEmitter.CreateDefaultProfile(arch, backend, name);
    }

    private void PreviewTrain_Click(object sender, RoutedEventArgs e)
    {
        var bundle = TrainingPipelineEmitter.Emit(BuildTrainProfile());
        var first = bundle.Files.First();
        TrainPreviewBox.Text = $"# Preview: {first.Key}\n{first.Value}";
    }

    private void EmitTrain_Click(object sender, RoutedEventArgs e)
    {
        var dlg = new OpenFolderDialog { Title = "Select Output Directory for Training Pipeline" };
        if (dlg.ShowDialog() == true)
        {
            var bundle = TrainingPipelineEmitter.Emit(BuildTrainProfile(), dlg.FolderName);
            TrainPreviewBox.Text = $"Emitted {bundle.Files.Count} files to {bundle.OutputDirectory}:\n" + string.Join("\n", bundle.Files.Keys.Select(k => $"  - {k}"));
            StatusText.Text = $"Emitted training bundle to {bundle.OutputDirectory}";
        }
    }

    // ==================== TAB 6: DATA FOUNDRY & VISION CAPTIONER ====================

    private void BrowseFoundryRaw_Click(object sender, RoutedEventArgs e)
    {
        var dlg = new OpenFolderDialog { Title = "Select Raw Image Dataset Directory" };
        if (dlg.ShowDialog() == true) FoundryRawDirBox.Text = dlg.FolderName;
    }

    private void BrowseFoundryShards_Click(object sender, RoutedEventArgs e)
    {
        var dlg = new OpenFolderDialog { Title = "Select Output Directory for POSIX .tar Shards" };
        if (dlg.ShowDialog() == true) FoundryShardsDirBox.Text = dlg.FolderName;
    }

    private async void RunCurate_Click(object sender, RoutedEventArgs e)
    {
        try
        {
            string rawDir = FoundryRawDirBox.Text.Trim();
            if (string.IsNullOrWhiteSpace(rawDir))
            {
                FoundryLogBox.Text = "Select a Raw Images Directory first.";
                return;
            }
            string shardsDir = string.IsNullOrWhiteSpace(FoundryShardsDirBox.Text)
                ? Path.Combine(rawDir, "_shards")
                : FoundryShardsDirBox.Text.Trim();
            FoundryShardsDirBox.Text = shardsDir;

            int res = FoundryResBox.SelectedIndex switch { 0 => 256, 2 => 1024, _ => 512 };
            int minSide = int.TryParse(FoundryMinSideBox.Text, CultureInfo.InvariantCulture, out int ms) ? ms : 256;
            int shardSize = int.TryParse(FoundryShardSizeBox.Text, CultureInfo.InvariantCulture, out int ss) ? ss : 1000;

            RunCurateBtn.IsEnabled = false;
            FoundryLogBox.Clear();
            var progress = new Progress<string>(msg =>
            {
                StatusText.Text = msg;
                FoundryLogBox.AppendText(msg + Environment.NewLine);
            });

            var summary = await DatasetFoundry.CurateAndShardAsync(new DatasetFoundryOptions
            {
                InputDirectory = rawDir,
                OutputShardsDirectory = shardsDir,
                TargetResolution = res,
                MinShortSide = minSide,
                SamplesPerShard = shardSize,
                DeduplicateSha256 = FoundryDedupeCheck.IsChecked == true,
                RequireCaption = FoundryRequireCapCheck.IsChecked == true
            }, progress);

            FoundryLogBox.AppendText($"\nDONE: {summary.KeptSamples:N0} / {summary.TotalFilesScanned:N0} kept ({summary.CaptionedSamples:N0} captioned) -> {summary.Shards.Count:N0} POSIX .tar shards ({CheckpointInspector.FormatBytes(summary.TotalPackedBytes)})\n");
            FoundryLogBox.AppendText($"Rejected: corrupt={summary.RejectedCorrupt}, animated={summary.RejectedAnimatedOrUnsupported}, lowRes={summary.RejectedLowRes}, aspect={summary.RejectedExtremeAspect}, dupes={summary.RejectedDuplicates}, noCap={summary.RejectedMissingCaption}\n");
            FoundryLogBox.AppendText($"Manifest: {summary.ManifestPath}\n");
            StatusText.Text = $"Curated {summary.KeptSamples:N0} samples into {summary.Shards.Count:N0} .tar shards.";
        }
        catch (Exception ex)
        {
            FoundryLogBox.AppendText($"\nError: {ex.Message}\n");
            StatusText.Text = $"Curation failed: {ex.Message}";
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
        Style = CaptionStyleBox.SelectedIndex == 1 ? FoundryCaptionStyle.ShortTags : FoundryCaptionStyle.DenseProse,
        OverwriteExisting = CaptionOverwriteCheck.IsChecked == true
    };

    private async void ProbeVision_Click(object sender, RoutedEventArgs e)
    {
        try
        {
            string url = CaptionEndpointBox.Text.Trim();
            StatusText.Text = $"Probing vision server at {url}...";
            var (visionConfirmed, models) = await VisionShardCaptioner.DiscoverVisionModelsAsync(url);
            if (models.Count > 0 && CaptionModelBox.Text.Trim().Equals("auto", StringComparison.OrdinalIgnoreCase))
            {
                CaptionModelBox.Text = models[0];
            }
            FoundryLogBox.Text = $"Vision Endpoint: {url}\nNative SigLIP /health vision={visionConfirmed}\nDiscovered Models ({models.Count}):\n" +
                                 (models.Count == 0 ? "  (none — ensure haven-server or Ollama is running)" : string.Join("\n", models.Select(m => $"  - {m}")));
            StatusText.Text = models.Count > 0 ? $"Vision server ready ({models[0]})." : "No vision models discovered.";
        }
        catch (Exception ex)
        {
            FoundryLogBox.Text = $"Probe error: {ex.Message}";
        }
    }

    private async void TestCaptionImage_Click(object sender, RoutedEventArgs e)
    {
        var dlg = new OpenFileDialog { Filter = "Images (*.png;*.jpg;*.jpeg;*.webp;*.bmp)|*.png;*.jpg;*.jpeg;*.webp;*.bmp" };
        if (dlg.ShowDialog() != true) return;
        try
        {
            StatusText.Text = $"Captioning preview image {Path.GetFileName(dlg.FileName)}...";
            var prev = await VisionShardCaptioner.TestSingleImageAsync(dlg.FileName, BuildCaptionOptions());
            FoundryLogBox.Text = $"Vision Preview ({prev.ResolvedModel} | {prev.ElapsedMs} ms | refusal={prev.WasRefusal}):\n\n{prev.CleanedCaption}";
            StatusText.Text = $"Preview caption finished in {prev.ElapsedMs} ms.";
        }
        catch (Exception ex)
        {
            FoundryLogBox.Text = $"Test caption failed: {ex.Message}";
            StatusText.Text = $"Test caption failed: {ex.Message}";
        }
    }

    private async void RunCaptionDir_Click(object sender, RoutedEventArgs e)
    {
        string rawDir = FoundryRawDirBox.Text.Trim();
        if (string.IsNullOrWhiteSpace(rawDir) || !Directory.Exists(rawDir))
        {
            FoundryLogBox.Text = "Select an existing Raw Images Directory first.";
            return;
        }

        try
        {
            RunCaptionBtn.IsEnabled = false;
            FoundryLogBox.Clear();
            var progress = new Progress<string>(msg =>
            {
                StatusText.Text = msg;
                FoundryLogBox.AppendText(msg + Environment.NewLine);
            });
            var summary = await VisionShardCaptioner.CaptionDirectoryAsync(rawDir, BuildCaptionOptions(), progress);
            FoundryLogBox.AppendText($"\nCaptioning Complete ({summary.ResolvedModel}): written={summary.Captioned:N0} skipped={summary.SkippedExisting:N0} refused={summary.SkippedRefusals:N0} failed={summary.Failed:N0}\n");
            StatusText.Text = $"Captioned {summary.Captioned:N0} images cleanly.";
        }
        catch (Exception ex)
        {
            FoundryLogBox.AppendText($"\nCaption error: {ex.Message}\n");
            StatusText.Text = $"Captioning failed: {ex.Message}";
        }
        finally
        {
            RunCaptionBtn.IsEnabled = true;
        }
    }

    // ==================== TAB 7: FROM-SCRATCH RECTIFIED FLOW DiT STUDIO ====================

    private ScratchDitProfile BuildScratchProfile()
    {
        DitPreset preset = ScratchPresetBox.SelectedIndex switch
        {
            0 => DitPreset.Tiny,
            1 => DitPreset.Small,
            3 => DitPreset.Large,
            4 => DitPreset.Xl,
            _ => DitPreset.Base
        };
        FoundryVaeKind vae = ScratchVaeBox.SelectedIndex switch
        {
            1 => FoundryVaeKind.Sdxl4Ch,
            2 => FoundryVaeKind.CleanRoomCustom,
            _ => FoundryVaeKind.Flux16Ch
        };
        FoundryTextEncoderKind te = ScratchTeBox.SelectedIndex switch
        {
            1 => FoundryTextEncoderKind.T5Large,
            2 => FoundryTextEncoderKind.T5Xxl,
            3 => FoundryTextEncoderKind.ClipL,
            _ => FoundryTextEncoderKind.T5Base
        };
        ComputeTarget backend = ScratchBackendBox.SelectedIndex == 1
            ? ComputeTarget.CudaDiffusers
            : ComputeTarget.CloudTpuXla;
        string name = string.IsNullOrWhiteSpace(ScratchNameBox.Text) ? "haven_dit_v1" : ScratchNameBox.Text.Trim();
        return DitBlueprint.CreatePreset(preset, backend, name, vae, te);
    }

    private void ScratchConfig_Changed(object sender, EventArgs e)
    {
        if (!_isLoaded) return;
        RefreshScratchBlueprint();
    }

    private void RefreshScratchBlueprint()
    {
        var profile = BuildScratchProfile();
        var est = DitBlueprint.Estimate(profile);

        ScratchKpiParams.Text = $"{est.TotalParameters / 1_000_000.0:0.0}M";
        ScratchKpiGflops.Text = $"{est.GflopsPerImageAt512:0.0} GFLOPs";
        ScratchKpiFootprint.Text = $"{CheckpointInspector.FormatBytes(est.TrainingStatesBytes)} / {CheckpointInspector.FormatBytes(est.InferenceBf16Bytes)} / {CheckpointInspector.FormatBytes(est.InferenceQ8Bytes)}";
        ScratchKpiStages.Text = $"{profile.Stages.Count} stages ({est.TotalCurriculumSteps:N0} steps)";

        int idx = ScratchFilePreviewBox.SelectedIndex;
        if (idx <= 0)
        {
            ScratchPreviewBox.Text = DitBlueprint.FormatReport(profile, est);
            return;
        }

        var bundle = ScratchDitEmitter.Emit(profile);
        string key = idx switch
        {
            1 => "model_dit.py",
            2 => "precache_latents.py",
            3 => "train_dit_scratch.py",
            _ => "dit_config.json"
        };
        ScratchPreviewBox.Text = bundle.Files.TryGetValue(key, out string? txt) ? txt : string.Empty;
    }

    private void EmitScratch_Click(object sender, RoutedEventArgs e)
    {
        var dlg = new OpenFolderDialog { Title = "Select Output Directory for From-Scratch DiT Foundry" };
        if (dlg.ShowDialog() == true)
        {
            var profile = BuildScratchProfile() with { OutputDir = dlg.FolderName };
            var bundle = ScratchDitEmitter.Emit(profile, dlg.FolderName);
            ScratchPreviewBox.Text = $"Emitted {bundle.Files.Count} From-Scratch DiT Foundry files to {bundle.OutputDirectory}:\n" +
                                     string.Join("\n", bundle.Files.Keys.Select(k => $"  - {k}")) +
                                     "\n\n" + DitBlueprint.FormatReport(bundle.Profile, bundle.Estimate);
            StatusText.Text = $"Emitted From-Scratch DiT Foundry ({bundle.Profile.Preset}) to {bundle.OutputDirectory}";
        }
    }
}
