// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-DiffusionForge-Commercial

using System.Globalization;
using System.Text.Json;

namespace DiffusionForge.Core;

/// <summary>Headless CLI for creating, curating, training, sampling, inspecting, and packaging brand-new image models from scratch.</summary>
public static class Program
{
    public static int Main(string[] args)
    {
        if (args.Length == 0 || args[0] is "-h" or "--help" or "help")
        {
            PrintUsage();
            return 0;
        }

        string cmd = args[0].ToLowerInvariant();
        string[] rest = args.Skip(1).ToArray();

        try
        {
            return cmd switch
            {
                "init" => RunInit(rest),
                "blueprint" => RunBlueprint(rest),
                "doctor" => RunDoctorAsync(rest).GetAwaiter().GetResult(),
                "setup-venv" => RunSetupVenvAsync(rest).GetAwaiter().GetResult(),
                "curate" => RunCurateAsync(rest).GetAwaiter().GetResult(),
                "caption" => RunCaptionAsync(rest).GetAwaiter().GetResult(),
                "tokenize" => RunTokenize(rest),
                "train" => RunTrainAsync(rest).GetAwaiter().GetResult(),
                "generate" => RunGenerateAsync(rest).GetAwaiter().GetResult(),
                "serve" => RunServeAsync(rest).GetAwaiter().GetResult(),
                "package" => RunPackage(rest),
                "inspect" => RunInspect(rest),
                "export-gguf" => RunExportGguf(rest),
                _ => UnknownCommand(cmd)
            };
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine($"Error: {ex.Message}");
            return 1;
        }
    }

    private static int RunInit(string[] args)
    {
        if (args.Length < 1)
        {
            Console.Error.WriteLine("Usage: diffusion-forge init <project_dir> [--name my_model] [--mode clean-room|hybrid] [--preset micro|tiny|s|b|l|xl] [--backend local|tpu] [--images <raw_dir>] [--tpu-type v6e-4]");
            return 2;
        }

        string projectDir = FoundryPaths.ExpandPath(args[0]);
        var profile = ParseScratchProfile(args.Skip(1).ToArray()) with
        {
            ProjectDir = projectDir,
            RawImagesDir = GetStringArg(args, "--images", ""),
            TpuAcceleratorType = GetStringArg(args, "--tpu-type", "v6e-4")
        };

        var bundle = ScratchDitEmitter.Emit(profile, projectDir);
        Console.WriteLine($"Initialized From-Scratch Image Model Project ({bundle.Profile.ModelName} | {bundle.Profile.Mode} | {bundle.Profile.Preset}): {bundle.OutputDirectory}");
        Console.WriteLine($"  Owned Parameters    : {bundle.Estimate.TotalOwnedParameters:N0} ({bundle.Estimate.TotalOwnedParameters / 1_000_000.0:0.0}M) [DiT={bundle.Estimate.DitParameters / 1_000_000.0:0.0}M]");
        Console.WriteLine($"  Dataset Guidance    : {bundle.Estimate.RecommendedDatasetGuidance}");
        foreach (string f in bundle.Files.Keys) Console.WriteLine($"  - {f}");
        return 0;
    }

    private static int RunBlueprint(string[] args)
    {
        var profile = ParseScratchProfile(args);
        var est = DitBlueprint.Estimate(profile);
        if (HasFlag(args, "--json"))
        {
            Console.WriteLine(JsonSerializer.Serialize(new { profile, estimate = est }, new JsonSerializerOptions { WriteIndented = true }));
            return 0;
        }

        Console.WriteLine(DitBlueprint.FormatReport(profile, est));
        return 0;
    }

    private static async Task<int> RunDoctorAsync(string[] args)
    {
        string? projectDir = GetStringArgOrNull(args, "--project");
        string? pythonPath = GetStringArgOrNull(args, "--python");
        var rep = await FoundryRuntime.ProbeEnvironmentAsync(projectDir, pythonPath).ConfigureAwait(false);
        Console.WriteLine($"Diffusion Forge Environment Doctor:");
        Console.WriteLine($"  Native C# Compute   : {rep.NativeGpuInfo.DeviceName} [{rep.NativeGpuInfo.Kind}] ({rep.NativeGpuInfo.DriverDetail}) — Zero-Python Ready");
        Console.WriteLine($"  Python (Optional)   : {rep.ResolvedPython ?? "(not installed — optional)"} ({rep.PythonVersion})");
        Console.WriteLine($"  PyTorch / CUDA      : torch={rep.HasTorch} ({rep.TorchVersion}) | CUDA={rep.CudaAvailable} {(string.IsNullOrEmpty(rep.GpuName) ? "" : $"[{rep.GpuName}]")}");
        Console.WriteLine($"  PyTorch Packages    : torchvision={rep.HasTorchvision} | safetensors={rep.HasSafetensors} | pillow={rep.HasPillow}");
        Console.WriteLine($"  Hybrid Packages     : diffusers={rep.HasDiffusers} | transformers={rep.HasTransformers}");
        Console.WriteLine($"  Status              : {rep.Summary}");
        return rep.IsCleanRoomReady ? 0 : 1;
    }

    private static async Task<int> RunSetupVenvAsync(string[] args)
    {
        if (args.Length < 1)
        {
            Console.Error.WriteLine("Usage: diffusion-forge setup-venv <project_dir> [--python <path>]");
            return 2;
        }
        var log = new Progress<string>(Console.WriteLine);
        return await FoundryRuntime.BootstrapProjectVenvAsync(args[0], GetStringArgOrNull(args, "--python"), log).ConfigureAwait(false);
    }

    private static async Task<int> RunCurateAsync(string[] args)
    {
        if (args.Length < 2)
        {
            Console.Error.WriteLine("Usage: diffusion-forge curate <raw_dir> <shards_dir> [--res 256] [--min-side 128] [--max-aspect 2.5] [--shard-size 1000] [--require-caption] [--no-dedupe] [--json]");
            return 2;
        }

        var options = new DatasetFoundryOptions
        {
            InputDirectory = args[0],
            OutputShardsDirectory = args[1],
            TargetResolution = GetIntArg(args, "--res", 256),
            MinShortSide = GetIntArg(args, "--min-side", 128),
            MaxAspectRatio = GetDoubleArg(args, "--max-aspect", 2.5),
            SamplesPerShard = GetIntArg(args, "--shard-size", 1000),
            DeduplicateSha256 = !HasFlag(args, "--no-dedupe"),
            RequireCaption = HasFlag(args, "--require-caption")
        };

        var progress = HasFlag(args, "--json") ? null : new Progress<string>(Console.WriteLine);
        var summary = await DatasetFoundry.CurateAndShardAsync(options, progress).ConfigureAwait(false);

        if (HasFlag(args, "--json"))
        {
            Console.WriteLine(JsonSerializer.Serialize(summary, new JsonSerializerOptions { WriteIndented = true }));
            return 0;
        }

        Console.WriteLine($"Dataset Foundry Sharding Complete: {summary.OutputShardsDirectory}");
        Console.WriteLine($"  Scanned / Kept      : {summary.TotalFilesScanned:N0} scanned | {summary.KeptSamples:N0} kept ({summary.CaptionedSamples:N0} captioned)");
        Console.WriteLine($"  Rejected            : corrupt={summary.RejectedCorrupt} animated={summary.RejectedAnimatedOrUnsupported} low-res={summary.RejectedLowRes} aspect={summary.RejectedExtremeAspect} dupes={summary.RejectedDuplicates} no-caption={summary.RejectedMissingCaption}");
        Console.WriteLine($"  Shards / Size       : {summary.Shards.Count:N0} POSIX .tar shards ({CheckpointInspector.FormatBytes(summary.TotalPackedBytes)}) | Manifest: {summary.ManifestPath}");
        return 0;
    }

    private static async Task<int> RunCaptionAsync(string[] args)
    {
        string? testImage = GetStringArgOrNull(args, "--test-image");
        if (args.Length < 1 && testImage is null)
        {
            Console.Error.WriteLine("Usage: diffusion-forge caption <dir> [--backend wd14|vlm] [--fallback-from-filenames] [--endpoint http://127.0.0.1:11434] [--model swinv2|vit|convnext|eva02|auto] [--threshold 0.35] [--char-threshold 0.75] [--max-tags 45] [--include-rating] [--trigger \"...\"] [--exclude-tags \"...\"] [--max-images N] [--style dense|tags] [--concurrency 1] [--overwrite] [--test-image path]");
            return 2;
        }

        if (HasFlag(args, "--fallback-from-filenames"))
        {
            var (written, skipped) = await DatasetFoundry.GenerateFallbackCaptionsAsync(args[0], HasFlag(args, "--overwrite")).ConfigureAwait(false);
            Console.WriteLine($"Generated filename/folder fallback captions in {args[0]}: written={written:N0}, skipped={skipped:N0}");
            return 0;
        }

        string backend = GetStringArg(args, "--backend", HasFlag(args, "--wd14") ? "wd14" : "vlm");
        if (backend.Equals("wd14", StringComparison.OrdinalIgnoreCase) ||
            backend.Equals("onnx", StringComparison.OrdinalIgnoreCase))
        {
            var wdOpts = new Wd14TaggerOptions
            {
                ModelId = Wd14OnnxTagger.ResolveModelId(GetStringArg(args, "--model", "swinv2")),
                GeneralThreshold = GetDoubleArg(args, "--threshold", 0.35),
                CharacterThreshold = GetDoubleArg(args, "--char-threshold", 0.75),
                MaxTags = GetIntArg(args, "--max-tags", 45),
                IncludeRating = HasFlag(args, "--include-rating"),
                TriggerWord = GetStringArgOrNull(args, "--trigger"),
                ExcludeTags = GetStringArgOrNull(args, "--exclude-tags"),
                OverwriteExisting = HasFlag(args, "--overwrite"),
                MaxImages = GetIntArg(args, "--max-images", 0)
            };

            var progress = new Progress<string>(Console.WriteLine);
            if (!string.IsNullOrWhiteSpace(testImage))
            {
                var prev = await Wd14OnnxTagger.TestSingleImageAsync(testImage, wdOpts, progress).ConfigureAwait(false);
                Console.WriteLine($"WD14 ONNX Preview ({prev.ResolvedModel}, {prev.ElapsedMs} ms):");
                if (!string.IsNullOrWhiteSpace(prev.RawOutput)) Console.WriteLine(prev.RawOutput);
                Console.WriteLine($"\nCaption: {prev.CleanedCaption}");
                return 0;
            }

            var wdSummary = await Wd14OnnxTagger.TagDirectoryAsync(args[0], wdOpts, progress).ConfigureAwait(false);
            Console.WriteLine($"WD14 ONNX Tagging Complete ({wdSummary.ResolvedModel}): {wdSummary.Directory}");
            Console.WriteLine($"  Total / Written     : {wdSummary.TotalImages:N0} images | written={wdSummary.Captioned:N0} skipped={wdSummary.SkippedExisting:N0} failed={wdSummary.Failed:N0}");
            return wdSummary.Failed > 0 && wdSummary.Captioned == 0 ? 1 : 0;
        }

        var options = new VisionCaptionOptions
        {
            EndpointUrl = GetStringArg(args, "--endpoint", "http://127.0.0.1:11434"),
            ModelName = GetStringArg(args, "--model", "auto"),
            Style = GetStringArg(args, "--style", "dense").Equals("tags", StringComparison.OrdinalIgnoreCase)
                ? FoundryCaptionStyle.ShortTags
                : FoundryCaptionStyle.DenseProse,
            Concurrency = GetIntArg(args, "--concurrency", 1),
            OverwriteExisting = HasFlag(args, "--overwrite")
        };

        if (!string.IsNullOrWhiteSpace(testImage))
        {
            var prev = await VisionShardCaptioner.TestSingleImageAsync(testImage, options).ConfigureAwait(false);
            Console.WriteLine($"Vision Caption Preview ({prev.ResolvedModel}, {prev.ElapsedMs} ms, refusal={prev.WasRefusal}):");
            Console.WriteLine(prev.CleanedCaption);
            return prev.WasRefusal ? 1 : 0;
        }

        var vlmProgress = new Progress<string>(Console.WriteLine);
        var summary = await VisionShardCaptioner.CaptionDirectoryAsync(args[0], options, vlmProgress).ConfigureAwait(false);
        Console.WriteLine($"Vision Captioning Complete ({summary.ResolvedModel}): {summary.Directory}");
        Console.WriteLine($"  Total / Written     : {summary.TotalImages:N0} images | written={summary.Captioned:N0} skipped={summary.SkippedExisting:N0} refused={summary.SkippedRefusals:N0} failed={summary.Failed:N0}");
        return summary.Failed > 0 && summary.Captioned == 0 ? 1 : 0;
    }

    private static int RunTokenize(string[] args)
    {
        if (args.Length < 2)
        {
            Console.Error.WriteLine("Usage: diffusion-forge tokenize <shards_or_raw_dir> <out_tokenizer.json> [--vocab-size 4096] [--raw-dir <dir>]");
            return 2;
        }

        string sourceDir = FoundryPaths.ExpandPath(args[0]);
        string outPath = FoundryPaths.ExpandPath(args[1]);
        int vocabSize = GetIntArg(args, "--vocab-size", 4096);
        string? rawDir = GetStringArgOrNull(args, "--raw-dir");

        bool looksLikeShards = Directory.Exists(sourceDir) &&
                               Directory.EnumerateFiles(sourceDir, "*.tar", SearchOption.TopDirectoryOnly).Any();
        var tok = CleanRoomTokenizer.TrainFromDataset(
            looksLikeShards ? sourceDir : null,
            looksLikeShards ? rawDir : sourceDir,
            vocabSize);
        tok.Save(outPath);

        Console.WriteLine($"Trained Native C# Clean-Room Tokenizer (Zero Python): {outPath}");
        Console.WriteLine($"  Vocabulary Size     : {tok.Vocab.Count:N0} / {vocabSize:N0} tokens");
        return 0;
    }

    private static async Task<int> RunTrainAsync(string[] args)
    {
        if (args.Length < 1)
        {
            Console.Error.WriteLine("Usage: diffusion-forge train <project_dir> [--phase all|vae|precache|dit] [--stage 1|2|3] [--engine auto|native|pytorch] [--synthetic] [--max-steps N] [--res N] [--batch-size N] [--shards-dir <dir>] [--raw-dir <dir>] [--val-prompt \"...\"] [--no-calibration-priors] [--no-smart-augment] [--no-patch-gan] [--no-aspect-bucket] [--no-latent-cache] [--python <path>]");
            return 2;
        }

        TrainingEnginePreference engine = GetStringArg(args, "--engine", "auto").ToLowerInvariant() switch
        {
            "native" or "csharp" or "c#" or "simd" or "vulkan" => TrainingEnginePreference.NativeCSharp,
            "pytorch" or "python" or "torch" or "cuda" => TrainingEnginePreference.PyTorchKernel,
            _ => TrainingEnginePreference.Auto
        };

        var log = new Progress<string>(Console.WriteLine);
        return await FoundryRuntime.RunTrainingAsync(new TrainingRunOptions
        {
            ProjectDirectory = args[0],
            Phase = GetStringArg(args, "--phase", "all"),
            Stage = GetIntArg(args, "--stage", 1),
            Engine = engine,
            SyntheticSmokeTest = HasFlag(args, "--synthetic"),
            MaxStepsOverride = GetIntArg(args, "--max-steps", 0),
            ResolutionOverride = GetIntArg(args, "--res", 0),
            BatchSizeOverride = GetIntArg(args, "--batch-size", 0),
            ShardsDirOverride = GetStringArgOrNull(args, "--shards-dir"),
            RawImagesDirOverride = GetStringArgOrNull(args, "--raw-dir"),
            ValidationPrompt = GetStringArgOrNull(args, "--val-prompt"),
            PythonExecutable = GetStringArgOrNull(args, "--python"),
            InjectCalibrationPriorsOverride = HasFlag(args, "--no-calibration-priors") ? false : null,
            SmartAugmentationsOverride = HasFlag(args, "--no-smart-augment") ? false : null,
            EnableVaePatchGanOverride = HasFlag(args, "--no-patch-gan") ? false : null,
            EnableAspectBucketingOverride = HasFlag(args, "--no-aspect-bucket") ? false : null,
            UseLatentCacheOverride = HasFlag(args, "--no-latent-cache") ? false : null
        }, log).ConfigureAwait(false);
    }

    private static async Task<int> RunGenerateAsync(string[] args)
    {
        if (args.Length < 1)
        {
            Console.Error.WriteLine("Usage: diffusion-forge generate <project_dir> --prompt \"...\" [--negative \"...\"] [--out sample.png] [--steps 28] [--cfg 5.0] [--res 0] [--width 0] [--height 0] [--seed 42] [--dit <path>]");
            return 2;
        }
        string? prompt = GetStringArgOrNull(args, "--prompt");
        if (string.IsNullOrWhiteSpace(prompt))
        {
            Console.Error.WriteLine("Missing required --prompt argument.");
            return 2;
        }

        var log = new Progress<string>(Console.WriteLine);
        string outImg = await FoundryRuntime.RunGenerateAsync(new GenerateImageOptions
        {
            ProjectDirectory = args[0],
            Prompt = prompt,
            NegativePrompt = GetStringArg(args, "--negative", ""),
            OutputImagePath = GetStringArgOrNull(args, "--out"),
            DitCheckpointPath = GetStringArgOrNull(args, "--dit"),
            Steps = GetIntArg(args, "--steps", 28),
            CfgScale = GetDoubleArg(args, "--cfg", 5.0),
            Resolution = GetIntArg(args, "--res", 0),
            Width = GetIntArg(args, "--width", 0),
            Height = GetIntArg(args, "--height", 0),
            Seed = GetIntArg(args, "--seed", 42),
            PythonExecutable = GetStringArgOrNull(args, "--python")
        }, log).ConfigureAwait(false);

        Console.WriteLine($"Generated Image: {outImg}");
        return 0;
    }

    private static async Task<int> RunServeAsync(string[] args)
    {
        if (args.Length < 1)
        {
            Console.Error.WriteLine("Usage: diffusion-forge serve <project_dir|bundle.safetensors> [--host 127.0.0.1] [--port 18810] [--api-key <secret>] [--model <ckpt.safetensors>] [--inference-only] [--no-cors]");
            return 2;
        }

        string target = FoundryPaths.ExpandPath(args[0]);
        string host = GetStringArg(args, "--host", "127.0.0.1");
        int port = GetIntArg(args, "--port", 18810);
        string? apiKey = GetStringArgOrNull(args, "--api-key");
        string? modelPath = GetStringArgOrNull(args, "--model");
        bool inferenceOnly = HasFlag(args, "--inference-only");
        bool enableCors = !HasFlag(args, "--no-cors");

        var log = new Progress<string>(Console.WriteLine);
        await using var server = new DiffusionForgeApiServer(new DiffusionForgeApiOptions
        {
            TargetPath = target,
            Host = host,
            Port = port,
            ApiKey = apiKey,
            DefaultModelPath = modelPath,
            EnableForgeEndpoints = !inferenceOnly,
            EnableCors = enableCors
        }, log);

        server.Start();
        Console.WriteLine();
        Console.WriteLine($"  OpenAI Base URL : {server.BaseUrl}/v1");
        Console.WriteLine($"  Health Check    : {server.BaseUrl}/health");
        Console.WriteLine($"  Models List     : {server.BaseUrl}/v1/models");
        Console.WriteLine($"  Image Gen API   : POST {server.BaseUrl}/v1/images/generations");
        if (!inferenceOnly)
            Console.WriteLine($"  Forge Ops API   : {server.BaseUrl}/v1/forge/(blueprint|doctor|init|curate|tokenize|train|package|jobs)");
        Console.WriteLine("  Press Ctrl+C to stop server cleanly.");

        using var stopSignal = new CancellationTokenSource();
        ConsoleCancelEventHandler handler = (_, e) =>
        {
            e.Cancel = true;
            stopSignal.Cancel();
        };
        Console.CancelKeyPress += handler;
        try
        {
            await Task.Delay(Timeout.Infinite, stopSignal.Token).ConfigureAwait(false);
        }
        catch (OperationCanceledException) { }
        finally
        {
            Console.CancelKeyPress -= handler;
        }

        Console.WriteLine("[API] Shutting down Diffusion Forge API server...");
        return 0;
    }

    private static int RunPackage(string[] args)
    {
        if (args.Length < 2)
        {
            Console.Error.WriteLine("Usage: diffusion-forge package <project_dir> <out.safetensors> [--precision bf16|fp16|fp32|preserve] [--gguf out.gguf] [--quant q8_0|bf16|f16|f32]");
            return 2;
        }

        ScalarPrecision prec = GetStringArg(args, "--precision", "bf16").ToLowerInvariant() switch
        {
            "preserve" => ScalarPrecision.Preserve,
            "fp32" or "f32" => ScalarPrecision.Fp32,
            "fp16" or "f16" => ScalarPrecision.Fp16,
            _ => ScalarPrecision.Bf16
        };
        GgufQuantType qt = ParseQuant(GetStringArg(args, "--quant", "q8_0"));

        var summary = ModelPackager.PackageProject(new ModelPackageOptions
        {
            ProjectDirectory = args[0],
            OutputSafeTensorsPath = args[1],
            BackbonePrecision = prec,
            KeepVaeAndTextFp32 = !HasFlag(args, "--no-fp32-vae"),
            OutputGgufPath = GetStringArgOrNull(args, "--gguf"),
            GgufQuant = qt
        }, new Progress<string>(Console.WriteLine));

        Console.WriteLine($"Packaged Brand-New Image Model: {summary.SafeTensorsPath} ({CheckpointInspector.FormatBytes(summary.SafeTensorsBytes)})");
        Console.WriteLine($"  Components          : DiT={summary.IncludedDit} | VAE={summary.IncludedVae} | TextEncoder={summary.IncludedTextEncoder} | Tokenizer={summary.EmbeddedTokenizer} ({summary.WrittenTensors:N0} tensors)");
        if (summary.GgufExport is not null)
        {
            Console.WriteLine($"  Exported GGUF       : {summary.GgufExport.OutputPath} ({summary.GgufExport.ArchTag} / {summary.GgufExport.EffectiveQuant}, {CheckpointInspector.FormatBytes(summary.GgufExport.OutputFileBytes)})");
        }
        return 0;
    }

    private static int RunInspect(string[] args)
    {
        if (args.Length < 1)
        {
            Console.Error.WriteLine("Usage: diffusion-forge inspect <model.safetensors|model.gguf> [--json]");
            return 2;
        }

        var rep = CheckpointInspector.Inspect(args[0]);
        if (HasFlag(args, "--json"))
        {
            Console.WriteLine(JsonSerializer.Serialize(new
            {
                rep.FilePath,
                rep.Format,
                rep.DetectedArchitecture,
                rep.DetectedPrediction,
                rep.TensorCount,
                rep.TotalParameters,
                rep.TotalTensorBytes,
                rep.HasBackbone,
                rep.HasVae,
                rep.HasTextEncoder,
                rep.DtypeCounts,
                rep.ComponentBreakdown,
                rep.Warnings
            }, new JsonSerializerOptions { WriteIndented = true }));
            return 0;
        }

        Console.WriteLine($"Diffusion Forge Model Audit: {rep.FilePath}");
        Console.WriteLine($"  Format / Arch       : {rep.Format} (v{rep.FormatVersion}) | {rep.DetectedArchitecture} | Pred: {rep.DetectedPrediction}");
        Console.WriteLine($"  Tensors / Params    : {rep.TensorCount:N0} tensors | {rep.TotalParameters:N0} params ({CheckpointInspector.FormatBytes(rep.FileSizeBytes)})");
        Console.WriteLine($"  Components          : Backbone={rep.HasBackbone} | VAE={rep.HasVae} | TextEncoder={rep.HasTextEncoder}");
        foreach (var comp in rep.ComponentBreakdown)
        {
            Console.WriteLine($"    - {comp.Component,-13} {comp.TensorCount,5:N0} tensors | {CheckpointInspector.FormatBytes(comp.TotalBytes),9} | primary {comp.PrimaryDtype}");
        }
        foreach (string w in rep.Warnings) Console.WriteLine($"  [WARN] {w}");
        return 0;
    }

    private static int RunExportGguf(string[] args)
    {
        if (args.Length < 2)
        {
            Console.Error.WriteLine("Usage: diffusion-forge export-gguf <in.safetensors> <out.gguf> [--quant q8_0|bf16|f16|f32] [--backbone-only] [--name title]");
            return 2;
        }

        var summary = GgufDiffusionExporter.Export(new GgufExportOptions
        {
            InputSafeTensorsPath = args[0],
            OutputGgufPath = args[1],
            QuantType = ParseQuant(GetStringArg(args, "--quant", "q8_0")),
            BackboneOnly = HasFlag(args, "--backbone-only"),
            ModelName = GetStringArgOrNull(args, "--name")
        });

        Console.WriteLine($"Exported Native GGUF ({summary.ArchTag} / {summary.EffectiveQuant}): {summary.OutputPath}");
        Console.WriteLine($"  Tensors / Size      : {summary.ExportedTensors:N0} ({summary.QuantizedTensors:N0} Q8_0 blocks) | {CheckpointInspector.FormatBytes(summary.OutputFileBytes)}");
        return 0;
    }

    private static ScratchDitProfile ParseScratchProfile(string[] args)
    {
        FoundryMode mode = GetStringArg(args, "--mode", "clean-room").ToLowerInvariant() switch
        {
            "hybrid" or "open-latent" => FoundryMode.HybridOpenLatent,
            _ => FoundryMode.CleanRoomScratch
        };
        DitPreset preset = GetStringArg(args, "--preset", "micro").ToLowerInvariant() switch
        {
            "tiny" => DitPreset.Tiny,
            "s" or "small" => DitPreset.Small,
            "b" or "base" => DitPreset.Base,
            "l" or "large" => DitPreset.Large,
            "xl" => DitPreset.Xl,
            _ => DitPreset.Micro
        };
        ComputeTarget backend = GetStringArg(args, "--backend", "local").Equals("tpu", StringComparison.OrdinalIgnoreCase)
            ? ComputeTarget.CloudTpuXla
            : ComputeTarget.LocalGpuOrCpu;

        string? vaeArg = GetStringArgOrNull(args, "--vae");
        FoundryVaeKind? vae = vaeArg?.ToLowerInvariant() switch
        {
            "cleanroom" or "cleanroom4" or "cleanroom16" or "custom" => FoundryVaeKind.CleanRoomCustom,
            "sdxl4" or "sdxl" => FoundryVaeKind.Sdxl4Ch,
            "flux16" or "flux" => FoundryVaeKind.Flux16Ch,
            _ => null
        };
        int? vaeChannels = GetIntArg(args, "--vae-channels", 0) switch
        {
            16 => 16,
            4 => 4,
            _ => vaeArg?.Equals("cleanroom16", StringComparison.OrdinalIgnoreCase) == true ? 16 : null
        };

        string? teArg = GetStringArgOrNull(args, "--te");
        FoundryTextEncoderKind? te = teArg?.ToLowerInvariant() switch
        {
            "cleanroom" => FoundryTextEncoderKind.CleanRoomTransformer,
            "t5base" => FoundryTextEncoderKind.T5Base,
            "t5large" => FoundryTextEncoderKind.T5Large,
            "t5xxl" => FoundryTextEncoderKind.T5Xxl,
            "clipl" or "clip" => FoundryTextEncoderKind.ClipL,
            _ => null
        };

        string name = GetStringArg(args, "--name", "my_image_model");
        return DitBlueprint.CreatePreset(preset, mode, backend, name, vae, te, vaeChannels);
    }

    private static GgufQuantType ParseQuant(string raw) => raw.ToLowerInvariant() switch
    {
        "f32" or "fp32" => GgufQuantType.F32,
        "f16" or "fp16" => GgufQuantType.F16,
        "bf16" => GgufQuantType.BF16,
        _ => GgufQuantType.Q8_0
    };

    private static int UnknownCommand(string cmd)
    {
        Console.Error.WriteLine($"Unknown command '{cmd}'. Run --help for usage.");
        return 2;
    }

    private static void PrintUsage()
    {
        Console.WriteLine("""
            Diffusion Forge — 100% Native .NET 10 From-Scratch Image Model Studio (Zero-Python Ready)
            Native C# CUDA/cuBLAS + Vulkan SPIR-V GPU + AVX2/FMA SIMD engine; optional PyTorch kernel for Cloud TPU / Hybrid.
            Commands:
              init         <project_dir> [--name my_model] [--mode clean-room|hybrid] [--preset micro|tiny|s|b|l|xl] [--vae-channels 4|16] [--backend local|tpu] [--images <raw_dir>]
              blueprint    [--mode clean-room|hybrid] [--preset micro|tiny|s|b|l|xl] [--vae-channels 4|16] [--backend local|tpu] [--json]
              doctor       [--project <dir>] [--python <path>]
              setup-venv   <project_dir> [--python <path>]
              caption      <raw_dir> [--backend wd14|vlm] [--model swinv2|vit|convnext|eva02|auto] [--threshold 0.35] [--endpoint http://127.0.0.1:11434] [--fallback-from-filenames] [--test-image img.png]
              curate       <raw_dir> <shards_dir> [--res 256] [--min-side 128] [--shard-size 1000] [--require-caption] [--json]
              tokenize     <shards_or_raw_dir> <out_tokenizer.json> [--vocab-size 4096]
              train        <project_dir> [--phase all|vae|precache|dit] [--stage 1|2|3] [--engine auto|native|pytorch] [--synthetic] [--max-steps N] [--no-patch-gan] [--no-aspect-bucket] [--no-latent-cache]
              generate     <project_dir|bundle.safetensors> --prompt "..." [--negative "..."] [--out sample.png] [--steps 28] [--cfg 5.0] [--res 0] [--width 0] [--height 0] [--seed 42]
              serve        <project_dir|bundle.safetensors> [--host 127.0.0.1] [--port 18810] [--api-key <secret>] [--inference-only]
              package      <project_dir> <out.safetensors> [--precision bf16|fp16|fp32] [--gguf out.gguf] [--quant q8_0|bf16|f16|f32]
              inspect      <model.safetensors|model.gguf> [--json]
              export-gguf  <in.safetensors> <out.gguf> [--quant q8_0|bf16|f16|f32] [--backbone-only]
            """);
    }

    private static bool HasFlag(string[] args, string flag) =>
        args.Any(a => a.Equals(flag, StringComparison.OrdinalIgnoreCase));

    private static string GetStringArg(string[] args, string key, string fallback) =>
        GetStringArgOrNull(args, key) ?? fallback;

    private static string? GetStringArgOrNull(string[] args, string key)
    {
        for (int i = 0; i < args.Length - 1; i++)
        {
            if (args[i].Equals(key, StringComparison.OrdinalIgnoreCase)) return args[i + 1];
        }
        return null;
    }

    private static int GetIntArg(string[] args, string key, int fallback) =>
        int.TryParse(GetStringArg(args, key, ""), CultureInfo.InvariantCulture, out int v) ? v : fallback;

    private static double GetDoubleArg(string[] args, string key, double fallback) =>
        double.TryParse(GetStringArg(args, key, ""), CultureInfo.InvariantCulture, out double v) ? v : fallback;
}
