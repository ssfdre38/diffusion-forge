using System.Globalization;
using System.Text.Json;

namespace DiffusionForge.Core;

/// <summary>Headless CLI entrypoint for inspecting, curating, captioning, designing, merging, baking LoRAs, exporting GGUF, and emitting training jobs.</summary>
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
                "inspect" => RunInspect(rest),
                "forge" => RunForge(rest),
                "merge" => RunMerge(rest),
                "bake-lora" => RunBakeLora(rest),
                "export-gguf" => RunExportGguf(rest),
                "emit" => RunEmit(rest),
                "curate" => RunCurateAsync(rest).GetAwaiter().GetResult(),
                "caption" => RunCaptionAsync(rest).GetAwaiter().GetResult(),
                "blueprint" => RunBlueprint(rest),
                "emit-scratch" => RunEmitScratch(rest),
                "haven-check" => RunHavenCheckAsync(rest).GetAwaiter().GetResult(),
                _ => UnknownCommand(cmd)
            };
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine($"Error: {ex.Message}");
            return 1;
        }
    }

    private static int RunInspect(string[] args)
    {
        if (args.Length < 1)
        {
            Console.Error.WriteLine("Usage: diffusion-forge inspect <checkpoint.safetensors|model.gguf> [--json]");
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
                rep.EmaBytes,
                rep.HasVae,
                rep.HasTextEncoder,
                rep.HasBackbone,
                rep.DtypeCounts,
                rep.ComponentBreakdown,
                rep.Warnings
            }, new JsonSerializerOptions { WriteIndented = true }));
            return 0;
        }

        Console.WriteLine($"Diffusion Forge Checkpoint Audit: {rep.FilePath}");
        Console.WriteLine($"  Format / Arch       : {rep.Format} (v{rep.FormatVersion}) | {rep.DetectedArchitecture} | Pred: {rep.DetectedPrediction}");
        Console.WriteLine($"  Tensors / Params    : {rep.TensorCount:N0} tensors | {rep.TotalParameters:N0} params ({CheckpointInspector.FormatBytes(rep.FileSizeBytes)})");
        Console.WriteLine($"  Embedded Components : Backbone={rep.HasBackbone} | VAE={rep.HasVae} | TextEncoder={rep.HasTextEncoder} | EMA Bloat={CheckpointInspector.FormatBytes(rep.EmaBytes)}");
        foreach (var comp in rep.ComponentBreakdown)
        {
            Console.WriteLine($"    - {comp.Component,-13} {comp.TensorCount,5:N0} tensors | {CheckpointInspector.FormatBytes(comp.TotalBytes),9} | primary {comp.PrimaryDtype}");
        }
        foreach (string w in rep.Warnings)
        {
            Console.WriteLine($"  [WARN] {w}");
        }
        return 0;
    }

    private static int RunForge(string[] args)
    {
        if (args.Length < 2)
        {
            Console.Error.WriteLine("Usage: diffusion-forge forge <in.safetensors> <out.safetensors> [--precision preserve|fp16|bf16|fp32] [--keep-ema] [--keep-vae-fp32] [--swap-vae vae.safetensors] [--name title]");
            return 2;
        }

        ScalarPrecision prec = ParsePrecision(GetStringArg(args, "--precision", "bf16"));
        var summary = CheckpointBuilder.Forge(new CheckpointForgeRecipe
        {
            PrimaryCheckpointPath = args[0],
            OutputPath = args[1],
            TargetPrecision = prec,
            PruneEmaWeights = !HasFlag(args, "--keep-ema"),
            KeepVaeFp32 = !HasFlag(args, "--no-vae-fp32"),
            KeepNormsFp32 = HasFlag(args, "--norms-fp32"),
            SwapVaePath = GetStringArgOrNull(args, "--swap-vae"),
            SwapClipLPath = GetStringArgOrNull(args, "--swap-clip"),
            CheckpointName = GetStringArgOrNull(args, "--name")
        });

        Console.WriteLine($"Forged SafeTensors Checkpoint ({summary.OutputArchitecture}): {summary.OutputPath}");
        Console.WriteLine($"  Written / Pruned    : {summary.WrittenTensors:N0} tensors ({CheckpointInspector.FormatBytes(summary.OutputFileBytes)}) | Pruned EMA: {summary.PrunedEmaTensors:N0} ({CheckpointInspector.FormatBytes(summary.PrunedEmaBytes)})");
        if (summary.SwappedVaeTensors > 0) Console.WriteLine($"  Swapped VAE Tensors : {summary.SwappedVaeTensors:N0}");
        return 0;
    }

    private static int RunMerge(string[] args)
    {
        if (args.Length < 3)
        {
            Console.Error.WriteLine("Usage: diffusion-forge merge <model_a.safetensors> <model_b.safetensors> <out.safetensors> [--alpha 0.5] [--in-alpha 0.5] [--mid-alpha 0.5] [--out-alpha 0.5] [--te-alpha 0.5] [--slerp] [--precision bf16|fp16|fp32|preserve]");
            return 2;
        }

        double baseAlpha = GetDoubleArg(args, "--alpha", 0.5);
        var profile = new BlockWeightProfile
        {
            BaseAlpha = baseAlpha,
            InputBlocksAlpha = GetDoubleArg(args, "--in-alpha", baseAlpha),
            MiddleBlockAlpha = GetDoubleArg(args, "--mid-alpha", baseAlpha),
            OutputBlocksAlpha = GetDoubleArg(args, "--out-alpha", baseAlpha),
            TextEncoderAlpha = GetDoubleArg(args, "--te-alpha", baseAlpha),
            VaeAlpha = GetDoubleArg(args, "--vae-alpha", 0.0),
            Method = HasFlag(args, "--slerp") ? MergeMethod.Slerp : MergeMethod.LinearWeightedSum
        };

        var summary = CheckpointBuilder.Forge(new CheckpointForgeRecipe
        {
            PrimaryCheckpointPath = args[0],
            SecondaryCheckpointPath = args[1],
            OutputPath = args[2],
            MergeWeights = profile,
            TargetPrecision = ParsePrecision(GetStringArg(args, "--precision", "bf16")),
            PruneEmaWeights = true
        });

        Console.WriteLine($"Merged Checkpoints ({profile.Method}): {summary.OutputPath} ({CheckpointInspector.FormatBytes(summary.OutputFileBytes)})");
        Console.WriteLine($"  Blended Tensors     : {summary.MergedTensors:N0} / {summary.WrittenTensors:N0}");
        return 0;
    }

    private static int RunBakeLora(string[] args)
    {
        if (args.Length < 3)
        {
            Console.Error.WriteLine("Usage: diffusion-forge bake-lora <base.safetensors> <lora.safetensors> <out.safetensors> [--strength 1.0] [--precision bf16|fp16|fp32|preserve]");
            return 2;
        }

        double strength = GetDoubleArg(args, "--strength", 1.0);
        var summary = CheckpointBuilder.Forge(new CheckpointForgeRecipe
        {
            PrimaryCheckpointPath = args[0],
            OutputPath = args[2],
            LorasToBake = [new LoraBakeSpec { LoraPath = args[1], Strength = strength }],
            TargetPrecision = ParsePrecision(GetStringArg(args, "--precision", "bf16")),
            PruneEmaWeights = true
        });

        Console.WriteLine($"Baked LoRA into Checkpoint: {summary.OutputPath} ({CheckpointInspector.FormatBytes(summary.OutputFileBytes)})");
        Console.WriteLine($"  Updated Weight Mats : {summary.BakedLoraTargets:N0} @ strength={strength:0.##}");
        return 0;
    }

    private static int RunExportGguf(string[] args)
    {
        if (args.Length < 2)
        {
            Console.Error.WriteLine("Usage: diffusion-forge export-gguf <in.safetensors> <out.gguf> [--quant q8_0|bf16|f16|f32] [--backbone-only] [--name title]");
            return 2;
        }

        GgufQuantType qt = GetStringArg(args, "--quant", "q8_0").ToLowerInvariant() switch
        {
            "f32" or "fp32" => GgufQuantType.F32,
            "f16" or "fp16" => GgufQuantType.F16,
            "bf16" => GgufQuantType.BF16,
            _ => GgufQuantType.Q8_0
        };

        var summary = GgufDiffusionExporter.Export(new GgufExportOptions
        {
            InputSafeTensorsPath = args[0],
            OutputGgufPath = args[1],
            QuantType = qt,
            BackboneOnly = HasFlag(args, "--backbone-only"),
            ModelName = GetStringArgOrNull(args, "--name")
        });

        Console.WriteLine($"Exported Native GGUF ({summary.ArchTag} / {summary.EffectiveQuant}): {summary.OutputPath}");
        Console.WriteLine($"  Tensors / Size      : {summary.ExportedTensors:N0} ({summary.QuantizedTensors:N0} Q8_0 blocks) | {CheckpointInspector.FormatBytes(summary.OutputFileBytes)}");
        return 0;
    }

    private static int RunEmit(string[] args)
    {
        if (args.Length < 1)
        {
            Console.Error.WriteLine("Usage: diffusion-forge emit <out_dir> [--arch sd15|sdxl|ponyxl|flux1] [--backend cuda|tpu] [--name custom_ckpt] [--tpu-type v6e-4]");
            return 2;
        }

        DiffusionArch arch = GetStringArg(args, "--arch", "sdxl").ToLowerInvariant() switch
        {
            "sd15" => DiffusionArch.Sd15,
            "ponyxl" => DiffusionArch.PonyXl,
            "flux1" or "flux" => DiffusionArch.Flux1,
            _ => DiffusionArch.Sdxl
        };

        ComputeTarget backend = GetStringArg(args, "--backend", "cuda").Equals("tpu", StringComparison.OrdinalIgnoreCase)
            ? ComputeTarget.CloudTpuXla
            : ComputeTarget.CudaDiffusers;

        var profile = TrainingPipelineEmitter.CreateDefaultProfile(arch, backend, GetStringArg(args, "--name", "custom_ckpt")) with
        {
            TpuAcceleratorType = GetStringArg(args, "--tpu-type", "v6e-4")
        };

        var bundle = TrainingPipelineEmitter.Emit(profile, args[0]);
        Console.WriteLine($"Emitted Full-Checkpoint Training Bundle ({bundle.Profile.Architecture} / {bundle.Profile.Backend}): {bundle.OutputDirectory}");
        foreach (string f in bundle.Files.Keys) Console.WriteLine($"  - {f}");
        return 0;
    }

    private static async Task<int> RunCurateAsync(string[] args)
    {
        if (args.Length < 2)
        {
            Console.Error.WriteLine("Usage: diffusion-forge curate <raw_dir> <shards_dir> [--res 512] [--min-side 256] [--max-aspect 2.5] [--shard-size 1000] [--require-caption] [--no-dedupe] [--json]");
            return 2;
        }

        var options = new DatasetFoundryOptions
        {
            InputDirectory = args[0],
            OutputShardsDirectory = args[1],
            TargetResolution = GetIntArg(args, "--res", 512),
            MinShortSide = GetIntArg(args, "--min-side", 256),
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
        Console.WriteLine($"  Rejected            : corrupt={summary.RejectedCorrupt} animated/unsupported={summary.RejectedAnimatedOrUnsupported} low-res={summary.RejectedLowRes} aspect={summary.RejectedExtremeAspect} dupes={summary.RejectedDuplicates} no-caption={summary.RejectedMissingCaption}");
        Console.WriteLine($"  Shards / Size       : {summary.Shards.Count:N0} POSIX .tar shards ({CheckpointInspector.FormatBytes(summary.TotalPackedBytes)}) | Manifest: {summary.ManifestPath}");
        foreach (var (bucket, count) in summary.BucketHistogram.OrderByDescending(kv => kv.Value).Take(8))
        {
            Console.WriteLine($"    - bucket {bucket,-10} : {count:N0} samples");
        }
        return 0;
    }

    private static async Task<int> RunCaptionAsync(string[] args)
    {
        string? testImage = GetStringArgOrNull(args, "--test-image");
        if (args.Length < 1 && testImage is null)
        {
            Console.Error.WriteLine("Usage: diffusion-forge caption <dir> [--endpoint http://127.0.0.1:11436] [--model auto] [--style dense|tags] [--concurrency 1] [--overwrite] [--test-image path]");
            return 2;
        }

        var options = new VisionCaptionOptions
        {
            EndpointUrl = GetStringArg(args, "--endpoint", "http://127.0.0.1:11436"),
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

        var progress = new Progress<string>(Console.WriteLine);
        var summary = await VisionShardCaptioner.CaptionDirectoryAsync(args[0], options, progress).ConfigureAwait(false);
        Console.WriteLine($"Vision Captioning Complete ({summary.ResolvedModel}): {summary.Directory}");
        Console.WriteLine($"  Total / Written     : {summary.TotalImages:N0} images | written={summary.Captioned:N0} skipped={summary.SkippedExisting:N0} refused={summary.SkippedRefusals:N0} failed={summary.Failed:N0}");
        return summary.Failed > 0 && summary.Captioned == 0 ? 1 : 0;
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

    private static int RunEmitScratch(string[] args)
    {
        if (args.Length < 1)
        {
            Console.Error.WriteLine("Usage: diffusion-forge emit-scratch <out_dir> [--preset tiny|s|b|l|xl] [--backend cuda|tpu] [--vae flux16|sdxl4|custom] [--te t5base|t5large|t5xxl|clipl] [--name haven_dit_v1] [--tpu-type v6e-4]");
            return 2;
        }

        var profile = ParseScratchProfile(args.Skip(1).ToArray()) with
        {
            OutputDir = args[0],
            TpuAcceleratorType = GetStringArg(args, "--tpu-type", "v6e-4")
        };

        var bundle = ScratchDitEmitter.Emit(profile, args[0]);
        Console.WriteLine($"Emitted From-Scratch Rectified Flow DiT Foundry ({bundle.Profile.Preset} / {bundle.Estimate.TotalParameters / 1_000_000.0:0.0}M params / {bundle.Profile.Backend}): {bundle.OutputDirectory}");
        foreach (string f in bundle.Files.Keys) Console.WriteLine($"  - {f}");
        return 0;
    }

    private static async Task<int> RunHavenCheckAsync(string[] args)
    {
        string url = GetStringArg(args, "--url", "http://127.0.0.1:1234");
        var t = await HavenDiffusionClient.ProbeAsync(url).ConfigureAwait(false);
        if (!t.IsReachable)
        {
            Console.Error.WriteLine($"Haven Diffusion unreachable at {t.ServerUrl}: {t.ErrorMessage}");
            return 1;
        }
        Console.WriteLine($"Haven Diffusion Online ({t.ServerUrl}) | Active: {t.ActiveModel ?? "N/A"}");
        foreach (string m in t.Models) Console.WriteLine($"  - {m}");
        return 0;
    }

    private static ScratchDitProfile ParseScratchProfile(string[] args)
    {
        DitPreset preset = GetStringArg(args, "--preset", "b").ToLowerInvariant() switch
        {
            "tiny" => DitPreset.Tiny,
            "s" or "small" => DitPreset.Small,
            "l" or "large" => DitPreset.Large,
            "xl" => DitPreset.Xl,
            _ => DitPreset.Base
        };
        ComputeTarget backend = GetStringArg(args, "--backend", "tpu").Equals("cuda", StringComparison.OrdinalIgnoreCase)
            ? ComputeTarget.CudaDiffusers
            : ComputeTarget.CloudTpuXla;
        FoundryVaeKind vae = GetStringArg(args, "--vae", "flux16").ToLowerInvariant() switch
        {
            "sdxl4" or "sdxl" => FoundryVaeKind.Sdxl4Ch,
            "custom" or "cleanroom" => FoundryVaeKind.CleanRoomCustom,
            _ => FoundryVaeKind.Flux16Ch
        };
        FoundryTextEncoderKind te = GetStringArg(args, "--te", "t5base").ToLowerInvariant() switch
        {
            "t5large" => FoundryTextEncoderKind.T5Large,
            "t5xxl" => FoundryTextEncoderKind.T5Xxl,
            "clipl" or "clip" => FoundryTextEncoderKind.ClipL,
            _ => FoundryTextEncoderKind.T5Base
        };
        string name = GetStringArg(args, "--name", "haven_dit_v1");
        return DitBlueprint.CreatePreset(preset, backend, name, vae, te);
    }

    private static ScalarPrecision ParsePrecision(string raw) => raw.ToLowerInvariant() switch
    {
        "preserve" or "keep" => ScalarPrecision.Preserve,
        "fp32" or "f32" => ScalarPrecision.Fp32,
        "fp16" or "f16" => ScalarPrecision.Fp16,
        _ => ScalarPrecision.Bf16
    };

    private static int UnknownCommand(string cmd)
    {
        Console.Error.WriteLine($"Unknown command '{cmd}'. Run --help for usage.");
        return 2;
    }

    private static void PrintUsage()
    {
        Console.WriteLine("""
            Diffusion Forge — From-Scratch Image Model Foundry & Streaming Checkpoint Workbench (.NET 10)
            Checkpoint Workbench Commands:
              inspect       <model.safetensors|model.gguf> [--json]
              forge         <in.safetensors> <out.safetensors> [--precision bf16|fp16|fp32|preserve] [--swap-vae vae.safetensors] [--keep-ema]
              merge         <a.safetensors> <b.safetensors> <out.safetensors> [--alpha 0.5] [--in-alpha ..] [--mid-alpha ..] [--out-alpha ..] [--slerp]
              bake-lora     <base.safetensors> <lora.safetensors> <out.safetensors> [--strength 1.0]
              export-gguf   <in.safetensors> <out.gguf> [--quant q8_0|bf16|f16|f32] [--backbone-only]
              emit          <out_dir> [--arch sd15|sdxl|ponyxl|flux1] [--backend cuda|tpu] [--name ckpt]
              haven-check   [--url http://127.0.0.1:1234]

            From-Scratch Foundry Commands:
              curate        <raw_dir> <shards_dir> [--res 512] [--min-side 256] [--shard-size 1000] [--require-caption] [--json]
              caption       <dir> [--endpoint http://127.0.0.1:11436] [--model auto] [--style dense|tags] [--test-image img.png]
              blueprint     [--preset tiny|s|b|l|xl] [--vae flux16|sdxl4|custom] [--te t5base|t5large|t5xxl|clipl] [--backend cuda|tpu] [--json]
              emit-scratch  <out_dir> [--preset tiny|s|b|l|xl] [--backend cuda|tpu] [--vae flux16|sdxl4|custom] [--te t5base|t5large|t5xxl|clipl] [--name haven_dit_v1]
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
