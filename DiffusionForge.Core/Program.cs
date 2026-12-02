using System.Globalization;
using System.Text.Json;

namespace DiffusionForge.Core;

/// <summary>Headless CLI entrypoint for inspecting, merging, baking LoRAs, exporting GGUF, and emitting training jobs.</summary>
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
            Diffusion Forge — Full Image Checkpoint Workbench, Block Merger, LoRA Baker & GGUF Builder (.NET 10)
            Commands:
              inspect      <model.safetensors|model.gguf> [--json]
              forge        <in.safetensors> <out.safetensors> [--precision bf16|fp16|fp32|preserve] [--swap-vae vae.safetensors] [--keep-ema]
              merge        <a.safetensors> <b.safetensors> <out.safetensors> [--alpha 0.5] [--in-alpha ..] [--mid-alpha ..] [--out-alpha ..] [--slerp]
              bake-lora    <base.safetensors> <lora.safetensors> <out.safetensors> [--strength 1.0]
              export-gguf  <in.safetensors> <out.gguf> [--quant q8_0|bf16|f16|f32] [--backbone-only]
              emit         <out_dir> [--arch sd15|sdxl|ponyxl|flux1] [--backend cuda|tpu] [--name ckpt]
              haven-check  [--url http://127.0.0.1:1234]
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

    private static double GetDoubleArg(string[] args, string key, double fallback) =>
        double.TryParse(GetStringArg(args, key, ""), CultureInfo.InvariantCulture, out double v) ? v : fallback;
}
