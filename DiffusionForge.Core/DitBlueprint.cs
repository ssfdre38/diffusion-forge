// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-DiffusionForge-Commercial

using System.Text.Json;

namespace DiffusionForge.Core;

/// <summary>From-scratch Rectified Flow Latent DiT model size presets.</summary>
public enum DitPreset
{
    Micro,  // ~27M  (fast single-GPU starter at 128px -> 256px for small focused image sets)
    Tiny,   // ~50M  (single-GPU proof-of-concept / domain model at 256px)
    Small,  // ~140M (dedicated custom domain image model at 256px -> 512px)
    Base,   // ~400M (sweet spot for Cloud TPU v6e-4 from-scratch training)
    Large,  // ~860M (high-fidelity foundation backbone)
    Xl      // ~1.6B (flagship photorealistic Rectified Flow DiT)
}

/// <summary>Latent space VAE used to encode training images and decode generated samples.</summary>
public enum FoundryVaeKind
{
    CleanRoomCustom, // 100% clean-room KL-VAE trained from scratch on your own training images
    Flux16Ch,        // Open 16-channel 8x spatial compression VAE (Hybrid mode)
    Sdxl4Ch          // Open 4-channel 8x spatial compression VAE (Hybrid mode)
}

/// <summary>Text conditioning encoder paired with the brand-new DiT generator.</summary>
public enum FoundryTextEncoderKind
{
    CleanRoomTransformer, // 100% clean-room tokenizer + Transformer trained jointly from scratch on your captions
    T5Base,               // google/flan-t5-base (768-dim, Hybrid mode)
    T5Large,              // google/flan-t5-large (1024-dim, Hybrid mode)
    T5Xxl,                // google/t5-v1_1-xxl (4096-dim, Hybrid mode)
    ClipL                 // openai/clip-vit-large-patch14 (768-dim, Hybrid mode)
}

/// <summary>Single stage in a progressive resolution training curriculum (e.g., 128 -> 256 or 256 -> 512 -> 1024).</summary>
public sealed record ProgressiveStageSpec
{
    public required string Name { get; init; }
    public int Resolution { get; init; }
    public int Steps { get; init; }
    public int MicroBatchSize { get; init; }
    public int GradAccum { get; init; }
    public double LearningRate { get; init; }

    public int LatentGridSide(int vaeDownsampleFactor) => Math.Max(1, Resolution / Math.Max(1, vaeDownsampleFactor));
    public int SequenceTokens(int patchSize, int vaeDownsampleFactor = 8)
    {
        int side = LatentGridSide(vaeDownsampleFactor);
        int g = Math.Max(1, side / Math.Max(1, patchSize));
        return g * g;
    }
}

/// <summary>Complete project blueprint for training a brand-new image model from scratch with your training images.</summary>
public sealed record ScratchDitProfile
{
    public required string ModelName { get; init; }
    public FoundryMode Mode { get; init; } = FoundryMode.CleanRoomScratch;
    public DitPreset Preset { get; init; } = DitPreset.Micro;
    public ComputeTarget Backend { get; init; } = ComputeTarget.LocalGpuOrCpu;
    public FoundryVaeKind VaeKind { get; init; } = FoundryVaeKind.CleanRoomCustom;
    public FoundryTextEncoderKind TextEncoderKind { get; init; } = FoundryTextEncoderKind.CleanRoomTransformer;

    // Clean-Room VAE settings (used when Mode == CleanRoomScratch or VaeKind == CleanRoomCustom)
    public int VaeDownsampleFactor { get; init; } = 4; // 4x for Micro (128/256px), 8x for Tiny+ (256/512/1024px)
    public int VaeBaseChannels { get; init; } = 64;
    public int VaeLatentChannels { get; init; } = 4;
    public int VaeTrainSteps { get; init; } = 4000;
    public double VaeLearningRate { get; init; } = 2e-4;
    public double VaeKlWeight { get; init; } = 1e-4;

    // Clean-Room Text Encoder settings (used when TextEncoderKind == CleanRoomTransformer)
    public int CleanRoomVocabSize { get; init; } = 4096;
    public int CleanRoomTextDim { get; init; } = 384;
    public int CleanRoomTextDepth { get; init; } = 4;
    public int CleanRoomTextHeads { get; init; } = 6;

    // Backbone DiT geometry (2D Axial RoPE + QK-RMSNorm + SwiGLU + Cross-Attention + adaLN-Zero)
    public int HiddenDim { get; init; } = 384;
    public int Depth { get; init; } = 8;
    public int NumHeads { get; init; } = 6;
    public int PatchSize { get; init; } = 2;
    public double MlpRatio { get; init; } = 2.6667;
    public int MaxTextTokens { get; init; } = 64;

    // Rectified Flow & Regularization
    public double CfgDropoutProb { get; init; } = 0.10;
    public double EmaDecay { get; init; } = 0.999;
    public double WeightDecay { get; init; } = 0.01;
    public double GradClipNorm { get; init; } = 1.0;
    public double LogitNormalMean { get; init; } = 0.0;
    public double LogitNormalStd { get; init; } = 1.0;
    public int ValidationEverySteps { get; init; } = 250;
    public int CheckpointEverySteps { get; init; } = 1000;
    public bool GradientCheckpointing { get; init; } = false;
    public bool InjectCalibrationPriors { get; init; } = true;
    public bool SmartAugmentations { get; init; } = true;
    public bool EnableVaePatchGan { get; init; } = true;
    public bool EnableAspectBucketing { get; init; } = true;

    // Progressive Resolution Curriculum
    public IReadOnlyList<ProgressiveStageSpec> Stages { get; init; } = Array.Empty<ProgressiveStageSpec>();

    // Workspace & Training Data paths
    public string ProjectDir { get; init; } = "./my_image_model";
    public string RawImagesDir { get; init; } = "";
    public string ShardsDir { get; init; } = "./shards";
    public string OutputDir { get; init; } = "./out";
    public string ValidationPrompt { get; init; } = "";

    // Optional Cloud TPU v5e/v6e settings
    public string GcpProjectId { get; init; } = "";
    public string GcpZone { get; init; } = "us-east5-b";
    public string TpuAcceleratorType { get; init; } = "v6e-4";
    public string GcsBucketUri { get; init; } = "";
    public bool UseSpotTpu { get; init; } = true;

    public int LatentChannels => VaeKind switch
    {
        FoundryVaeKind.Flux16Ch => 16,
        FoundryVaeKind.Sdxl4Ch => 4,
        _ => Math.Max(4, VaeLatentChannels)
    };

    public int EffectiveVaeDownsample => VaeKind == FoundryVaeKind.CleanRoomCustom
        ? (VaeDownsampleFactor == 4 ? 4 : 8)
        : 8;

    public int HeadDim => HiddenDim / Math.Max(1, NumHeads);
    public int SwiGluHiddenDim => Math.Max(64, ((int)Math.Round(HiddenDim * MlpRatio / 64.0)) * 64);

    public int TextConditionDim => TextEncoderKind switch
    {
        FoundryTextEncoderKind.CleanRoomTransformer => CleanRoomTextDim,
        FoundryTextEncoderKind.T5Xxl => 4096,
        FoundryTextEncoderKind.T5Large => 1024,
        _ => 768
    };

    public string DefaultVaeRepoId => VaeKind switch
    {
        FoundryVaeKind.Sdxl4Ch => "madebyollin/sdxl-vae-fp16-fix",
        FoundryVaeKind.Flux16Ch => "black-forest-labs/FLUX.1-schnell",
        _ => $"./out/{ModelName}_vae.safetensors"
    };

    public string DefaultTextEncoderRepoId => TextEncoderKind switch
    {
        FoundryTextEncoderKind.CleanRoomTransformer => $"./out/{ModelName}_text_ema.safetensors",
        FoundryTextEncoderKind.T5Xxl => "google/t5-v1_1-xxl",
        FoundryTextEncoderKind.T5Large => "google/flan-t5-large",
        FoundryTextEncoderKind.ClipL => "openai/clip-vit-large-patch14",
        _ => "google/flan-t5-base"
    };

    public int TpuChipCount =>
        TpuAcceleratorType.Trim().Split('-').LastOrDefault() is string s && int.TryParse(s, out int chips) && chips > 0
            ? chips
            : 4;
}

/// <summary>Analytical parameter, FLOP, memory, and dataset-scale budget report for a from-scratch model.</summary>
public sealed record DitArchitectureEstimate
{
    public long DitParameters { get; init; }
    public long CleanRoomVaeParameters { get; init; }
    public long CleanRoomTextParameters { get; init; }
    public long TotalOwnedParameters => DitParameters + CleanRoomVaeParameters + CleanRoomTextParameters;
    public long EmbedderParameters { get; init; }
    public long TransformerBlockParameters { get; init; }
    public long OutputHeadParameters { get; init; }
    public double GflopsPerImageAtMinStage { get; init; }
    public double GflopsPerImageAt256 { get; init; }
    public double GflopsPerImageAt512 { get; init; }
    public double GflopsPerImageAt1024 { get; init; }
    public long InferenceBf16Bytes { get; init; }
    public long InferenceQ8Bytes { get; init; }
    public long TrainingStatesBytes { get; init; }
    public int TotalCurriculumSteps { get; init; }
    public string RecommendedDatasetGuidance { get; init; } = "";
}

/// <summary>Creates validated from-scratch image model blueprints and computes exact parameter/FLOP/memory budgets.</summary>
public static class DitBlueprint
{
    private static readonly JsonSerializerOptions JsonOpts = new() { WriteIndented = true, PropertyNameCaseInsensitive = true };

    /// <summary>Creates a ready-to-train from-scratch image model project blueprint (Clean-Room or Hybrid).</summary>
    public static ScratchDitProfile CreatePreset(
        DitPreset preset,
        FoundryMode mode = FoundryMode.CleanRoomScratch,
        ComputeTarget backend = ComputeTarget.LocalGpuOrCpu,
        string modelName = "my_image_model",
        FoundryVaeKind? vaeOverride = null,
        FoundryTextEncoderKind? textEncoderOverride = null,
        int? cleanRoomVaeChannels = null)
    {
        FoundryVaeKind vae = vaeOverride ?? (mode == FoundryMode.CleanRoomScratch
            ? FoundryVaeKind.CleanRoomCustom
            : FoundryVaeKind.Flux16Ch);

        FoundryTextEncoderKind te = textEncoderOverride ?? (mode == FoundryMode.CleanRoomScratch
            ? FoundryTextEncoderKind.CleanRoomTransformer
            : FoundryTextEncoderKind.T5Base);

        (int dim, int depth, int heads, double baseLr, int vaeDown, int vaeBaseCh, int vaeSteps, int textDim, int textDepth, int textHeads, int maxToks) = preset switch
        {
            DitPreset.Micro => (384,  8,  6,  4e-4, 4, 64,  3_000, 384, 4, 6,  64),
            DitPreset.Tiny  => (512,  10, 8,  3e-4, 8, 64,  6_000, 512, 4, 8,  64),
            DitPreset.Small => (768,  12, 12, 2e-4, 8, 96,  12_000, 512, 6, 8, 96),
            DitPreset.Base  => (1024, 18, 16, 1.5e-4, 8, 96, 20_000, 768, 6, 12, 128),
            DitPreset.Large => (1280, 24, 20, 1e-4, 8, 128, 30_000, 768, 8, 12, 128),
            DitPreset.Xl    => (1536, 28, 24, 8e-5, 8, 128, 40_000, 1024, 8, 16, 128),
            _               => (384,  8,  6,  4e-4, 4, 64,  3_000, 384, 4, 6,  64)
        };

        bool isTpu = backend == ComputeTarget.CloudTpuXla;
        List<ProgressiveStageSpec> stages = preset == DitPreset.Micro
            ?
            [
                new()
                {
                    Name = "stage1_128_foundation",
                    Resolution = 128,
                    Steps = 5_000,
                    MicroBatchSize = isTpu ? 32 : 16,
                    GradAccum = isTpu ? 1 : 2,
                    LearningRate = baseLr
                },
                new()
                {
                    Name = "stage2_256_detail",
                    Resolution = 256,
                    Steps = 5_000,
                    MicroBatchSize = isTpu ? 16 : 8,
                    GradAccum = isTpu ? 2 : 2,
                    LearningRate = baseLr * 0.5
                }
            ]
            :
            [
                new()
                {
                    Name = "stage1_256_structure",
                    Resolution = 256,
                    Steps = preset == DitPreset.Tiny ? 10_000 : 80_000,
                    MicroBatchSize = isTpu ? 16 : 8,
                    GradAccum = isTpu ? 2 : 4,
                    LearningRate = baseLr
                },
                new()
                {
                    Name = "stage2_512_detail",
                    Resolution = 512,
                    Steps = preset == DitPreset.Tiny ? 6_000 : 50_000,
                    MicroBatchSize = isTpu ? 8 : 4,
                    GradAccum = isTpu ? 2 : 4,
                    LearningRate = baseLr * 0.65
                },
                new()
                {
                    Name = "stage3_1024_hi_res",
                    Resolution = 1024,
                    Steps = preset == DitPreset.Tiny ? 2_000 : 25_000,
                    MicroBatchSize = isTpu ? 2 : 1,
                    GradAccum = isTpu ? 4 : 8,
                    LearningRate = baseLr * 0.35
                }
            ];

        string safeName = string.IsNullOrWhiteSpace(modelName) ? "my_image_model" : modelName.Trim();
        return new ScratchDitProfile
        {
            ModelName = safeName,
            Mode = mode,
            Preset = preset,
            Backend = backend,
            VaeKind = vae,
            TextEncoderKind = te,
            VaeDownsampleFactor = vae == FoundryVaeKind.CleanRoomCustom ? vaeDown : 8,
            VaeBaseChannels = vaeBaseCh,
            VaeLatentChannels = vae == FoundryVaeKind.Flux16Ch ? 16 : (vae == FoundryVaeKind.CleanRoomCustom && cleanRoomVaeChannels is 16 ? 16 : 4),
            VaeTrainSteps = vaeSteps,
            CleanRoomTextDim = textDim,
            CleanRoomTextDepth = textDepth,
            CleanRoomTextHeads = textHeads,
            HiddenDim = dim,
            Depth = depth,
            NumHeads = heads,
            PatchSize = 2,
            MaxTextTokens = maxToks,
            GradientCheckpointing = preset >= DitPreset.Base,
            ValidationEverySteps = preset <= DitPreset.Tiny ? 250 : 1000,
            CheckpointEverySteps = preset <= DitPreset.Tiny ? 1000 : 2000,
            EmaDecay = preset <= DitPreset.Tiny ? 0.999 : 0.9999,
            Stages = stages
        };
    }

    /// <summary>Computes exact parameter counts (DiT + Clean-Room VAE + Clean-Room Text Encoder), GFLOPs, and memory budgets.</summary>
    public static DitArchitectureEstimate Estimate(ScratchDitProfile p)
    {
        ArgumentNullException.ThrowIfNull(p);
        long D = p.HiddenDim;
        long F = p.SwiGluHiddenDim;
        long L = p.Depth;
        long C = p.LatentChannels;
        long P = p.PatchSize;
        long Dtxt = p.TextConditionDim;
        long HD = p.HeadDim;
        int downFactor = p.EffectiveVaeDownsample;

        // 1. HavenDiT exact parameter math (1:1 parity with model_dit.py)
        long patchEmb = (C * P * P) * D + D;
        long timeEmb = 256 * D + D + D * D + D;
        long textProj = Dtxt * D + D;
        long embedParams = patchEmb + timeEmb + textProj;

        long perBlock = (4 * D * D + 2 * HD)
                      + (4 * D * D + 2 * HD)
                      + (3 * D * F)
                      + (6 * D * D + 6 * D);
        long blocksParams = L * perBlock;

        long outHead = (D * 2 * D + 2 * D) + (D * (C * P * P) + (C * P * P));
        long ditTotal = embedParams + blocksParams + outHead;

        // 2. Clean-Room VAE estimated parameters (if CleanRoomCustom)
        long vaeParams = 0;
        if (p.VaeKind == FoundryVaeKind.CleanRoomCustom)
        {
            long bc = p.VaeBaseChannels;
            long[] mults = downFactor == 4 ? [1, 2, 4] : [1, 2, 4, 4];
            long encDec = 0;
            long prev = bc;
            foreach (long m in mults)
            {
                long cur = bc * m;
                // 2 ResBlocks per stage (each: 2x 3x3 conv + optional 1x1 skip)
                encDec += 2 * (prev * cur * 9 + cur * cur * 9 + (prev != cur ? prev * cur : 0));
                prev = cur;
            }
            // Symmetric encoder + decoder + mid blocks + quant/post_quant convs
            vaeParams = encDec * 2 + 4 * (prev * prev * 9) + 2 * (prev * 2 * C);
        }

        // 3. Clean-Room Text Transformer estimated parameters (if CleanRoomTransformer)
        long textParams = 0;
        if (p.TextEncoderKind == FoundryTextEncoderKind.CleanRoomTransformer)
        {
            long td = p.CleanRoomTextDim;
            long tf = td * 4;
            long emb = (long)p.CleanRoomVocabSize * td + (long)p.MaxTextTokens * td;
            long layer = 4 * td * td + 2 * td * tf + 4 * td;
            textParams = emb + p.CleanRoomTextDepth * layer + td;
        }

        double GflopsAt(int res)
        {
            long latSide = Math.Max(P, res / downFactor);
            long nTok = (latSide / P) * (latSide / P);
            long nTxt = Math.Max(1, p.MaxTextTokens);

            double blockLinear = 2.0 * nTok * (4.0 * D * D + 2.0 * D * D + 3.0 * D * F)
                               + 2.0 * nTxt * (2.0 * D * D)
                               + 2.0 * (6.0 * D * D);
            double selfAttn = 4.0 * nTok * nTok * D;
            double crossAttn = 4.0 * nTok * nTxt * D;
            double totalFlops = L * (blockLinear + selfAttn + crossAttn) + 2.0 * nTok * D * (C * P * P) * 2.0;
            return totalFlops / 1e9;
        }

        long ownedTotal = ditTotal + vaeParams + textParams;
        long trainBytes = (ditTotal + textParams) * 20L;
        long bf16Bytes = ownedTotal * 2L;
        long q8Bytes = (ownedTotal * 34L) / 32L;
        int minRes = p.Stages.Count > 0 ? p.Stages[0].Resolution : 128;

        string guidance = p.Preset switch
        {
            DitPreset.Micro => "500 – 10K focused images (single 8–16 GB GPU, fast domain starter)",
            DitPreset.Tiny => "5K – 50K images (single 16–24 GB GPU, custom domain model)",
            DitPreset.Small => "50K – 500K images (24–80 GB GPU or TPU v6e-1/4)",
            DitPreset.Base => "500K – 5M images (Cloud TPU v6e-4 sweet spot)",
            DitPreset.Large => "5M – 50M images (Cloud TPU v6e-8/16)",
            _ => "50M+ images (multi-host TPU v6e pod)"
        };

        return new DitArchitectureEstimate
        {
            DitParameters = ditTotal,
            CleanRoomVaeParameters = vaeParams,
            CleanRoomTextParameters = textParams,
            EmbedderParameters = embedParams,
            TransformerBlockParameters = blocksParams,
            OutputHeadParameters = outHead,
            GflopsPerImageAtMinStage = GflopsAt(minRes),
            GflopsPerImageAt256 = GflopsAt(256),
            GflopsPerImageAt512 = GflopsAt(512),
            GflopsPerImageAt1024 = GflopsAt(1024),
            InferenceBf16Bytes = bf16Bytes,
            InferenceQ8Bytes = q8Bytes,
            TrainingStatesBytes = trainBytes,
            TotalCurriculumSteps = p.Stages.Sum(s => s.Steps),
            RecommendedDatasetGuidance = guidance
        };
    }

    public static void SaveProject(string projectDir, ScratchDitProfile profile)
    {
        string dir = FoundryPaths.ExpandPath(projectDir);
        Directory.CreateDirectory(dir);
        string path = Path.Combine(dir, "project.json");
        File.WriteAllText(path, JsonSerializer.Serialize(profile with { ProjectDir = dir }, JsonOpts));
    }

    public static ScratchDitProfile LoadProject(string projectDir)
    {
        string dir = FoundryPaths.ExpandPath(projectDir);
        string path = Path.Combine(dir, "project.json");
        if (!File.Exists(path))
            throw new FileNotFoundException($"No Diffusion Forge project.json found in: {dir}");
        var loaded = JsonSerializer.Deserialize<ScratchDitProfile>(File.ReadAllText(path), JsonOpts)
                     ?? throw new InvalidDataException($"Could not parse project.json in {dir}");
        return loaded with { ProjectDir = dir };
    }

    /// <summary>Formats a concise human-readable architecture & budget summary.</summary>
    public static string FormatReport(ScratchDitProfile p, DitArchitectureEstimate est)
    {
        var lines = new List<string>
        {
            $"From-Scratch Image Model Blueprint: {p.ModelName} ({p.Preset} | {p.Mode})",
            $"  DiT Backbone        : Depth={p.Depth}L | Hidden={p.HiddenDim} | Heads={p.NumHeads} (HD={p.HeadDim}) | SwiGLU={p.SwiGluHiddenDim} | Patch={p.PatchSize}x{p.PatchSize}",
            $"  Latent VAE          : {p.VaeKind} ({p.LatentChannels}-ch, {p.EffectiveVaeDownsample}x compression)" +
                (est.CleanRoomVaeParameters > 0 ? $" [~{est.CleanRoomVaeParameters / 1_000_000.0:0.0}M trained from scratch]" : " [frozen open VAE]"),
            $"  Text Conditioning   : {p.TextEncoderKind} ({p.TextConditionDim}-dim, max {p.MaxTextTokens} toks)" +
                (est.CleanRoomTextParameters > 0 ? $" [~{est.CleanRoomTextParameters / 1_000_000.0:0.0}M trained from scratch]" : " [frozen open encoder]"),
            $"  Total Owned Params  : {est.TotalOwnedParameters:N0} ({est.TotalOwnedParameters / 1_000_000.0:0.0}M)  [DiT={est.DitParameters / 1_000_000.0:0.0}M]",
            $"  Forward Compute     : 256px={est.GflopsPerImageAt256:0.0} GF | 512px={est.GflopsPerImageAt512:0.0} GF | 1024px={est.GflopsPerImageAt1024:0.0} GF",
            $"  Footprint           : Train States ~{CheckpointInspector.FormatBytes(est.TrainingStatesBytes)} | Infer BF16={CheckpointInspector.FormatBytes(est.InferenceBf16Bytes)} | Q8_0={CheckpointInspector.FormatBytes(est.InferenceQ8Bytes)}",
            $"  Dataset Scale Guide : {est.RecommendedDatasetGuidance}",
            $"  Built-In Priors     : Calibration={(p.InjectCalibrationPriors ? "ON (ColorChecker/HSV Wheel/3D Spheres/Spatial)" : "OFF")} | SmartAug={(p.SmartAugmentations ? "ON (H-Flip/Pan/Tag-Shuffle)" : "OFF")}",
            $"  Core Fidelity Math  : PatchGAN+Laplacian={(p.EnableVaePatchGan ? "ON" : "OFF")} | AspectBucketing={(p.EnableAspectBucketing ? "ON" : "OFF")} | SD3/FLUX TimestepShift=AUTO",
            $"  Progressive Stages  : {p.Stages.Count} stages ({est.TotalCurriculumSteps:N0} DiT steps):"
        };
        foreach (var st in p.Stages)
        {
            lines.Add($"    - {st.Name,-22} {st.Resolution,4}px ({st.SequenceTokens(p.PatchSize, p.EffectiveVaeDownsample),4} toks) | {st.Steps,6:N0} steps | batch={st.MicroBatchSize}x{st.GradAccum} | lr={st.LearningRate:0.##E-0}");
        }
        return string.Join(Environment.NewLine, lines);
    }
}
