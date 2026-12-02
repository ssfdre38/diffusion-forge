namespace DiffusionForge.Core;

/// <summary>Standard from-scratch Rectified Flow Latent DiT model size presets.</summary>
public enum DitPreset
{
    Tiny,   // ~50M  (fast single-GPU / CPU sanity & synthetic convergence)
    Small,  // ~140M (lightweight custom domain image model)
    Base,   // ~400M (sweet spot for Cloud TPU v6e-4 from-scratch training)
    Large,  // ~860M (high-fidelity foundation backbone)
    Xl      // ~1.6B (flagship photorealistic Rectified Flow DiT)
}

/// <summary>Latent space VAE backend used during latent pre-caching and sampling.</summary>
public enum FoundryVaeKind
{
    Flux16Ch,       // 16-channel 8x spatial compression (black-forest-labs/FLUX.1-dev or SD3 VAE)
    Sdxl4Ch,        // 4-channel 8x spatial compression (madebyollin/sdxl-vae-fp16-fix)
    CleanRoomCustom // Train your own KL-VAE from scratch
}

/// <summary>Frozen text conditioning encoder used during pre-caching and inference.</summary>
public enum FoundryTextEncoderKind
{
    T5Base,   // google/flan-t5-base (768-dim, fast & light)
    T5Large,  // google/flan-t5-large (1024-dim, strong prompt adherence)
    T5Xxl,    // google/t5-v1_1-xxl (4096-dim, FLUX/PixArt-class semantics)
    ClipL     // openai/clip-vit-large-patch14 (768-dim, ultra-light)
}

/// <summary>Single stage in a progressive resolution pretraining curriculum (e.g., 256 -> 512 -> 1024).</summary>
public sealed record ProgressiveStageSpec
{
    public required string Name { get; init; }
    public int Resolution { get; init; }
    public int Steps { get; init; }
    public int MicroBatchSize { get; init; }
    public int GradAccum { get; init; }
    public double LearningRate { get; init; }
    public int LatentGridSide => Math.Max(1, Resolution / 8);
    public int SequenceTokens(int patchSize) => (LatentGridSide / Math.Max(1, patchSize)) * (LatentGridSide / Math.Max(1, patchSize));
}

/// <summary>Complete architectural blueprint for building a clean-room Rectified Flow Latent DiT from scratch.</summary>
public sealed record ScratchDitProfile
{
    public required string ModelName { get; init; }
    public DitPreset Preset { get; init; } = DitPreset.Base;
    public ComputeTarget Backend { get; init; } = ComputeTarget.CloudTpuXla;
    public FoundryVaeKind VaeKind { get; init; } = FoundryVaeKind.Flux16Ch;
    public FoundryTextEncoderKind TextEncoderKind { get; init; } = FoundryTextEncoderKind.T5Base;

    // Backbone geometry (2D RoPE + QK-RMSNorm + SwiGLU + Cross-Attention + adaLN-Zero)
    public int HiddenDim { get; init; } = 1024;
    public int Depth { get; init; } = 18;
    public int NumHeads { get; init; } = 16;
    public int PatchSize { get; init; } = 2;
    public double MlpRatio { get; init; } = 2.6667; // SwiGLU 3-matrix hidden dim = round_64(HiddenDim * MlpRatio)
    public int MaxTextTokens { get; init; } = 128;

    // Rectified Flow & Regularization
    public double CfgDropoutProb { get; init; } = 0.10;
    public double EmaDecay { get; init; } = 0.9999;
    public double WeightDecay { get; init; } = 0.01;
    public double GradClipNorm { get; init; } = 1.0;
    public double LogitNormalMean { get; init; } = 0.0;
    public double LogitNormalStd { get; init; } = 1.0;
    public int ValidationEverySteps { get; init; } = 1000;
    public int CheckpointEverySteps { get; init; } = 2000;
    public bool GradientCheckpointing { get; init; } = true;

    // Progressive Resolution Curriculum (256 -> 512 -> 1024)
    public IReadOnlyList<ProgressiveStageSpec> Stages { get; init; } = Array.Empty<ProgressiveStageSpec>();

    // Cloud / Storage settings
    public string OutputDir { get; init; } = "./scratch_dit_foundry";
    public string GcpProjectId { get; init; } = "";
    public string GcpZone { get; init; } = "us-east5-b";
    public string TpuAcceleratorType { get; init; } = "v6e-4";
    public string GcsBucketUri { get; init; } = "";
    public bool UseSpotTpu { get; init; } = true;

    public int LatentChannels => VaeKind == FoundryVaeKind.Sdxl4Ch ? 4 : 16;
    public int HeadDim => HiddenDim / Math.Max(1, NumHeads);
    public int SwiGluHiddenDim => Math.Max(64, ((int)Math.Round(HiddenDim * MlpRatio / 64.0)) * 64);

    public int TextConditionDim => TextEncoderKind switch
    {
        FoundryTextEncoderKind.T5Xxl => 4096,
        FoundryTextEncoderKind.T5Large => 1024,
        _ => 768
    };

    public string DefaultVaeRepoId => VaeKind switch
    {
        FoundryVaeKind.Sdxl4Ch => "madebyollin/sdxl-vae-fp16-fix",
        FoundryVaeKind.CleanRoomCustom => "./custom_vae",
        _ => "black-forest-labs/FLUX.1-schnell"
    };

    public string DefaultTextEncoderRepoId => TextEncoderKind switch
    {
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

/// <summary>Analytical parameter, FLOP, and memory budget report for a ScratchDitProfile.</summary>
public sealed record DitArchitectureEstimate
{
    public long TotalParameters { get; init; }
    public long EmbedderParameters { get; init; }
    public long TransformerBlockParameters { get; init; }
    public long OutputHeadParameters { get; init; }
    public double GflopsPerImageAt256 { get; init; }
    public double GflopsPerImageAt512 { get; init; }
    public double GflopsPerImageAt1024 { get; init; }
    public long InferenceBf16Bytes { get; init; }
    public long InferenceQ8Bytes { get; init; }
    public long TrainingStatesBytes { get; init; } // BF16 weights + FP32 master + AdamW m/v + EMA
    public int TotalCurriculumSteps { get; init; }
}

/// <summary>Creates validated from-scratch Rectified Flow DiT blueprints and computes exact parameter/FLOP/memory budgets.</summary>
public static class DitBlueprint
{
    /// <summary>Returns a battle-tested from-scratch Rectified Flow DiT blueprint with a 3-stage 256->512->1024 curriculum.</summary>
    public static ScratchDitProfile CreatePreset(
        DitPreset preset,
        ComputeTarget backend = ComputeTarget.CloudTpuXla,
        string modelName = "haven_dit_v1",
        FoundryVaeKind vae = FoundryVaeKind.Flux16Ch,
        FoundryTextEncoderKind textEncoder = FoundryTextEncoderKind.T5Base)
    {
        (int dim, int depth, int heads, double baseLr) = preset switch
        {
            DitPreset.Tiny  => (512,  10, 8,  3e-4),
            DitPreset.Small => (768,  12, 12, 2e-4),
            DitPreset.Base  => (1024, 18, 16, 1.5e-4),
            DitPreset.Large => (1280, 24, 20, 1e-4),
            DitPreset.Xl    => (1536, 28, 24, 8e-5),
            _               => (1024, 18, 16, 1.5e-4)
        };

        bool isTpu = backend == ComputeTarget.CloudTpuXla;
        var stages = new List<ProgressiveStageSpec>
        {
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
        };

        return new ScratchDitProfile
        {
            ModelName = string.IsNullOrWhiteSpace(modelName) ? "haven_dit_v1" : modelName.Trim(),
            Preset = preset,
            Backend = backend,
            VaeKind = vae,
            TextEncoderKind = textEncoder,
            HiddenDim = dim,
            Depth = depth,
            NumHeads = heads,
            PatchSize = 2,
            Stages = stages
        };
    }

    /// <summary>Computes exact parameter counts, forward GFLOPs at 256/512/1024, and BF16/Q8/AdamW+EMA memory budgets.</summary>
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

        // 1. Input embedders: patchify Linear(C*P*P -> D) + timestep MLP (256->D->D) + text proj (Dtxt->D)
        long patchEmb = (C * P * P) * D + D;
        long timeEmb = 256 * D + D + D * D + D;
        long textProj = Dtxt * D + D;
        long embedParams = patchEmb + timeEmb + textProj;

        // 2. Per DiT Block:
        //    - Self-Attention (Q, K, V, O): 4 * D * D + QK-RMSNorm (2 * HD)
        //    - Cross-Attention (Q: D->D, K/V: D->D, O: D->D): 4 * D * D + QK-RMSNorm (2 * HD)
        //    - SwiGLU FFN (gate, up, down): 3 * D * F
        //    - adaLN-Zero modulation (6 * D for self-attn + FFN shift/scale/gate): D * (6 * D) + 6 * D
        long perBlock = (4 * D * D + 2 * HD)
                      + (4 * D * D + 2 * HD)
                      + (3 * D * F)
                      + (6 * D * D + 6 * D);
        long blocksParams = L * perBlock;

        // 3. Final adaLN (D -> 2*D) + unpatchify Linear(D -> C*P*P)
        long outHead = (D * 2 * D + 2 * D) + (D * (C * P * P) + (C * P * P));
        long total = embedParams + blocksParams + outHead;

        double GflopsAt(int res)
        {
            long latSide = Math.Max(1, res / 8);
            long nTok = (latSide / P) * (latSide / P);
            long nTxt = Math.Max(1, p.MaxTextTokens);

            // Linear MACs * 2 + Self/Cross Attention score/context FLOPs
            double blockLinear = 2.0 * nTok * (4.0 * D * D + 2.0 * D * D + 3.0 * D * F)
                               + 2.0 * nTxt * (2.0 * D * D)
                               + 2.0 * (6.0 * D * D);
            double selfAttn = 4.0 * nTok * nTok * D;
            double crossAttn = 4.0 * nTok * nTxt * D;
            double totalFlops = L * (blockLinear + selfAttn + crossAttn) + 2.0 * nTok * D * (C * P * P) * 2.0;
            return totalFlops / 1e9;
        }

        // Training state bytes per param: BF16 weights (2) + BF16 grads (2) + FP32 master (4) + AdamW m,v (8) + EMA FP32 (4) = 20 bytes/param
        long trainBytes = total * 20L;
        long bf16Bytes = total * 2L;
        long q8Bytes = (total * 34L) / 32L;
        int totalSteps = p.Stages.Sum(s => s.Steps);

        return new DitArchitectureEstimate
        {
            TotalParameters = total,
            EmbedderParameters = embedParams,
            TransformerBlockParameters = blocksParams,
            OutputHeadParameters = outHead,
            GflopsPerImageAt256 = GflopsAt(256),
            GflopsPerImageAt512 = GflopsAt(512),
            GflopsPerImageAt1024 = GflopsAt(1024),
            InferenceBf16Bytes = bf16Bytes,
            InferenceQ8Bytes = q8Bytes,
            TrainingStatesBytes = trainBytes,
            TotalCurriculumSteps = totalSteps
        };
    }

    /// <summary>Formats a concise human-readable architecture & budget summary.</summary>
    public static string FormatReport(ScratchDitProfile p, DitArchitectureEstimate est)
    {
        var lines = new List<string>
        {
            $"From-Scratch Rectified Flow DiT Blueprint: {p.ModelName} ({p.Preset})",
            $"  Backbone            : Depth={p.Depth}L | Hidden={p.HiddenDim} | Heads={p.NumHeads} (HD={p.HeadDim}) | SwiGLU={p.SwiGluHiddenDim} | Patch={p.PatchSize}x{p.PatchSize}",
            $"  Latent / Text Cond  : {p.VaeKind} ({p.LatentChannels}-ch) | {p.TextEncoderKind} ({p.TextConditionDim}-dim, max {p.MaxTextTokens} toks)",
            $"  Total Parameters    : {est.TotalParameters:N0} ({est.TotalParameters / 1_000_000.0:0.0}M)",
            $"  Forward Compute     : 256px={est.GflopsPerImageAt256:0.0} GF | 512px={est.GflopsPerImageAt512:0.0} GF | 1024px={est.GflopsPerImageAt1024:0.0} GF",
            $"  Footprint           : Train States ~{CheckpointInspector.FormatBytes(est.TrainingStatesBytes)} | Infer BF16={CheckpointInspector.FormatBytes(est.InferenceBf16Bytes)} | Q8_0={CheckpointInspector.FormatBytes(est.InferenceQ8Bytes)}",
            $"  Progressive Stages  : {p.Stages.Count} stages ({est.TotalCurriculumSteps:N0} total steps):"
        };
        foreach (var st in p.Stages)
        {
            lines.Add($"    - {st.Name,-22} {st.Resolution,4}px ({st.SequenceTokens(p.PatchSize),4} toks) | {st.Steps,6:N0} steps | batch={st.MicroBatchSize}x{st.GradAccum} | lr={st.LearningRate:0.##E-0}");
        }
        return string.Join(Environment.NewLine, lines);
    }
}
