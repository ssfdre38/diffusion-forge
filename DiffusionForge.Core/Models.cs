using System.Runtime.CompilerServices;

namespace DiffusionForge.Core;

/// <summary>Detected diffusion checkpoint model family compatible with Haven Diffusion / sd.cpp / diffusers.</summary>
public enum DiffusionArch
{
    Unknown,
    Sd15,
    Sd21,
    Sdxl,
    PonyXl,
    Sd3,
    Flux1,
    Flux2,
    Wan,
    Ltx2,
    HavenDit
}

/// <summary>Functional component role inside a bundled diffusion checkpoint.</summary>
public enum ComponentKind
{
    Backbone,
    Vae,
    TextEncoder,
    Conditioner,
    Ema,
    Other
}

/// <summary>Spatial/attention block group used for block-weighted checkpoint merging.</summary>
public enum BackboneBlockGroup
{
    NonBackbone,
    Input,
    Middle,
    Output,
    JointOrDouble,
    Single
}

/// <summary>Noise prediction parameterization recorded in checkpoint metadata.</summary>
public enum PredictionType
{
    Auto,
    Epsilon,
    VPrediction,
    FlowMatching
}

/// <summary>Target floating-point storage format for SafeTensors checkpoint forging.</summary>
public enum ScalarPrecision
{
    Preserve,
    Fp32,
    Fp16,
    Bf16
}

/// <summary>Target quantization format when exporting native GGUF files for haven-diffusion / sd.cpp.</summary>
public enum GgufQuantType
{
    F32 = 0,
    F16 = 1,
    Q8_0 = 8,
    BF16 = 30
}

/// <summary>Training compute target for full checkpoint / DreamBooth training bundles.</summary>
public enum ComputeTarget
{
    CudaDiffusers,
    CloudTpuXla
}

/// <summary>Container format detected during binary header inspection.</summary>
public enum ContainerFormat
{
    Unknown,
    SafeTensors,
    Gguf
}

/// <summary>Single tensor descriptor extracted from SafeTensors or GGUF headers.</summary>
public sealed record CheckpointTensorInfo
{
    public required string Name { get; init; }
    public required string Dtype { get; init; }
    public required long[] Shape { get; init; }
    public required long ByteLength { get; init; }
    public required ulong DataOffset { get; init; }
    public required ComponentKind Component { get; init; }
    public required BackboneBlockGroup BlockGroup { get; init; }
    public int BlockIndex { get; init; } = -1;

    public long ElementCount
    {
        get
        {
            if (Shape.Length == 0) return 0;
            long prod = 1;
            foreach (long d in Shape) prod *= Math.Max(0, d);
            return prod;
        }
    }
}

/// <summary>Per-component parameter and byte rollup inside a checkpoint.</summary>
public sealed record ComponentSummary(
    ComponentKind Component,
    int TensorCount,
    long ParameterCount,
    long TotalBytes,
    string PrimaryDtype);

/// <summary>Full zero-copy binary inspection report for a diffusion checkpoint or standalone component.</summary>
public sealed record CheckpointInspectionReport
{
    public required string FilePath { get; init; }
    public required long FileSizeBytes { get; init; }
    public required ContainerFormat Format { get; init; }
    public int FormatVersion { get; init; }
    public DiffusionArch DetectedArchitecture { get; init; }
    public PredictionType DetectedPrediction { get; init; }
    public ulong HeaderBytes { get; init; }
    public ulong TensorDataBaseOffset { get; init; }
    public int TensorCount { get; init; }
    public long TotalParameters { get; init; }
    public long TotalTensorBytes { get; init; }
    public long EmaBytes { get; init; }
    public bool HasVae { get; init; }
    public bool HasTextEncoder { get; init; }
    public bool HasBackbone { get; init; }
    public bool HasEmaWeights { get; init; }
    public IReadOnlyDictionary<string, string> Metadata { get; init; } = new Dictionary<string, string>();
    public IReadOnlyDictionary<string, int> DtypeCounts { get; init; } = new Dictionary<string, int>();
    public IReadOnlyList<ComponentSummary> ComponentBreakdown { get; init; } = Array.Empty<ComponentSummary>();
    public IReadOnlyList<string> Warnings { get; init; } = Array.Empty<string>();
    public IReadOnlyList<CheckpointTensorInfo> Tensors { get; init; } = Array.Empty<CheckpointTensorInfo>();
}

/// <summary>One LoRA adapter entry to permanently bake into base diffusion weights.</summary>
public sealed record LoraBakeSpec
{
    public required string LoraPath { get; init; }
    public double Strength { get; init; } = 1.0;
}

/// <summary>Interpolation algorithm used when blending two diffusion checkpoints.</summary>
public enum MergeMethod
{
    LinearWeightedSum,
    Slerp
}

/// <summary>Per-component / per-block blend weights (0.0 = 100% Model A, 1.0 = 100% Model B).</summary>
public sealed record BlockWeightProfile
{
    public double BaseAlpha { get; init; } = 0.5;
    public double InputBlocksAlpha { get; init; } = 0.5;
    public double MiddleBlockAlpha { get; init; } = 0.5;
    public double OutputBlocksAlpha { get; init; } = 0.5;
    public double TextEncoderAlpha { get; init; } = 0.5;
    public double VaeAlpha { get; init; } = 0.0;
    public MergeMethod Method { get; init; } = MergeMethod.LinearWeightedSum;
}

/// <summary>Unified recipe for pruning, precision casting, VAE/encoder swapping, block merging, and LoRA baking.</summary>
public sealed record CheckpointForgeRecipe
{
    public required string PrimaryCheckpointPath { get; init; }
    public required string OutputPath { get; init; }
    public string? SecondaryCheckpointPath { get; init; }
    public BlockWeightProfile MergeWeights { get; init; } = new();
    public IReadOnlyList<LoraBakeSpec> LorasToBake { get; init; } = Array.Empty<LoraBakeSpec>();
    public string? SwapVaePath { get; init; }
    public string? SwapClipLPath { get; init; }
    public bool PruneEmaWeights { get; init; } = true;
    public bool IncludeVae { get; init; } = true;
    public bool IncludeTextEncoders { get; init; } = true;
    public ScalarPrecision TargetPrecision { get; init; } = ScalarPrecision.Bf16;
    public bool KeepVaeFp32 { get; init; } = true;
    public bool KeepNormsFp32 { get; init; } = false;
    public PredictionType PredictionOverride { get; init; } = PredictionType.Auto;
    public string? CheckpointName { get; init; }
}

/// <summary>Execution telemetry produced after forging a SafeTensors checkpoint.</summary>
public sealed record CheckpointForgeSummary
{
    public required string OutputPath { get; init; }
    public long OutputFileBytes { get; init; }
    public int WrittenTensors { get; init; }
    public int PrunedEmaTensors { get; init; }
    public long PrunedEmaBytes { get; init; }
    public int MergedTensors { get; init; }
    public int SwappedVaeTensors { get; init; }
    public int BakedLoraTargets { get; init; }
    public DiffusionArch OutputArchitecture { get; init; }
    public IReadOnlyList<string> Notes { get; init; } = Array.Empty<string>();
}

/// <summary>Options controlling native C# GGUF export for haven-diffusion / sd.cpp.</summary>
public sealed record GgufExportOptions
{
    public required string InputSafeTensorsPath { get; init; }
    public required string OutputGgufPath { get; init; }
    public GgufQuantType QuantType { get; init; } = GgufQuantType.Q8_0;
    public bool BackboneOnly { get; init; } = false;
    public bool KeepOneDimTensorsFloat { get; init; } = true;
    public bool PruneEmaWeights { get; init; } = true;
    public string? ModelName { get; init; }
}

/// <summary>Result summary from native GGUF diffusion export.</summary>
public sealed record GgufExportSummary
{
    public required string OutputPath { get; init; }
    public long OutputFileBytes { get; init; }
    public int ExportedTensors { get; init; }
    public int QuantizedTensors { get; init; }
    public string ArchTag { get; init; } = "";
    public GgufQuantType EffectiveQuant { get; init; }
}

/// <summary>Full checkpoint / DreamBooth training specification emitted for CUDA or Cloud TPU v5e/v6e.</summary>
public sealed record CheckpointTrainProfile
{
    public required string ModelName { get; init; }
    public DiffusionArch Architecture { get; init; } = DiffusionArch.Sdxl;
    public ComputeTarget Backend { get; init; } = ComputeTarget.CudaDiffusers;
    public string PretrainedModelId { get; init; } = "stabilityai/stable-diffusion-xl-base-1.0";
    public string InstancePrompt { get; init; } = "photo of ohwx person";
    public string ClassPrompt { get; init; } = "photo of a person";
    public bool UsePriorPreservation { get; init; } = true;
    public double PriorLossWeight { get; init; } = 1.0;
    public bool TrainTextEncoder { get; init; } = false;
    public PredictionType Prediction { get; init; } = PredictionType.Epsilon;
    public int Resolution { get; init; } = 1024;
    public int BatchSize { get; init; } = 2;
    public int GradientAccumulation { get; init; } = 4;
    public int MaxTrainSteps { get; init; } = 1200;
    public double LearningRate { get; init; } = 2e-6;
    public double TextEncoderLr { get; init; } = 5e-7;
    public string MixedPrecision { get; init; } = "bf16";
    public bool GradientCheckpointing { get; init; } = true;
    public string OutputDir { get; init; } = "./forged_checkpoint";
    public string GcpProjectId { get; init; } = "";
    public string GcpZone { get; init; } = "us-east5-b";
    public string TpuAcceleratorType { get; init; } = "v6e-4";
    public string GcsBucketUri { get; init; } = "";
    public bool UseSpotTpu { get; init; } = true;

    public int TpuChipCount => TpuAcceleratorType.Trim().Split('-').LastOrDefault() is string s && int.TryParse(s, out int chips) && chips > 0 ? chips : 4;
    public int EffectiveBatchSize => Math.Max(1, BatchSize) * Math.Max(1, GradientAccumulation) * (Backend == ComputeTarget.CloudTpuXla ? TpuChipCount : 1);
}

/// <summary>Emitted training scripts and documentation bundle.</summary>
public sealed record EmittedTrainingBundle
{
    public required string OutputDirectory { get; init; }
    public required CheckpointTrainProfile Profile { get; init; }
    public IReadOnlyDictionary<string, string> Files { get; init; } = new Dictionary<string, string>();
}

/// <summary>Telemetry snapshot from a live haven-diffusion / sd-server instance.</summary>
public sealed record HavenDiffusionTelemetry
{
    public required string ServerUrl { get; init; }
    public bool IsReachable { get; init; }
    public string? ActiveModel { get; init; }
    public string? ErrorMessage { get; init; }
    public IReadOnlyList<string> Models { get; init; } = Array.Empty<string>();
}
