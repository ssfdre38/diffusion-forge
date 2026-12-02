// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-DiffusionForge-Commercial

namespace DiffusionForge.Core;

/// <summary>Training architecture mode for building a brand-new image model from scratch.</summary>
public enum FoundryMode
{
    /// <summary>100% clean-room from scratch: trains your own KL-VAE + Tokenizer + Text Transformer + Rectified Flow DiT using ONLY your training images (zero pretrained weights).</summary>
    CleanRoomScratch,

    /// <summary>Trains a brand-new Rectified Flow DiT generator from scratch while using a frozen open latent VAE + T5/CLIP encoder for faster 512px/1024px convergence.</summary>
    HybridOpenLatent
}

/// <summary>Detected image model architecture inside a SafeTensors or GGUF weight file.</summary>
public enum DiffusionArch
{
    Unknown,
    HavenDit,
    HavenVae,
    HavenTextEncoder,
    HavenBundle,
    Sd15,
    Sd21,
    Sdxl,
    PonyXl,
    Sd3,
    Flux1,
    Flux2,
    Wan,
    Ltx2
}

/// <summary>Functional component role inside a trained model or packaged bundle.</summary>
public enum ComponentKind
{
    Backbone,
    Vae,
    TextEncoder,
    Conditioner,
    Ema,
    Other
}

/// <summary>Spatial/transformer block grouping for tensor inspection.</summary>
public enum BackboneBlockGroup
{
    NonBackbone,
    Input,
    Middle,
    Output,
    JointOrDouble,
    Single
}

/// <summary>Noise/velocity parameterization recorded in model metadata.</summary>
public enum PredictionType
{
    Auto,
    Epsilon,
    VPrediction,
    FlowMatching
}

/// <summary>Target floating-point storage format for SafeTensors model packaging.</summary>
public enum ScalarPrecision
{
    Preserve,
    Fp32,
    Fp16,
    Bf16
}

/// <summary>Target quantization format when exporting native GGUF v3 weights.</summary>
public enum GgufQuantType
{
    F32 = 0,
    F16 = 1,
    Q8_0 = 8,
    BF16 = 30
}

/// <summary>Training compute target for from-scratch model training.</summary>
public enum ComputeTarget
{
    LocalGpuOrCpu,
    CloudTpuXla
}

/// <summary>Container format detected during zero-copy binary header inspection.</summary>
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

/// <summary>Per-component parameter and byte rollup inside a trained model.</summary>
public sealed record ComponentSummary(
    ComponentKind Component,
    int TensorCount,
    long ParameterCount,
    long TotalBytes,
    string PrimaryDtype);

/// <summary>Zero-copy binary inspection report for a SafeTensors or GGUF model file.</summary>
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

/// <summary>Options controlling constant-RAM 2-pass native C# GGUF v3 export.</summary>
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

/// <summary>Result summary from native GGUF v3 export.</summary>
public sealed record GgufExportSummary
{
    public required string OutputPath { get; init; }
    public long OutputFileBytes { get; init; }
    public int ExportedTensors { get; init; }
    public int QuantizedTensors { get; init; }
    public string ArchTag { get; init; } = "";
    public GgufQuantType EffectiveQuant { get; init; }
}

/// <summary>Cross-platform path utilities honoring Linux XDG_DATA_HOME / $HOME and Windows %USERPROFILE%.</summary>
public static class FoundryPaths
{
    /// <summary>Case-sensitive on Linux, case-insensitive on Windows/macOS.</summary>
    public static StringComparison PathComparison =>
        OperatingSystem.IsLinux() ? StringComparison.Ordinal : StringComparison.OrdinalIgnoreCase;

    /// <summary>Returns the default user model projects root directory across Windows, Linux (XDG_DATA_HOME / $HOME), and macOS.</summary>
    public static string GetDefaultProjectsRoot()
    {
        if (OperatingSystem.IsLinux())
        {
            string? xdgData = Environment.GetEnvironmentVariable("XDG_DATA_HOME");
            if (!string.IsNullOrWhiteSpace(xdgData))
            {
                return Path.Combine(xdgData.Trim(), "diffusion-forge", "models");
            }
        }

        string home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
        if (string.IsNullOrWhiteSpace(home))
        {
            home = Environment.GetEnvironmentVariable("HOME")
                   ?? Environment.GetEnvironmentVariable("USERPROFILE")
                   ?? Environment.CurrentDirectory;
        }
        return Path.Combine(home, "diffusion-forge-models");
    }

    /// <summary>Expands leading '~', '$HOME', or '%USERPROFILE%' and returns a normalized absolute path.</summary>
    public static string ExpandPath(string rawPath)
    {
        if (string.IsNullOrWhiteSpace(rawPath)) return Environment.CurrentDirectory;
        string p = rawPath.Trim();
        string home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
        if (string.IsNullOrWhiteSpace(home))
            home = Environment.GetEnvironmentVariable("HOME") ?? Environment.GetEnvironmentVariable("USERPROFILE") ?? "";

        if (!string.IsNullOrEmpty(home))
        {
            if (p == "~") p = home;
            else if (p.StartsWith("~/", StringComparison.Ordinal) || p.StartsWith("~\\", StringComparison.Ordinal))
                p = Path.Combine(home, p[2..]);
            else if (p.StartsWith("$HOME/", StringComparison.Ordinal) || p.StartsWith("$HOME\\", StringComparison.Ordinal))
                p = Path.Combine(home, p[6..]);
            else if (p.Equals("$HOME", StringComparison.Ordinal))
                p = home;
        }

        return Path.GetFullPath(Environment.ExpandEnvironmentVariables(p));
    }
}
