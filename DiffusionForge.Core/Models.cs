// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-DiffusionForge-Commercial

using System.Runtime.InteropServices;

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

/// <summary>Cross-platform path utilities honoring Linux XDG_DATA_HOME / $HOME, Windows %USERPROFILE%, and UAC split-token mapped NAS shares.</summary>
public static class FoundryPaths
{
    private static readonly IntPtr HkeyCurrentUser = new(unchecked((int)0x80000001));
    private const uint KeyRead = 0x20019;
    private const uint RegSz = 1;
    private const uint RegExpandSz = 2;

    [DllImport("advapi32.dll", CharSet = CharSet.Unicode)]
    private static extern int RegOpenKeyExW(IntPtr hKey, string lpSubKey, uint ulOptions, uint samDesired, out IntPtr phkResult);

    [DllImport("advapi32.dll", CharSet = CharSet.Unicode)]
    private static extern int RegEnumKeyExW(IntPtr hKey, uint dwIndex, char[] lpName, ref uint lpcchName, IntPtr lpReserved, IntPtr lpClass, IntPtr lpcchClass, IntPtr lpftLastWriteTime);

    [DllImport("advapi32.dll", CharSet = CharSet.Unicode)]
    private static extern int RegQueryValueExW(IntPtr hKey, string lpValueName, IntPtr lpReserved, out uint lpType, byte[]? lpData, ref uint lpcbData);

    [DllImport("advapi32.dll")]
    private static extern int RegCloseKey(IntPtr hKey);

    /// <summary>Case-sensitive on Linux, case-insensitive on Windows/macOS.</summary>
    public static StringComparison PathComparison =>
        OperatingSystem.IsLinux() ? StringComparison.Ordinal : StringComparison.OrdinalIgnoreCase;

    private static readonly string[] IgnoredNasFolders =
        ["#recycle", "#snapshot", "@eaDir", "$RECYCLE.BIN", "System Volume Information", ".zfs", ".Trash-1000"];

    /// <summary>
    /// Safely enumerates files recursively without crashing on NAS/SMB restricted system folders
    /// (#recycle, #snapshot, @eaDir, $RECYCLE.BIN, System Volume Information) or symlink cycles.
    /// </summary>
    public static IEnumerable<string> SafeEnumerateFiles(string rootDir, string searchPattern = "*")
    {
        string dir = ExpandPath(rootDir);
        if (!Directory.Exists(dir)) yield break;

        var opts = new EnumerationOptions
        {
            RecurseSubdirectories = true,
            IgnoreInaccessible = true,
            ReturnSpecialDirectories = false,
            AttributesToSkip = FileAttributes.System | FileAttributes.ReparsePoint
        };

        foreach (string f in Directory.EnumerateFiles(dir, searchPattern, opts))
        {
            if (IsInsideIgnoredFolder(f)) continue;
            yield return f;
        }
    }

    public static bool IsInsideIgnoredFolder(string path)
    {
        foreach (string bad in IgnoredNasFolders)
        {
            if (path.Contains($"\\{bad}\\", StringComparison.OrdinalIgnoreCase) ||
                path.Contains($"/{bad}/", StringComparison.OrdinalIgnoreCase) ||
                path.EndsWith($"\\{bad}", StringComparison.OrdinalIgnoreCase) ||
                path.EndsWith($"/{bad}", StringComparison.OrdinalIgnoreCase))
            {
                return true;
            }
        }
        return false;
    }

    /// <summary>
    /// Reads persistent mapped Windows network/NAS drives from HKCU\Network (zero-NuGet Win32 API).
    /// Crucial when running in an elevated Administrator logon session where UAC hides standard-user drive letters (e.g. N: -> \\nas\storage).
    /// </summary>
    public static IReadOnlyList<(string DriveLetter, string RemotePath)> EnumerateWindowsMappedNetworkDrives()
    {
        var results = new List<(string DriveLetter, string RemotePath)>();
        if (!OperatingSystem.IsWindows()) return results;

        if (RegOpenKeyExW(HkeyCurrentUser, "Network", 0, KeyRead, out IntPtr netKey) != 0)
            return results;

        try
        {
            char[] nameBuf = new char[64];
            for (uint idx = 0; ; idx++)
            {
                uint nameLen = (uint)nameBuf.Length;
                int rc = RegEnumKeyExW(netKey, idx, nameBuf, ref nameLen, IntPtr.Zero, IntPtr.Zero, IntPtr.Zero, IntPtr.Zero);
                if (rc != 0) break;

                string letter = new string(nameBuf, 0, (int)nameLen).Trim();
                if (letter.Length != 1 || !char.IsLetter(letter[0])) continue;

                if (RegOpenKeyExW(netKey, letter, 0, KeyRead, out IntPtr driveKey) != 0) continue;
                try
                {
                    uint dataLen = 0;
                    if (RegQueryValueExW(driveKey, "RemotePath", IntPtr.Zero, out uint valType, null, ref dataLen) == 0 &&
                        (valType == RegSz || valType == RegExpandSz) && dataLen >= 2 && dataLen <= 8192)
                    {
                        byte[] buf = new byte[dataLen];
                        if (RegQueryValueExW(driveKey, "RemotePath", IntPtr.Zero, out valType, buf, ref dataLen) == 0)
                        {
                            string remote = System.Text.Encoding.Unicode.GetString(buf, 0, (int)dataLen).TrimEnd('\0').Trim();
                            if (!string.IsNullOrWhiteSpace(remote))
                            {
                                results.Add((letter.ToUpperInvariant(), remote));
                            }
                        }
                    }
                }
                finally
                {
                    RegCloseKey(driveKey);
                }
            }
        }
        finally
        {
            RegCloseKey(netKey);
        }

        return results;
    }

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

    /// <summary>
    /// Expands leading '~', '$HOME', '%USERPROFILE%', and (on Windows) translates unmounted UAC split-token
    /// mapped NAS drive letters (e.g. N:\datasets -> \\nas\storage\datasets) when the letter isn't visible in the current token.
    /// </summary>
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

        p = Environment.ExpandEnvironmentVariables(p);

        // Transparently translate Windows mapped NAS drive letters (e.g. N:\foo) to UNC (\\server\share\foo)
        // whenever UAC split-token elevation hides the mapped letter from the current process token!
        if (OperatingSystem.IsWindows() && p.Length >= 2 && char.IsLetter(p[0]) && p[1] == ':')
        {
            string driveRoot = $"{char.ToUpperInvariant(p[0])}:\\";
            if (!Directory.Exists(driveRoot))
            {
                string letter = char.ToUpperInvariant(p[0]).ToString();
                foreach (var (mappedLetter, remotePath) in EnumerateWindowsMappedNetworkDrives())
                {
                    if (mappedLetter.Equals(letter, StringComparison.OrdinalIgnoreCase))
                    {
                        string suffix = p.Length > 2 ? p[2..].TrimStart('\\', '/') : "";
                        p = string.IsNullOrEmpty(suffix) ? remotePath : Path.Combine(remotePath, suffix);
                        break;
                    }
                }
            }
        }

        return Path.GetFullPath(p);
    }
}
