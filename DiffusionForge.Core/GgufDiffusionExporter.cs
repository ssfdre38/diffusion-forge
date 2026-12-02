// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-DiffusionForge-Commercial

using System.Diagnostics;
using System.Text;

namespace DiffusionForge.Core;

/// <summary>
/// Native C# GGUF v3 binary writer for diffusion checkpoints compatible with haven-diffusion / sd.cpp,
/// supporting F32, F16, BF16, and real GGML Q8_0 block quantization with automatic 1D/norm float preservation.
/// </summary>
public static class GgufDiffusionExporter
{
    private const uint GgufMagic = 0x46554747; // "GGUF" LE
    private const int GgufVersion = 3;
    private const int Alignment = 32;

    private sealed record GgufPlannedTensor(
        CheckpointTensorInfo Source,
        uint GgmlType,
        ulong EncodedByteLength,
        ulong DataOffset);

    /// <summary>Converts a SafeTensors diffusion checkpoint directly into a native GGUF v3 binary file using constant-RAM 2-pass streaming.</summary>
    public static GgufExportSummary Export(
        GgufExportOptions options,
        IProgress<string>? progress = null,
        CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(options);
        string inPath = Path.GetFullPath(options.InputSafeTensorsPath);
        string outPath = Path.GetFullPath(options.OutputGgufPath);

        if (!File.Exists(inPath))
        {
            throw new FileNotFoundException($"Input SafeTensors checkpoint not found: {inPath}");
        }

        var report = CheckpointInspector.Inspect(inPath);
        if (report.Format != ContainerFormat.SafeTensors)
        {
            throw new NotSupportedException("Native GGUF export requires a SafeTensors source file.");
        }

        var selected = report.Tensors
            .Where(t => !(options.PruneEmaWeights && t.Component == ComponentKind.Ema))
            .Where(t => !options.BackboneOnly || t.Component == ComponentKind.Backbone)
            .ToList();

        string archTag = MapArchToGgufTag(report.DetectedArchitecture);
        string modelName = string.IsNullOrWhiteSpace(options.ModelName)
            ? Path.GetFileNameWithoutExtension(outPath)
            : options.ModelName.Trim();

        var kvs = new List<(string Key, object Val, uint ValType)>
        {
            ("general.architecture", archTag, 8u),
            ("general.name", modelName, 8u),
            ("general.alignment", (uint)Alignment, 4u),
            ("general.file_type", (uint)options.QuantType, 4u),
            ("diffusion.source_architecture", report.DetectedArchitecture.ToString(), 8u)
        };

        // Pass 1 (Zero Payload RAM): compute exact target dtypes, encoded byte lengths, and 32-byte aligned offsets.
        var planned = new List<GgufPlannedTensor>(selected.Count);
        int quantizedCount = 0;
        ulong cursor = 0;
        for (int i = 0; i < selected.Count; i++)
        {
            ct.ThrowIfCancellationRequested();
            CheckpointTensorInfo t = selected[i];
            uint targetType = ResolveGgufTensorType(t, options);
            if (targetType == (uint)GgufQuantType.Q8_0)
            {
                quantizedCount++;
            }

            ulong encodedLen = ComputeGgufByteLength(t.ElementCount, targetType, (ulong)t.ByteLength, t.Dtype);
            ulong alignedOffset = ((cursor + Alignment - 1) / Alignment) * Alignment;
            planned.Add(new GgufPlannedTensor(t, targetType, encodedLen, alignedOffset));
            cursor = alignedOffset + encodedLen;
        }

        string? outDir = Path.GetDirectoryName(outPath);
        if (!string.IsNullOrEmpty(outDir)) Directory.CreateDirectory(outDir);

        // Pass 2 (Constant-RAM Streaming): write header, then stream 1 tensor at a time directly from inFs -> outFs.
        string tmpPath = $"{outPath}.tmp.{Guid.NewGuid():N}";
        try
        {
            using (var inFs = new FileStream(inPath, FileMode.Open, FileAccess.Read, FileShare.ReadWrite, 1024 * 1024))
            using (var outFs = new FileStream(tmpPath, FileMode.Create, FileAccess.Write, FileShare.None, 1024 * 1024))
            using (var bw = new BinaryWriter(outFs, Encoding.UTF8, leaveOpen: true))
            {
                bw.Write(GgufMagic);
                bw.Write((uint)GgufVersion);
                bw.Write((ulong)planned.Count);
                bw.Write((ulong)kvs.Count);

                foreach (var (key, val, valType) in kvs)
                {
                    WriteGgufString(bw, key);
                    bw.Write(valType);
                    if (valType == 8u) WriteGgufString(bw, (string)val);
                    else if (valType == 4u) bw.Write((uint)val);
                }

                foreach (var pt in planned)
                {
                    WriteGgufString(bw, pt.Source.Name);
                    bw.Write((uint)pt.Source.Shape.Length);
                    // GGML stores dims innermost-first
                    for (int d = pt.Source.Shape.Length - 1; d >= 0; d--)
                    {
                        bw.Write((ulong)pt.Source.Shape[d]);
                    }
                    bw.Write(pt.GgmlType);
                    bw.Write(pt.DataOffset);
                }

                bw.Flush();
                long pos = outFs.Position;
                long baseAligned = ((pos + Alignment - 1) / Alignment) * Alignment;
                WriteZeroPadding(outFs, (int)(baseAligned - pos));

                for (int i = 0; i < planned.Count; i++)
                {
                    ct.ThrowIfCancellationRequested();
                    GgufPlannedTensor pt = planned[i];

                    long targetFilePos = baseAligned + (long)pt.DataOffset;
                    if (outFs.Position < targetFilePos)
                    {
                        WriteZeroPadding(outFs, (int)(targetFilePos - outFs.Position));
                    }

                    byte[] raw = new byte[pt.Source.ByteLength];
                    inFs.Position = (long)(report.TensorDataBaseOffset + pt.Source.DataOffset);
                    inFs.ReadExactly(raw);

                    byte[] encoded = EncodeForGguf(raw, pt.Source.Dtype, pt.GgmlType);
                    if ((ulong)encoded.Length != pt.EncodedByteLength)
                    {
                        throw new InvalidOperationException(
                            $"Streaming GGUF byte-length mismatch on '{pt.Source.Name}': planned {pt.EncodedByteLength}, encoded {encoded.Length}.");
                    }
                    outFs.Write(encoded);

                    if (progress is not null && ((i + 1) % 50 == 0 || i + 1 == planned.Count))
                    {
                        progress.Report($"Streamed {i + 1:N0} / {planned.Count:N0} tensors to GGUF");
                    }
                }
            }

            File.Move(tmpPath, outPath, overwrite: true);
        }
        catch
        {
            try { if (File.Exists(tmpPath)) File.Delete(tmpPath); } catch { }
            throw;
        }

        return new GgufExportSummary
        {
            OutputPath = outPath,
            OutputFileBytes = new FileInfo(outPath).Length,
            ExportedTensors = planned.Count,
            QuantizedTensors = quantizedCount,
            ArchTag = archTag,
            EffectiveQuant = options.QuantType
        };
    }

    /// <summary>Optional external haven-diffusion / sd-cli detector for K-quant formats (Q4_K, Q5_K, Q6_K).</summary>
    public static string? TryLocateSdCli()
    {
        string? envPath = Environment.GetEnvironmentVariable("SD_CLI_PATH");
        if (!string.IsNullOrWhiteSpace(envPath) && File.Exists(envPath)) return envPath;

        string exeName = OperatingSystem.IsWindows() ? "sd-cli.exe" : "sd-cli";
        string home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
        foreach (string candidate in new[]
        {
            Path.Combine(home, "source", "haven-diffusion", "build", "bin", "Release", exeName),
            Path.Combine(home, "source", "haven-diffusion", "build", "bin", exeName),
            Path.Combine(home, "source", "haven-diffusion", exeName)
        })
        {
            if (File.Exists(candidate)) return candidate;
        }
        return null;
    }

    /// <summary>Invokes haven-diffusion's native `sd-cli -M convert` when present for K-quant formats.</summary>
    public static async Task<(int ExitCode, string Output)> ConvertWithExternalSdCliAsync(
        string sdCliPath,
        string inputPath,
        string outputPath,
        string quantType,
        CancellationToken ct = default)
    {
        var psi = new ProcessStartInfo
        {
            FileName = sdCliPath,
            Arguments = $"-M convert -m \"{inputPath}\" -o \"{outputPath}\" --type {quantType}",
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            UseShellExecute = false,
            CreateNoWindow = true
        };

        using var proc = Process.Start(psi) ?? throw new InvalidOperationException("Failed to start sd-cli.");
        string stdout = await proc.StandardOutput.ReadToEndAsync(ct).ConfigureAwait(false);
        string stderr = await proc.StandardError.ReadToEndAsync(ct).ConfigureAwait(false);
        await proc.WaitForExitAsync(ct).ConfigureAwait(false);
        return (proc.ExitCode, string.IsNullOrWhiteSpace(stderr) ? stdout : $"{stdout}\n{stderr}");
    }

    private static ulong ComputeGgufByteLength(long elementCount, uint targetGgmlType, ulong srcByteLength, string srcDtype)
    {
        if (elementCount <= 0) return srcByteLength;
        return targetGgmlType switch
        {
            0 => (ulong)elementCount * 4UL,
            1 or 30 => (ulong)elementCount * 2UL,
            8 => (ulong)((elementCount + ScalarMath.Q8BlockSize - 1) / ScalarMath.Q8BlockSize) * ScalarMath.Q8BlockBytes,
            _ => throw new NotSupportedException($"Unsupported GGUF tensor type id {targetGgmlType} (src {srcDtype}).")
        };
    }

    private static uint ResolveGgufTensorType(CheckpointTensorInfo t, GgufExportOptions options)
    {
        if (options.QuantType == GgufQuantType.Q8_0)
        {
            string lower = t.Name.ToLowerInvariant();
            bool isPrecisionSensitive = t.Shape.Length <= 1
                || t.Component == ComponentKind.Vae
                || lower.Contains("norm")
                || lower.EndsWith(".bias")
                || lower.Contains("conv_in")
                || lower.Contains("conv_out")
                || lower.Contains("img_in")
                || lower.Contains("x_embedder")
                || lower.Contains("patch_embed")
                || lower.Contains("time_embed")
                || lower.Contains("time_in")
                || lower.Contains("t_embedder")
                || lower.Contains("label_emb")
                || lower.Contains("y_embedder")
                || lower.Contains("token_emb")
                || lower.Contains("pos_emb")
                || lower.Contains("final_layer");

            if (options.KeepOneDimTensorsFloat && isPrecisionSensitive)
            {
                return (uint)GgufQuantType.F16;
            }
            if (t.ElementCount % ScalarMath.Q8BlockSize == 0 && t.Shape.Length >= 2)
            {
                return (uint)GgufQuantType.Q8_0;
            }
            return (uint)GgufQuantType.F16;
        }

        if (t.Component == ComponentKind.Vae && options.QuantType != GgufQuantType.F32)
        {
            return (uint)GgufQuantType.F16;
        }

        return (uint)options.QuantType;
    }

    private static byte[] EncodeForGguf(byte[] rawBytes, string srcDtype, uint targetGgmlType)
    {
        string? targetName = targetGgmlType switch
        {
            0 => "F32",
            1 => "F16",
            30 => "BF16",
            _ => null
        };

        if (targetName is not null && srcDtype.Equals(targetName, StringComparison.OrdinalIgnoreCase))
        {
            return rawBytes;
        }

        float[] f32 = ScalarMath.DecodeToFloat32(rawBytes, srcDtype);
        return targetGgmlType switch
        {
            0 => ScalarMath.EncodeFromFloat32(f32, "F32"),
            1 => ScalarMath.EncodeFromFloat32(f32, "F16"),
            30 => ScalarMath.EncodeFromFloat32(f32, "BF16"),
            8 => ScalarMath.QuantizeQ8_0(f32),
            _ => throw new NotSupportedException($"Unsupported GGUF tensor type id {targetGgmlType}.")
        };
    }

    private static string MapArchToGgufTag(DiffusionArch arch) => arch switch
    {
        DiffusionArch.Sd15 => "sd1",
        DiffusionArch.Sd21 => "sd2",
        DiffusionArch.Sdxl or DiffusionArch.PonyXl => "sdxl",
        DiffusionArch.Sd3 => "sd3",
        DiffusionArch.Flux1 or DiffusionArch.Flux2 => "flux",
        DiffusionArch.Wan => "wan",
        DiffusionArch.Ltx2 => "ltx",
        DiffusionArch.HavenDit => "haven_dit",
        DiffusionArch.HavenVae => "haven_vae",
        DiffusionArch.HavenTextEncoder => "haven_text",
        DiffusionArch.HavenBundle => "haven_bundle",
        _ => "haven_dit"
    };

    private static void WriteGgufString(BinaryWriter bw, string text)
    {
        byte[] bytes = Encoding.UTF8.GetBytes(text);
        bw.Write((ulong)bytes.Length);
        bw.Write(bytes);
    }

    private static void WriteZeroPadding(Stream s, int count)
    {
        if (count <= 0) return;
        Span<byte> zeros = count <= 64 ? stackalloc byte[count] : new byte[count];
        zeros.Clear();
        s.Write(zeros);
    }
}
