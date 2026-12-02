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
        byte[] EncodedBytes,
        ulong DataOffset);

    /// <summary>Converts a SafeTensors diffusion checkpoint directly into a native GGUF v3 binary file.</summary>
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

        var planned = new List<GgufPlannedTensor>(selected.Count);
        int quantizedCount = 0;

        using (var inFs = new FileStream(inPath, FileMode.Open, FileAccess.Read, FileShare.ReadWrite))
        {
            ulong cursor = 0;
            for (int i = 0; i < selected.Count; i++)
            {
                ct.ThrowIfCancellationRequested();
                CheckpointTensorInfo t = selected[i];

                byte[] raw = new byte[t.ByteLength];
                inFs.Position = (long)(report.TensorDataBaseOffset + t.DataOffset);
                inFs.ReadExactly(raw);

                uint targetType = ResolveGgufTensorType(t, options);
                byte[] encoded = EncodeForGguf(raw, t.Dtype, targetType);
                if (targetType == (uint)GgufQuantType.Q8_0)
                {
                    quantizedCount++;
                }

                ulong alignedOffset = ((cursor + Alignment - 1) / Alignment) * Alignment;
                planned.Add(new GgufPlannedTensor(t, targetType, encoded, alignedOffset));
                cursor = alignedOffset + (ulong)encoded.Length;

                if (progress is not null && ((i + 1) % 50 == 0 || i + 1 == selected.Count))
                {
                    progress.Report($"Encoded {i + 1:N0} / {selected.Count:N0} tensors for GGUF");
                }
            }
        }

        string? outDir = Path.GetDirectoryName(outPath);
        if (!string.IsNullOrEmpty(outDir)) Directory.CreateDirectory(outDir);

        string tmpPath = $"{outPath}.tmp.{Guid.NewGuid():N}";
        try
        {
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

                foreach (var pt in planned)
                {
                    ct.ThrowIfCancellationRequested();
                    long targetFilePos = baseAligned + (long)pt.DataOffset;
                    if (outFs.Position < targetFilePos)
                    {
                        WriteZeroPadding(outFs, (int)(targetFilePos - outFs.Position));
                    }
                    outFs.Write(pt.EncodedBytes);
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
        foreach (string candidate in new[]
        {
            @"C:\Users\admin\source\haven-diffusion\build\bin\Release\sd-cli.exe",
            @"C:\Users\admin\source\haven-diffusion\build\bin\sd-cli.exe",
            @"C:\Users\admin\source\haven-diffusion\sd-cli.exe"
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

    private static uint ResolveGgufTensorType(CheckpointTensorInfo t, GgufExportOptions options)
    {
        if (options.QuantType == GgufQuantType.Q8_0)
        {
            bool is1DOrNorm = t.Shape.Length <= 1
                || t.Component == ComponentKind.Vae
                || t.Name.Contains("norm", StringComparison.OrdinalIgnoreCase)
                || t.Name.EndsWith(".bias", StringComparison.OrdinalIgnoreCase);

            if (options.KeepOneDimTensorsFloat && is1DOrNorm)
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
        _ => "sdxl"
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
