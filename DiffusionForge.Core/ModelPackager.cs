// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-DiffusionForge-Commercial

using System.Buffers.Binary;
using System.Text;
using System.Text.Json;

namespace DiffusionForge.Core;

/// <summary>Options for packaging a newly trained Clean-Room model into a single SafeTensors bundle (and optional GGUF).</summary>
public sealed record ModelPackageOptions
{
    public required string ProjectDirectory { get; init; }
    public required string OutputSafeTensorsPath { get; init; }
    public string? DitCheckpointPath { get; init; }
    public string? VaeCheckpointPath { get; init; }
    public string? TextEncoderCheckpointPath { get; init; }
    public ScalarPrecision BackbonePrecision { get; init; } = ScalarPrecision.Bf16;
    public bool KeepVaeAndTextFp32 { get; init; } = true;
    public string? OutputGgufPath { get; init; }
    public GgufQuantType GgufQuant { get; init; } = GgufQuantType.Q8_0;
}

/// <summary>Result summary from packaging a trained Clean-Room model.</summary>
public sealed record ModelPackageSummary
{
    public required string SafeTensorsPath { get; init; }
    public long SafeTensorsBytes { get; init; }
    public int WrittenTensors { get; init; }
    public bool IncludedDit { get; init; }
    public bool IncludedVae { get; init; }
    public bool IncludedTextEncoder { get; init; }
    public bool EmbeddedTokenizer { get; init; }
    public GgufExportSummary? GgufExport { get; init; }
}

/// <summary>
/// Streams a newly trained Diffusion Forge project (HavenDiT EMA + CleanRoomVAE + CleanRoomTextEncoder + Tokenizer)
/// into a single clean, portable SafeTensors model bundle with constant RAM, and optionally exports native GGUF v3.
/// </summary>
public static class ModelPackager
{
    private sealed record PlannedBundleTensor(
        string OutputName,
        string SourceFile,
        ulong SourceDataOffset,
        long SourceByteLength,
        string SourceDtype,
        string TargetDtype,
        long[] Shape,
        ulong OutStart,
        ulong OutEnd);

    public static ModelPackageSummary PackageProject(
        ModelPackageOptions options,
        IProgress<string>? progress = null,
        CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(options);
        string dir = FoundryPaths.ExpandPath(options.ProjectDirectory);
        string outDir = Path.Combine(dir, "out");
        var profile = DitBlueprint.LoadProject(dir);

        string ditPath = !string.IsNullOrWhiteSpace(options.DitCheckpointPath)
            ? FoundryPaths.ExpandPath(options.DitCheckpointPath)
            : FindNewest(outDir, "_ema.safetensors", exclude: "_text_ema.safetensors")
              ?? throw new FileNotFoundException($"No trained HavenDiT *_ema.safetensors found in {outDir}.");

        string? vaePath = !string.IsNullOrWhiteSpace(options.VaeCheckpointPath)
            ? FoundryPaths.ExpandPath(options.VaeCheckpointPath)
            : FindNewest(outDir, "_vae.safetensors");

        string? textPath = !string.IsNullOrWhiteSpace(options.TextEncoderCheckpointPath)
            ? FoundryPaths.ExpandPath(options.TextEncoderCheckpointPath)
            : FindNewest(outDir, "_text_ema.safetensors");

        string tokPath = Path.Combine(outDir, "tokenizer.json");
        string cfgPath = Path.Combine(dir, "dit_config.json");

        var sources = new List<(string Prefix, string FilePath, bool KeepFp32)>
        {
            ("dit.", ditPath, false)
        };
        if (vaePath is not null && File.Exists(vaePath)) sources.Add(("vae.", vaePath, options.KeepVaeAndTextFp32));
        if (textPath is not null && File.Exists(textPath)) sources.Add(("text_encoder.", textPath, options.KeepVaeAndTextFp32));

        // Pass 1: build SafeTensors header layout with zero payload RAM
        var planned = new List<PlannedBundleTensor>();
        var headerObj = new Dictionary<string, object>();
        var meta = new Dictionary<string, string>
        {
            ["modelspec.title"] = profile.ModelName,
            ["modelspec.architecture"] = vaePath is not null ? "haven_bundle" : "haven_dit_rf",
            ["modelspec.prediction_type"] = "flow_matching",
            ["diffusion.source_architecture"] = vaePath is not null ? "HavenBundle" : "HavenDit",
            ["diffusion_forge.mode"] = profile.Mode.ToString(),
            ["diffusion_forge.preset"] = profile.Preset.ToString()
        };

        if (File.Exists(cfgPath)) meta["haven_bundle.config_json"] = File.ReadAllText(cfgPath);
        bool embeddedTok = false;
        if (File.Exists(tokPath))
        {
            meta["haven_bundle.tokenizer_json"] = File.ReadAllText(tokPath);
            embeddedTok = true;
        }

        ulong cursor = 0;
        foreach (var (prefix, filePath, keepFp32) in sources)
        {
            var rep = CheckpointInspector.Inspect(filePath);
            if (rep.Format != ContainerFormat.SafeTensors)
                throw new NotSupportedException($"Expected SafeTensors component file: {filePath}");

            // Preserve calibrated Clean-Room component configs & scaling_factor inside the portable bundle
            if (prefix == "dit." && rep.Metadata.TryGetValue("haven_dit.config_json", out string? ditCfgJson))
            {
                meta["haven_dit.config_json"] = ditCfgJson;
            }
            if (prefix == "text_encoder." && rep.Metadata.TryGetValue("haven_text.config_json", out string? txtCfgJson))
            {
                meta["haven_text.config_json"] = txtCfgJson;
            }
            if (prefix == "vae." && rep.Metadata.TryGetValue("haven_vae.config_json", out string? vaeCfgJson))
            {
                meta["haven_vae.config_json"] = vaeCfgJson;
                try
                {
                    using var vdoc = JsonDocument.Parse(vaeCfgJson);
                    if (vdoc.RootElement.TryGetProperty("scaling_factor", out var sf))
                    {
                        meta["haven_vae.scaling_factor"] = sf.GetRawText();
                    }
                }
                catch { }
            }

            foreach (var t in rep.Tensors)
            {
                ct.ThrowIfCancellationRequested();
                string targetDtype = ResolveTargetDtype(t.Dtype, keepFp32, options.BackbonePrecision);
                long elemBytes = ScalarMath.GetScalarByteSize(targetDtype);
                ulong outLen = (ulong)(t.ElementCount * elemBytes);
                ulong start = cursor;
                ulong end = start + outLen;
                cursor = end;

                string outName = t.Name.StartsWith(prefix, StringComparison.Ordinal) ? t.Name : prefix + t.Name;
                planned.Add(new PlannedBundleTensor(
                    outName, filePath, rep.TensorDataBaseOffset + t.DataOffset, t.ByteLength,
                    t.Dtype, targetDtype, t.Shape, start, end));

                headerObj[outName] = new
                {
                    dtype = targetDtype,
                    shape = t.Shape,
                    data_offsets = new[] { start, end }
                };
            }
        }

        headerObj["__metadata__"] = meta;
        byte[] headerBytes = Encoding.UTF8.GetBytes(JsonSerializer.Serialize(headerObj));
        byte[] lenPrefix = new byte[8];
        BinaryPrimitives.WriteUInt64LittleEndian(lenPrefix, (ulong)headerBytes.Length);

        // Pass 2: stream 1 tensor at a time directly to output file
        string outStPath = FoundryPaths.ExpandPath(options.OutputSafeTensorsPath);
        string? parentDir = Path.GetDirectoryName(outStPath);
        if (!string.IsNullOrEmpty(parentDir)) Directory.CreateDirectory(parentDir);

        string tmpPath = $"{outStPath}.tmp.{Guid.NewGuid():N}";
        try
        {
            var openStreams = new Dictionary<string, FileStream>(StringComparer.OrdinalIgnoreCase);
            try
            {
                using var outFs = new FileStream(tmpPath, FileMode.Create, FileAccess.Write, FileShare.None, 1024 * 1024);
                outFs.Write(lenPrefix);
                outFs.Write(headerBytes);

                for (int i = 0; i < planned.Count; i++)
                {
                    ct.ThrowIfCancellationRequested();
                    var pt = planned[i];
                    if (!openStreams.TryGetValue(pt.SourceFile, out var inFs))
                    {
                        inFs = new FileStream(pt.SourceFile, FileMode.Open, FileAccess.Read, FileShare.ReadWrite, 1024 * 1024);
                        openStreams[pt.SourceFile] = inFs;
                    }

                    byte[] raw = new byte[pt.SourceByteLength];
                    inFs.Position = (long)pt.SourceDataOffset;
                    inFs.ReadExactly(raw);

                    byte[] outBytes = pt.SourceDtype.Equals(pt.TargetDtype, StringComparison.OrdinalIgnoreCase)
                        ? raw
                        : ScalarMath.EncodeFromFloat32(ScalarMath.DecodeToFloat32(raw, pt.SourceDtype), pt.TargetDtype);

                    outFs.Write(outBytes);
                    if ((i + 1) % 100 == 0 || i + 1 == planned.Count)
                    {
                        progress?.Report($"[Package] Streamed {i + 1:N0}/{planned.Count:N0} tensors...");
                    }
                }
            }
            finally
            {
                foreach (var fs in openStreams.Values) fs.Dispose();
            }

            File.Move(tmpPath, outStPath, overwrite: true);
        }
        catch
        {
            try { if (File.Exists(tmpPath)) File.Delete(tmpPath); } catch { }
            throw;
        }

        GgufExportSummary? ggufSummary = null;
        if (!string.IsNullOrWhiteSpace(options.OutputGgufPath))
        {
            progress?.Report($"[Package] Exporting native GGUF ({options.GgufQuant})...");
            ggufSummary = GgufDiffusionExporter.Export(new GgufExportOptions
            {
                InputSafeTensorsPath = outStPath,
                OutputGgufPath = options.OutputGgufPath,
                QuantType = options.GgufQuant,
                KeepOneDimTensorsFloat = true,
                ModelName = profile.ModelName
            }, progress, ct);
        }

        return new ModelPackageSummary
        {
            SafeTensorsPath = outStPath,
            SafeTensorsBytes = new FileInfo(outStPath).Length,
            WrittenTensors = planned.Count,
            IncludedDit = true,
            IncludedVae = vaePath is not null,
            IncludedTextEncoder = textPath is not null,
            EmbeddedTokenizer = embeddedTok,
            GgufExport = ggufSummary
        };
    }

    private static string ResolveTargetDtype(string srcDtype, bool keepFp32, ScalarPrecision target)
    {
        if (keepFp32) return "F32";
        return target switch
        {
            ScalarPrecision.Preserve => srcDtype.ToUpperInvariant(),
            ScalarPrecision.Fp32 => "F32",
            ScalarPrecision.Fp16 => "F16",
            _ => "BF16"
        };
    }

    private static string? FindNewest(string dir, string suffix, string? exclude = null)
    {
        if (!Directory.Exists(dir)) return null;
        return Directory.EnumerateFiles(dir, $"*{suffix}", SearchOption.AllDirectories)
            .Where(f => exclude is null || !f.EndsWith(exclude, StringComparison.OrdinalIgnoreCase))
            .OrderByDescending(File.GetLastWriteTimeUtc)
            .FirstOrDefault();
    }
}
