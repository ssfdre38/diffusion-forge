// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-DiffusionForge-Commercial

using System.Buffers.Binary;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace DiffusionForge.Core;

/// <summary>
/// Fast binary header parser for SafeTensors and GGUF v2/v3 diffusion checkpoints.
/// Classifies architecture, backbone/VAE/text-encoder/EMA components, block groups, and precision health.
/// </summary>
public static partial class CheckpointInspector
{
    private const uint GgufMagic = 0x46554747; // "GGUF" LE

    [GeneratedRegex(@"(?:input_blocks|down_blocks|output_blocks|up_blocks|double_blocks|single_blocks|joint_blocks|blocks)\.(\d+)", RegexOptions.IgnoreCase)]
    private static partial Regex BlockIndexRegex();

    /// <summary>Auto-detects container format (SafeTensors vs GGUF) and parses tensor metadata without loading payloads.</summary>
    public static CheckpointInspectionReport Inspect(string filePath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(filePath);
        string fullPath = Path.GetFullPath(filePath);
        if (!File.Exists(fullPath))
        {
            throw new FileNotFoundException($"Checkpoint file not found: {fullPath}");
        }

        var fi = new FileInfo(fullPath);
        if (fi.Length < 12)
        {
            throw new InvalidDataException($"File is too small to be a valid SafeTensors or GGUF checkpoint: {fi.Length} bytes.");
        }

        using var fs = new FileStream(fullPath, FileMode.Open, FileAccess.Read, FileShare.ReadWrite);
        Span<byte> prefix = stackalloc byte[8];
        fs.ReadExactly(prefix);
        uint magic = BinaryPrimitives.ReadUInt32LittleEndian(prefix.Slice(0, 4));

        fs.Position = 0;
        if (magic == GgufMagic)
        {
            return InspectGgufStream(fullPath, fi.Length, fs);
        }

        return InspectSafeTensorsStream(fullPath, fi.Length, fs);
    }

    /// <summary>Parses a SafeTensors header and classifies diffusion checkpoint components and architecture.</summary>
    private static CheckpointInspectionReport InspectSafeTensorsStream(string fullPath, long fileSize, Stream fs)
    {
        Span<byte> lenBuf = stackalloc byte[8];
        fs.ReadExactly(lenBuf);
        ulong headerLen = BinaryPrimitives.ReadUInt64LittleEndian(lenBuf);

        if (headerLen == 0 || headerLen > 256UL * 1024 * 1024 || 8UL + headerLen > (ulong)fileSize)
        {
            throw new InvalidDataException($"Invalid SafeTensors header length: {headerLen} bytes (file size: {fileSize}).");
        }

        byte[] hdrBytes = new byte[headerLen];
        fs.ReadExactly(hdrBytes);

        using var doc = JsonDocument.Parse(hdrBytes);
        var metadata = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        var tensors = new List<CheckpointTensorInfo>();
        var dtypeCounts = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);

        long totalParams = 0;
        long totalBytes = 0;
        long emaBytes = 0;
        bool hasEma = false;

        foreach (var prop in doc.RootElement.EnumerateObject())
        {
            if (prop.Name == "__metadata__")
            {
                if (prop.Value.ValueKind == JsonValueKind.Object)
                {
                    foreach (var metaProp in prop.Value.EnumerateObject())
                    {
                        metadata[metaProp.Name] = metaProp.Value.ValueKind == JsonValueKind.String
                            ? metaProp.Value.GetString() ?? string.Empty
                            : metaProp.Value.GetRawText();
                    }
                }
                continue;
            }

            if (prop.Value.ValueKind != JsonValueKind.Object) continue;

            string dtype = prop.Value.TryGetProperty("dtype", out var dtEl) ? dtEl.GetString() ?? "F32" : "F32";
            long[] shape = Array.Empty<long>();
            if (prop.Value.TryGetProperty("shape", out var shapeEl) && shapeEl.ValueKind == JsonValueKind.Array)
            {
                shape = new long[shapeEl.GetArrayLength()];
                int idx = 0;
                foreach (var dim in shapeEl.EnumerateArray())
                {
                    shape[idx++] = dim.GetInt64();
                }
            }

            ulong dataStart = 0;
            long byteLen = 0;
            if (prop.Value.TryGetProperty("data_offsets", out var offEl) && offEl.ValueKind == JsonValueKind.Array && offEl.GetArrayLength() >= 2)
            {
                dataStart = offEl[0].GetUInt64();
                ulong dataEnd = offEl[1].GetUInt64();
                byteLen = dataEnd >= dataStart ? (long)(dataEnd - dataStart) : 0;
            }

            ComponentKind comp = ClassifyComponent(prop.Name);
            (BackboneBlockGroup blockGroup, int blockIndex) = ClassifyBlock(prop.Name, comp);

            var tInfo = new CheckpointTensorInfo
            {
                Name = prop.Name,
                Dtype = dtype,
                Shape = shape,
                ByteLength = byteLen,
                DataOffset = dataStart,
                Component = comp,
                BlockGroup = blockGroup,
                BlockIndex = blockIndex
            };

            tensors.Add(tInfo);
            totalParams += tInfo.ElementCount;
            totalBytes += byteLen;
            if (comp == ComponentKind.Ema)
            {
                hasEma = true;
                emaBytes += byteLen;
            }
            dtypeCounts[dtype] = dtypeCounts.GetValueOrDefault(dtype) + 1;
        }

        return FinalizeReport(
            fullPath,
            fileSize,
            ContainerFormat.SafeTensors,
            1,
            headerLen,
            8UL + headerLen,
            metadata,
            dtypeCounts,
            tensors,
            totalParams,
            totalBytes,
            emaBytes,
            hasEma);
    }

    /// <summary>Parses a GGUF v2/v3 header and classifies diffusion checkpoint tensors.</summary>
    private static CheckpointInspectionReport InspectGgufStream(string fullPath, long fileSize, Stream fs)
    {
        using var br = new BinaryReader(fs, Encoding.UTF8, leaveOpen: true);
        uint magic = br.ReadUInt32();
        if (magic != GgufMagic) throw new InvalidDataException("Not a GGUF file.");

        int version = br.ReadInt32();
        if (version is < 2 or > 3)
        {
            throw new InvalidDataException($"Unsupported GGUF version {version}.");
        }

        ulong tensorCount = br.ReadUInt64();
        ulong kvCount = br.ReadUInt64();

        var metadata = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        for (ulong i = 0; i < kvCount; i++)
        {
            string key = ReadGgufString(br);
            uint valType = br.ReadUInt32();
            string strVal = ReadGgufValueAsString(br, valType);
            metadata[key] = strVal;
        }

        var rawTensors = new List<(string Name, long[] Shape, uint GgmlType, ulong Offset)>();
        var dtypeCounts = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);

        for (ulong i = 0; i < tensorCount; i++)
        {
            string name = ReadGgufString(br);
            uint nDims = br.ReadUInt32();
            // GGML stores dimensions innermost-first; reverse to canonical row-major shape.
            long[] dims = new long[nDims];
            for (int d = (int)nDims - 1; d >= 0; d--)
            {
                dims[d] = (long)br.ReadUInt64();
            }
            uint ggmlType = br.ReadUInt32();
            ulong offset = br.ReadUInt64();
            rawTensors.Add((name, dims, ggmlType, offset));
        }

        ulong alignment = 32;
        if (metadata.TryGetValue("general.alignment", out string? alignStr) && ulong.TryParse(alignStr, out ulong parsedAlign) && parsedAlign > 0)
        {
            alignment = parsedAlign;
        }

        ulong headerEnd = (ulong)fs.Position;
        ulong baseOffset = ((headerEnd + alignment - 1) / alignment) * alignment;

        var tensors = new List<CheckpointTensorInfo>(rawTensors.Count);
        long totalParams = 0;
        long totalBytes = 0;
        long emaBytes = 0;
        bool hasEma = false;

        foreach (var rt in rawTensors)
        {
            string dtype = MapGgmlTypeName(rt.GgmlType);
            long elemCount = 1;
            foreach (long dim in rt.Shape) elemCount *= Math.Max(1, dim);
            if (rt.Shape.Length == 0) elemCount = 0;

            long byteLen = EstimateGgmlByteLength(rt.GgmlType, elemCount);
            ComponentKind comp = ClassifyComponent(rt.Name);
            (BackboneBlockGroup blockGroup, int blockIndex) = ClassifyBlock(rt.Name, comp);

            var tInfo = new CheckpointTensorInfo
            {
                Name = rt.Name,
                Dtype = dtype,
                Shape = rt.Shape,
                ByteLength = byteLen,
                DataOffset = rt.Offset,
                Component = comp,
                BlockGroup = blockGroup,
                BlockIndex = blockIndex
            };
            tensors.Add(tInfo);
            totalParams += elemCount;
            totalBytes += byteLen;
            if (comp == ComponentKind.Ema)
            {
                hasEma = true;
                emaBytes += byteLen;
            }
            dtypeCounts[dtype] = dtypeCounts.GetValueOrDefault(dtype) + 1;
        }

        return FinalizeReport(
            fullPath,
            fileSize,
            ContainerFormat.Gguf,
            version,
            headerEnd,
            baseOffset,
            metadata,
            dtypeCounts,
            tensors,
            totalParams,
            totalBytes,
            emaBytes,
            hasEma);
    }

    private static CheckpointInspectionReport FinalizeReport(
        string fullPath,
        long fileSize,
        ContainerFormat format,
        int version,
        ulong headerBytes,
        ulong baseOffset,
        Dictionary<string, string> metadata,
        Dictionary<string, int> dtypeCounts,
        List<CheckpointTensorInfo> tensors,
        long totalParams,
        long totalBytes,
        long emaBytes,
        bool hasEma)
    {
        DiffusionArch arch = DetectArchitecture(tensors, metadata);
        PredictionType pred = DetectPredictionType(metadata, arch);

        var compGroups = tensors
            .GroupBy(t => t.Component)
            .OrderBy(g => g.Key)
            .Select(g =>
            {
                string primaryDt = g.GroupBy(x => x.Dtype).OrderByDescending(dg => dg.Count()).First().Key;
                return new ComponentSummary(
                    g.Key,
                    g.Count(),
                    g.Sum(x => x.ElementCount),
                    g.Sum(x => x.ByteLength),
                    primaryDt);
            })
            .ToList();

        bool hasVae = tensors.Any(t => t.Component == ComponentKind.Vae);
        bool hasTe = tensors.Any(t => t.Component == ComponentKind.TextEncoder);
        bool hasBackbone = tensors.Any(t => t.Component == ComponentKind.Backbone);

        var warnings = new List<string>();
        if (hasEma)
        {
            warnings.Add($"Contains EMA weights ({FormatBytes(emaBytes)}) — stripping EMA saves disk/RAM without affecting inference.");
        }
        if (hasBackbone && !hasVae && arch is DiffusionArch.Sd15 or DiffusionArch.Sdxl or DiffusionArch.PonyXl)
        {
            warnings.Add("Backbone-only weights without an embedded VAE — pair or swap a VAE before exporting an all-in-one checkpoint.");
        }
        if (dtypeCounts.ContainsKey("F32") && totalBytes > 4_000_000_000L)
        {
            warnings.Add("Large FP32 tensors present — casting backbone to BF16/FP16 while keeping VAE FP32 cuts size ~50%.");
        }
        if (tensors.Any(t => t.Name.Contains(".lora_down.", StringComparison.Ordinal) || t.Name.Contains(".lora_A.", StringComparison.Ordinal)))
        {
            warnings.Add("File appears to be a LoRA adapter rather than a full diffusion checkpoint — use Bake LoRA instead.");
        }

        return new CheckpointInspectionReport
        {
            FilePath = fullPath,
            FileSizeBytes = fileSize,
            Format = format,
            FormatVersion = version,
            DetectedArchitecture = arch,
            DetectedPrediction = pred,
            HeaderBytes = headerBytes,
            TensorDataBaseOffset = baseOffset,
            TensorCount = tensors.Count,
            TotalParameters = totalParams,
            TotalTensorBytes = totalBytes,
            EmaBytes = emaBytes,
            HasVae = hasVae,
            HasTextEncoder = hasTe,
            HasBackbone = hasBackbone,
            HasEmaWeights = hasEma,
            Metadata = metadata,
            DtypeCounts = dtypeCounts,
            ComponentBreakdown = compGroups,
            Warnings = warnings,
            Tensors = tensors
        };
    }

    /// <summary>Classifies which diffusion subsystem owns a given tensor name.</summary>
    public static ComponentKind ClassifyComponent(string name)
    {
        if (name.StartsWith("model_ema.", StringComparison.OrdinalIgnoreCase) ||
            name.StartsWith("ema.", StringComparison.OrdinalIgnoreCase))
        {
            return ComponentKind.Ema;
        }

        if (name.StartsWith("first_stage_model.", StringComparison.OrdinalIgnoreCase) ||
            name.StartsWith("vae.", StringComparison.OrdinalIgnoreCase) ||
            name.StartsWith("encoder.", StringComparison.OrdinalIgnoreCase) ||
            name.StartsWith("decoder.", StringComparison.OrdinalIgnoreCase) ||
            name.StartsWith("quant_conv.", StringComparison.OrdinalIgnoreCase) ||
            name.StartsWith("post_quant_conv.", StringComparison.OrdinalIgnoreCase) ||
            name.Contains(".vae.", StringComparison.OrdinalIgnoreCase))
        {
            return ComponentKind.Vae;
        }

        if (name.StartsWith("cond_stage_model.", StringComparison.OrdinalIgnoreCase) ||
            name.StartsWith("conditioner.", StringComparison.OrdinalIgnoreCase) ||
            name.StartsWith("text_encoders.", StringComparison.OrdinalIgnoreCase) ||
            name.StartsWith("text_encoder.", StringComparison.OrdinalIgnoreCase) ||
            name.StartsWith("text_model.", StringComparison.OrdinalIgnoreCase) ||
            name.StartsWith("token_emb.", StringComparison.OrdinalIgnoreCase) ||
            name.StartsWith("pos_emb.", StringComparison.OrdinalIgnoreCase) ||
            name.StartsWith("clip_l.", StringComparison.OrdinalIgnoreCase) ||
            name.StartsWith("clip_g.", StringComparison.OrdinalIgnoreCase) ||
            name.StartsWith("t5xxl.", StringComparison.OrdinalIgnoreCase))
        {
            return ComponentKind.TextEncoder;
        }

        if (name.StartsWith("dit.", StringComparison.OrdinalIgnoreCase) ||
            name.StartsWith("model.diffusion_model.", StringComparison.OrdinalIgnoreCase) ||
            name.StartsWith("diffusion_model.", StringComparison.OrdinalIgnoreCase) ||
            name.StartsWith("unet.", StringComparison.OrdinalIgnoreCase) ||
            name.StartsWith("double_blocks.", StringComparison.OrdinalIgnoreCase) ||
            name.StartsWith("single_blocks.", StringComparison.OrdinalIgnoreCase) ||
            name.StartsWith("joint_blocks.", StringComparison.OrdinalIgnoreCase) ||
            name.StartsWith("down_blocks.", StringComparison.OrdinalIgnoreCase) ||
            name.StartsWith("mid_block.", StringComparison.OrdinalIgnoreCase) ||
            name.StartsWith("up_blocks.", StringComparison.OrdinalIgnoreCase) ||
            name.StartsWith("input_blocks.", StringComparison.OrdinalIgnoreCase) ||
            name.StartsWith("middle_block.", StringComparison.OrdinalIgnoreCase) ||
            name.StartsWith("output_blocks.", StringComparison.OrdinalIgnoreCase) ||
            name.StartsWith("blocks.", StringComparison.OrdinalIgnoreCase) ||
            name.StartsWith("conv_in.", StringComparison.OrdinalIgnoreCase) ||
            name.StartsWith("conv_out.", StringComparison.OrdinalIgnoreCase) ||
            name.StartsWith("time_embed.", StringComparison.OrdinalIgnoreCase) ||
            name.StartsWith("patch_embed.", StringComparison.OrdinalIgnoreCase) ||
            name.StartsWith("t_embedder.", StringComparison.OrdinalIgnoreCase) ||
            name.StartsWith("text_proj.", StringComparison.OrdinalIgnoreCase) ||
            name.StartsWith("final_layer.", StringComparison.OrdinalIgnoreCase))
        {
            return ComponentKind.Backbone;
        }

        if (name.Contains("embedder", StringComparison.OrdinalIgnoreCase) ||
            name.Contains("label_emb", StringComparison.OrdinalIgnoreCase))
        {
            return ComponentKind.Conditioner;
        }

        return ComponentKind.Other;
    }

    /// <summary>Extracts UNet / DiT spatial or transformer block grouping for block-weighted merges.</summary>
    public static (BackboneBlockGroup Group, int Index) ClassifyBlock(string name, ComponentKind comp)
    {
        if (comp != ComponentKind.Backbone)
        {
            return (BackboneBlockGroup.NonBackbone, -1);
        }

        int blockIdx = -1;
        var match = BlockIndexRegex().Match(name);
        if (match.Success && int.TryParse(match.Groups[1].Value, out int parsed))
        {
            blockIdx = parsed;
        }

        if (name.Contains("double_blocks.", StringComparison.OrdinalIgnoreCase) ||
            name.Contains("joint_blocks.", StringComparison.OrdinalIgnoreCase))
        {
            return (BackboneBlockGroup.JointOrDouble, blockIdx);
        }
        if (name.Contains("single_blocks.", StringComparison.OrdinalIgnoreCase))
        {
            return (BackboneBlockGroup.Single, blockIdx);
        }
        if (name.Contains("middle_block.", StringComparison.OrdinalIgnoreCase) ||
            name.Contains("mid_block.", StringComparison.OrdinalIgnoreCase))
        {
            return (BackboneBlockGroup.Middle, blockIdx);
        }
        if (name.Contains("output_blocks.", StringComparison.OrdinalIgnoreCase) ||
            name.Contains("up_blocks.", StringComparison.OrdinalIgnoreCase) ||
            name.Contains("conv_out.", StringComparison.OrdinalIgnoreCase))
        {
            return (BackboneBlockGroup.Output, blockIdx);
        }
        if (name.Contains("input_blocks.", StringComparison.OrdinalIgnoreCase) ||
            name.Contains("down_blocks.", StringComparison.OrdinalIgnoreCase) ||
            name.Contains("conv_in.", StringComparison.OrdinalIgnoreCase) ||
            name.Contains("time_embed.", StringComparison.OrdinalIgnoreCase))
        {
            return (BackboneBlockGroup.Input, blockIdx);
        }

        return (BackboneBlockGroup.Middle, blockIdx);
    }

    /// <summary>Infers diffusion architecture from tensor key hierarchy, shapes, and embedded metadata.</summary>
    public static DiffusionArch DetectArchitecture(
        IReadOnlyList<CheckpointTensorInfo> tensors,
        IReadOnlyDictionary<string, string> metadata)
    {
        if (metadata.TryGetValue("diffusion.source_architecture", out string? explicitArch) &&
            Enum.TryParse<DiffusionArch>(explicitArch, ignoreCase: true, out var parsedArch) &&
            parsedArch != DiffusionArch.Unknown)
        {
            return parsedArch;
        }

        if (metadata.TryGetValue("general.architecture", out string? genArch))
        {
            DiffusionArch mapped = genArch.ToLowerInvariant() switch
            {
                "flux" or "flux1" => DiffusionArch.Flux1,
                "flux2" => DiffusionArch.Flux2,
                "sdxl" => DiffusionArch.Sdxl,
                "ponyxl" => DiffusionArch.PonyXl,
                "sd3" => DiffusionArch.Sd3,
                "sd1" or "sd15" => DiffusionArch.Sd15,
                "sd2" or "sd21" => DiffusionArch.Sd21,
                "wan" => DiffusionArch.Wan,
                "ltx" or "ltx2" => DiffusionArch.Ltx2,
                "haven_dit" or "haven_dit_rf" or "havendit" => DiffusionArch.HavenDit,
                "haven_vae" or "havenvae" => DiffusionArch.HavenVae,
                "haven_text" or "haventextencoder" => DiffusionArch.HavenTextEncoder,
                "haven_bundle" or "havenbundle" => DiffusionArch.HavenBundle,
                _ => DiffusionArch.Unknown
            };
            if (mapped != DiffusionArch.Unknown) return mapped;
        }

        if (metadata.TryGetValue("modelspec.architecture", out string? specArch))
        {
            if (specArch.Contains("haven_bundle", StringComparison.OrdinalIgnoreCase)) return DiffusionArch.HavenBundle;
            if (specArch.Contains("haven_dit", StringComparison.OrdinalIgnoreCase)) return DiffusionArch.HavenDit;
            if (specArch.Contains("haven_vae", StringComparison.OrdinalIgnoreCase)) return DiffusionArch.HavenVae;
            if (specArch.Contains("haven_text", StringComparison.OrdinalIgnoreCase)) return DiffusionArch.HavenTextEncoder;
            if (specArch.Contains("flux", StringComparison.OrdinalIgnoreCase)) return DiffusionArch.Flux1;
            if (specArch.Contains("sd3", StringComparison.OrdinalIgnoreCase)) return DiffusionArch.Sd3;
            if (specArch.Contains("sdxl", StringComparison.OrdinalIgnoreCase)) return DiffusionArch.Sdxl;
        }

        bool hasDit = tensors.Any(t => t.Name.Contains("patch_embed.", StringComparison.OrdinalIgnoreCase)) &&
                      tensors.Any(t => t.Name.Contains("final_layer.", StringComparison.OrdinalIgnoreCase));
        bool hasCleanVae = tensors.Any(t => t.Name.Contains("vae.", StringComparison.OrdinalIgnoreCase) || t.Name.StartsWith("encoder.", StringComparison.OrdinalIgnoreCase));
        if (hasDit && hasCleanVae) return DiffusionArch.HavenBundle;
        if (hasDit) return DiffusionArch.HavenDit;
        if (hasCleanVae && tensors.Any(t => t.Name.Contains("quant_conv.", StringComparison.OrdinalIgnoreCase))) return DiffusionArch.HavenVae;

        bool hasDoubleBlocks = tensors.Any(t => t.Name.Contains("double_blocks.", StringComparison.OrdinalIgnoreCase));
        bool hasSingleBlocks = tensors.Any(t => t.Name.Contains("single_blocks.", StringComparison.OrdinalIgnoreCase));
        if (hasDoubleBlocks || hasSingleBlocks) return DiffusionArch.Flux1;

        if (tensors.Any(t => t.Name.Contains("joint_blocks.", StringComparison.OrdinalIgnoreCase))) return DiffusionArch.Sd3;

        if (tensors.Any(t => t.Name.Contains("text_embedding.", StringComparison.OrdinalIgnoreCase) &&
                             t.Name.Contains("blocks.", StringComparison.OrdinalIgnoreCase)))
        {
            return DiffusionArch.Wan;
        }

        if (tensors.Any(t => t.Name.Contains("conditioner.embedders.1.", StringComparison.OrdinalIgnoreCase) ||
                             t.Name.Contains("label_emb.0.0.weight", StringComparison.OrdinalIgnoreCase)))
        {
            if (metadata.TryGetValue("modelspec.title", out string? title) && title.Contains("pony", StringComparison.OrdinalIgnoreCase))
            {
                return DiffusionArch.PonyXl;
            }
            return DiffusionArch.Sdxl;
        }

        var crossAttnK = tensors.FirstOrDefault(t => t.Name.EndsWith("attn2.to_k.weight", StringComparison.OrdinalIgnoreCase) && t.Shape.Length == 2);
        if (crossAttnK is not null)
        {
            long dim = crossAttnK.Shape[1];
            if (dim == 2048) return DiffusionArch.Sdxl;
            if (dim == 1024) return DiffusionArch.Sd21;
            if (dim == 768) return DiffusionArch.Sd15;
        }

        if (tensors.Any(t => t.Name.Contains("cond_stage_model.transformer.", StringComparison.OrdinalIgnoreCase) ||
                             t.Name.Contains("down_blocks.", StringComparison.OrdinalIgnoreCase)))
        {
            return DiffusionArch.Sd15;
        }

        return DiffusionArch.Unknown;
    }

    private static PredictionType DetectPredictionType(IReadOnlyDictionary<string, string> metadata, DiffusionArch arch)
    {
        if (metadata.TryGetValue("ss_prediction_type", out string? pred) ||
            metadata.TryGetValue("modelspec.prediction_type", out pred))
        {
            if (pred.Contains("v_pred", StringComparison.OrdinalIgnoreCase) || pred.Contains("v-pred", StringComparison.OrdinalIgnoreCase))
                return PredictionType.VPrediction;
            if (pred.Contains("flow", StringComparison.OrdinalIgnoreCase))
                return PredictionType.FlowMatching;
            if (pred.Contains("eps", StringComparison.OrdinalIgnoreCase))
                return PredictionType.Epsilon;
        }

        return arch is DiffusionArch.Flux1 or DiffusionArch.Flux2 or DiffusionArch.Sd3 or DiffusionArch.Wan or DiffusionArch.Ltx2 or DiffusionArch.HavenDit or DiffusionArch.HavenBundle
            ? PredictionType.FlowMatching
            : PredictionType.Epsilon;
    }

    private static string ReadGgufString(BinaryReader br)
    {
        ulong len = br.ReadUInt64();
        if (len > 1024 * 1024) throw new InvalidDataException($"GGUF string too large: {len}");
        byte[] bytes = br.ReadBytes((int)len);
        return Encoding.UTF8.GetString(bytes);
    }

    private static string ReadGgufValueAsString(BinaryReader br, uint valType) => valType switch
    {
        0 => br.ReadByte().ToString(),
        1 => br.ReadSByte().ToString(),
        2 => br.ReadUInt16().ToString(),
        3 => br.ReadInt16().ToString(),
        4 => br.ReadUInt32().ToString(),
        5 => br.ReadInt32().ToString(),
        6 => br.ReadSingle().ToString("G9"),
        7 => (br.ReadByte() != 0).ToString(),
        8 => ReadGgufString(br),
        9 => SkipGgufArray(br),
        10 => br.ReadUInt64().ToString(),
        11 => br.ReadInt64().ToString(),
        12 => br.ReadDouble().ToString("G17"),
        _ => throw new InvalidDataException($"Unknown GGUF metadata value type {valType}.")
    };

    private static string SkipGgufArray(BinaryReader br)
    {
        uint elemType = br.ReadUInt32();
        ulong count = br.ReadUInt64();
        for (ulong i = 0; i < count; i++)
        {
            _ = ReadGgufValueAsString(br, elemType);
        }
        return $"[array:{count}]";
    }

    private static string MapGgmlTypeName(uint ggmlType) => ggmlType switch
    {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        6 => "Q5_0",
        7 => "Q5_1",
        8 => "Q8_0",
        12 => "Q4_K",
        13 => "Q5_K",
        14 => "Q6_K",
        30 => "BF16",
        _ => $"GGML_{ggmlType}"
    };

    private static long EstimateGgmlByteLength(uint ggmlType, long elements) => ggmlType switch
    {
        0 => elements * 4,
        1 or 30 => elements * 2,
        8 => ((elements + 31) / 32) * 34,
        12 => ((elements + 255) / 256) * 144,
        13 => ((elements + 255) / 256) * 176,
        14 => ((elements + 255) / 256) * 210,
        _ => elements * 2
    };

    /// <summary>Human-readable binary byte formatter.</summary>
    public static string FormatBytes(long bytes)
    {
        if (bytes >= 1024L * 1024 * 1024) return $"{bytes / (1024.0 * 1024 * 1024):0.00} GB";
        if (bytes >= 1024L * 1024) return $"{bytes / (1024.0 * 1024):0.00} MB";
        if (bytes >= 1024L) return $"{bytes / 1024.0:0.0} KB";
        return $"{bytes} B";
    }
}
