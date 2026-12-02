using System.Buffers.Binary;
using System.Text;
using System.Text.Json;

namespace DiffusionForge.Core;

/// <summary>
/// Streaming diffusion checkpoint surgeon and merger:
/// - Strips dead EMA weights
/// - Casts F32/F16/BF16 with FP32 VAE/norm precision guards
/// - Swaps VAEs or CLIP-L text encoders cleanly into bundled checkpoints
/// - Runs Linear &amp; SLERP block-weighted merges across UNet/DiT/CLIP/VAE blocks
/// - Bakes Kohya/LoRA Forge/PEFT LoRAs permanently into base weight matrices
/// </summary>
public static class CheckpointBuilder
{
    private const int StreamBufferBytes = 1024 * 1024;

    private sealed record OutputTensorSource(
        string OutputName,
        string TargetDtype,
        long[] Shape,
        long OutputByteLength,
        Stream? PrimaryStream,
        CheckpointTensorInfo? PrimaryTensor,
        Stream? SecondaryStream,
        CheckpointTensorInfo? SecondaryTensor,
        double MergeAlpha,
        MergeMethod MergeMethod,
        IReadOnlyList<LoraDeltaPair> BakeLoras);

    private sealed record LoraDeltaPair(
        Stream LoraStream,
        CheckpointTensorInfo Down,
        CheckpointTensorInfo Up,
        double WeightMultiplier,
        double? Alpha);

    /// <summary>Builds a new SafeTensors checkpoint according to <paramref name="recipe"/>.</summary>
    public static CheckpointForgeSummary Forge(
        CheckpointForgeRecipe recipe,
        IProgress<string>? progress = null,
        CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(recipe);
        string primaryPath = Path.GetFullPath(recipe.PrimaryCheckpointPath);
        string outputPath = Path.GetFullPath(recipe.OutputPath);

        if (!File.Exists(primaryPath))
        {
            throw new FileNotFoundException($"Primary checkpoint not found: {primaryPath}");
        }

        var primaryReport = CheckpointInspector.Inspect(primaryPath);
        if (primaryReport.Format != ContainerFormat.SafeTensors)
        {
            throw new NotSupportedException("Primary checkpoint must be SafeTensors for surgical rebuilding/merging.");
        }

        CheckpointInspectionReport? secondaryReport = null;
        Dictionary<string, CheckpointTensorInfo>? secondaryMap = null;
        if (!string.IsNullOrWhiteSpace(recipe.SecondaryCheckpointPath))
        {
            string secPath = Path.GetFullPath(recipe.SecondaryCheckpointPath);
            secondaryReport = CheckpointInspector.Inspect(secPath);
            if (secondaryReport.Format != ContainerFormat.SafeTensors)
            {
                throw new NotSupportedException("Secondary merge checkpoint must be SafeTensors.");
            }
            secondaryMap = secondaryReport.Tensors.ToDictionary(t => t.Name, StringComparer.Ordinal);
        }

        CheckpointInspectionReport? swapVaeReport = null;
        if (!string.IsNullOrWhiteSpace(recipe.SwapVaePath))
        {
            swapVaeReport = CheckpointInspector.Inspect(Path.GetFullPath(recipe.SwapVaePath));
            if (swapVaeReport.Format != ContainerFormat.SafeTensors)
            {
                throw new NotSupportedException("Swap VAE file must be SafeTensors.");
            }
        }

        CheckpointInspectionReport? swapClipReport = null;
        if (!string.IsNullOrWhiteSpace(recipe.SwapClipLPath))
        {
            swapClipReport = CheckpointInspector.Inspect(Path.GetFullPath(recipe.SwapClipLPath));
            if (swapClipReport.Format != ContainerFormat.SafeTensors)
            {
                throw new NotSupportedException("Swap CLIP-L file must be SafeTensors.");
            }
        }

        var openStreams = new List<FileStream>();
        try
        {
            var primaryFs = new FileStream(primaryPath, FileMode.Open, FileAccess.Read, FileShare.ReadWrite);
            openStreams.Add(primaryFs);

            FileStream? secondaryFs = null;
            if (secondaryReport is not null)
            {
                secondaryFs = new FileStream(secondaryReport.FilePath, FileMode.Open, FileAccess.Read, FileShare.ReadWrite);
                openStreams.Add(secondaryFs);
            }

            FileStream? swapVaeFs = null;
            if (swapVaeReport is not null)
            {
                swapVaeFs = new FileStream(swapVaeReport.FilePath, FileMode.Open, FileAccess.Read, FileShare.ReadWrite);
                openStreams.Add(swapVaeFs);
            }

            FileStream? swapClipFs = null;
            if (swapClipReport is not null)
            {
                swapClipFs = new FileStream(swapClipReport.FilePath, FileMode.Open, FileAccess.Read, FileShare.ReadWrite);
                openStreams.Add(swapClipFs);
            }

            // Pre-index all LoRAs to bake
            var loraLookups = new List<Dictionary<string, LoraDeltaPair>>();
            foreach (LoraBakeSpec spec in recipe.LorasToBake)
            {
                if (string.IsNullOrWhiteSpace(spec.LoraPath)) continue;
                string loraFull = Path.GetFullPath(spec.LoraPath);
                var loraRep = CheckpointInspector.Inspect(loraFull);
                var loraFs = new FileStream(loraFull, FileMode.Open, FileAccess.Read, FileShare.ReadWrite);
                openStreams.Add(loraFs);
                loraLookups.Add(BuildLoraIndex(loraRep, loraFs, spec.Strength));
            }

            string vaePrefix = DetectVaePrefix(primaryReport);
            string clipPrefix = DetectClipLPrefix(primaryReport);

            var notes = new List<string>();
            var plan = new List<OutputTensorSource>(primaryReport.Tensors.Count);

            int prunedEmaCount = 0;
            long prunedEmaBytes = 0;
            int mergedCount = 0;
            int swappedVaeCount = 0;
            int bakedTargets = 0;

            foreach (CheckpointTensorInfo t in primaryReport.Tensors)
            {
                ct.ThrowIfCancellationRequested();

                if (recipe.PruneEmaWeights && t.Component == ComponentKind.Ema)
                {
                    prunedEmaCount++;
                    prunedEmaBytes += t.ByteLength;
                    continue;
                }
                if (t.Component == ComponentKind.Vae && (!recipe.IncludeVae || swapVaeReport is not null))
                {
                    continue;
                }
                if (t.Component == ComponentKind.TextEncoder && swapClipReport is not null && IsClipLTensor(t.Name))
                {
                    continue;
                }
                if (t.Component == ComponentKind.TextEncoder && !recipe.IncludeTextEncoders)
                {
                    continue;
                }

                string targetDtype = ResolveTargetDtype(t, recipe);
                CheckpointTensorInfo? secMatch = null;
                double alpha = 0.0;
                if (secondaryMap is not null && secondaryMap.TryGetValue(t.Name, out var found) && t.Shape.SequenceEqual(found.Shape))
                {
                    secMatch = found;
                    alpha = ResolveMergeAlpha(t, recipe.MergeWeights);
                    if (alpha > 0.0) mergedCount++;
                }

                IReadOnlyList<LoraDeltaPair> matchedLoras = MatchLoraPairs(t.Name, loraLookups);
                if (matchedLoras.Count > 0) bakedTargets++;

                long outBytes = ComputeOutputByteLength(t.ElementCount, targetDtype, t.ByteLength);
                plan.Add(new OutputTensorSource(
                    t.Name,
                    targetDtype,
                    t.Shape,
                    outBytes,
                    primaryFs,
                    t with { DataOffset = primaryReport.TensorDataBaseOffset + t.DataOffset },
                    secondaryFs,
                    secMatch is null ? null : secMatch with { DataOffset = secondaryReport!.TensorDataBaseOffset + secMatch.DataOffset },
                    alpha,
                    recipe.MergeWeights.Method,
                    matchedLoras));
            }

            if (swapVaeReport is not null && swapVaeFs is not null && recipe.IncludeVae)
            {
                foreach (CheckpointTensorInfo vt in swapVaeReport.Tensors)
                {
                    string stripped = StripKnownVaePrefix(vt.Name);
                    string targetName = vaePrefix + stripped;
                    var effective = vt with { Component = ComponentKind.Vae };
                    string dt = ResolveTargetDtype(effective, recipe);
                    long outBytes = ComputeOutputByteLength(vt.ElementCount, dt, vt.ByteLength);

                    plan.Add(new OutputTensorSource(
                        targetName,
                        dt,
                        vt.Shape,
                        outBytes,
                        swapVaeFs,
                        vt with { DataOffset = swapVaeReport.TensorDataBaseOffset + vt.DataOffset },
                        null,
                        null,
                        0.0,
                        MergeMethod.LinearWeightedSum,
                        Array.Empty<LoraDeltaPair>()));
                    swappedVaeCount++;
                }
                notes.Add($"Swapped in {swappedVaeCount} VAE tensors from {Path.GetFileName(swapVaeReport.FilePath)} under prefix '{vaePrefix}'.");
            }

            if (swapClipReport is not null && swapClipFs is not null && recipe.IncludeTextEncoders)
            {
                int clipSwapped = 0;
                foreach (CheckpointTensorInfo ctInfo in swapClipReport.Tensors)
                {
                    string stripped = StripKnownClipPrefix(ctInfo.Name);
                    string targetName = clipPrefix + stripped;
                    var effective = ctInfo with { Component = ComponentKind.TextEncoder };
                    string dt = ResolveTargetDtype(effective, recipe);
                    long outBytes = ComputeOutputByteLength(ctInfo.ElementCount, dt, ctInfo.ByteLength);

                    plan.Add(new OutputTensorSource(
                        targetName,
                        dt,
                        ctInfo.Shape,
                        outBytes,
                        swapClipFs,
                        ctInfo with { DataOffset = swapClipReport.TensorDataBaseOffset + ctInfo.DataOffset },
                        null,
                        null,
                        0.0,
                        MergeMethod.LinearWeightedSum,
                        Array.Empty<LoraDeltaPair>()));
                    clipSwapped++;
                }
                notes.Add($"Swapped in {clipSwapped} CLIP-L tensors from {Path.GetFileName(swapClipReport.FilePath)}.");
            }

            // Build metadata
            var outMeta = new Dictionary<string, string>(primaryReport.Metadata, StringComparer.OrdinalIgnoreCase);
            outMeta["diffusion_forge.version"] = "1.0.0";
            outMeta["diffusion_forge.architecture"] = primaryReport.DetectedArchitecture.ToString().ToLowerInvariant();
            if (!string.IsNullOrWhiteSpace(recipe.CheckpointName))
            {
                outMeta["modelspec.title"] = recipe.CheckpointName.Trim();
            }
            if (recipe.PredictionOverride != PredictionType.Auto)
            {
                outMeta["modelspec.prediction_type"] = recipe.PredictionOverride switch
                {
                    PredictionType.VPrediction => "v",
                    PredictionType.FlowMatching => "flow",
                    _ => "epsilon"
                };
            }

            WriteSafeTensorsFile(outputPath, outMeta, plan, progress, ct);

            var outFi = new FileInfo(outputPath);
            return new CheckpointForgeSummary
            {
                OutputPath = outputPath,
                OutputFileBytes = outFi.Length,
                WrittenTensors = plan.Count,
                PrunedEmaTensors = prunedEmaCount,
                PrunedEmaBytes = prunedEmaBytes,
                MergedTensors = mergedCount,
                SwappedVaeTensors = swappedVaeCount,
                BakedLoraTargets = bakedTargets,
                OutputArchitecture = primaryReport.DetectedArchitecture,
                Notes = notes
            };
        }
        finally
        {
            foreach (var fs in openStreams) fs.Dispose();
        }
    }

    private static void WriteSafeTensorsFile(
        string outputPath,
        IReadOnlyDictionary<string, string> metadata,
        List<OutputTensorSource> plan,
        IProgress<string>? progress,
        CancellationToken ct)
    {
        string? outDir = Path.GetDirectoryName(outputPath);
        if (!string.IsNullOrEmpty(outDir)) Directory.CreateDirectory(outDir);

        var headerMap = new Dictionary<string, object>(plan.Count + 1)
        {
            ["__metadata__"] = metadata
        };

        ulong cursor = 0;
        foreach (OutputTensorSource item in plan)
        {
            ulong end = cursor + (ulong)item.OutputByteLength;
            headerMap[item.OutputName] = new
            {
                dtype = item.TargetDtype,
                shape = item.Shape,
                data_offsets = new ulong[] { cursor, end }
            };
            cursor = end;
        }

        string rawJson = JsonSerializer.Serialize(headerMap);
        int rawBytesLen = Encoding.UTF8.GetByteCount(rawJson);
        int paddedLen = ((rawBytesLen + 7) / 8) * 8;
        byte[] hdrBytes = new byte[paddedLen];
        Encoding.UTF8.GetBytes(rawJson, hdrBytes);
        for (int i = rawBytesLen; i < paddedLen; i++) hdrBytes[i] = (byte)' ';

        byte[] lenPrefix = new byte[8];
        BinaryPrimitives.WriteUInt64LittleEndian(lenPrefix, (ulong)paddedLen);

        string tmpPath = $"{outputPath}.tmp.{Guid.NewGuid():N}";
        byte[] copyBuf = new byte[StreamBufferBytes];

        try
        {
            using (var outFs = new FileStream(tmpPath, FileMode.Create, FileAccess.Write, FileShare.None, StreamBufferBytes))
            {
                outFs.Write(lenPrefix);
                outFs.Write(hdrBytes);

                int idx = 0;
                foreach (OutputTensorSource item in plan)
                {
                    ct.ThrowIfCancellationRequested();
                    idx++;

                    bool canDirectCopy = item.SecondaryTensor is null
                        && item.BakeLoras.Count == 0
                        && item.PrimaryTensor is not null
                        && item.PrimaryStream is not null
                        && item.TargetDtype.Equals(item.PrimaryTensor.Dtype, StringComparison.OrdinalIgnoreCase);

                    if (canDirectCopy)
                    {
                        CopyStreamSlice(item.PrimaryStream!, (long)item.PrimaryTensor!.DataOffset, item.PrimaryTensor.ByteLength, outFs, copyBuf);
                    }
                    else
                    {
                        byte[] processed = MaterializeTransformedTensor(item);
                        outFs.Write(processed);
                    }

                    if (progress is not null && (idx % 50 == 0 || idx == plan.Count))
                    {
                        progress.Report($"Written {idx:N0} / {plan.Count:N0} tensors");
                    }
                }
            }

            File.Move(tmpPath, outputPath, overwrite: true);
        }
        catch
        {
            try { if (File.Exists(tmpPath)) File.Delete(tmpPath); } catch { }
            throw;
        }
    }

    private static byte[] MaterializeTransformedTensor(OutputTensorSource item)
    {
        if (item.PrimaryStream is null || item.PrimaryTensor is null)
        {
            return Array.Empty<byte>();
        }

        byte[] rawA = ReadSlice(item.PrimaryStream, (long)item.PrimaryTensor.DataOffset, (int)item.PrimaryTensor.ByteLength);
        float[] vec = ScalarMath.DecodeToFloat32(rawA, item.PrimaryTensor.Dtype);

        if (item.SecondaryStream is not null && item.SecondaryTensor is not null && item.MergeAlpha > 0.0)
        {
            byte[] rawB = ReadSlice(item.SecondaryStream, (long)item.SecondaryTensor.DataOffset, (int)item.SecondaryTensor.ByteLength);
            float[] vecB = ScalarMath.DecodeToFloat32(rawB, item.SecondaryTensor.Dtype);
            vec = ScalarMath.BlendVectors(vec, vecB, item.MergeAlpha, item.MergeMethod);
        }

        foreach (LoraDeltaPair lora in item.BakeLoras)
        {
            ApplyLoraDeltaInPlace(vec, item.Shape, lora);
        }

        return ScalarMath.EncodeFromFloat32(vec, item.TargetDtype);
    }

    private static void ApplyLoraDeltaInPlace(float[] baseWeights, long[] baseShape, LoraDeltaPair lora)
    {
        byte[] downBytes = ReadSlice(lora.LoraStream, (long)lora.Down.DataOffset, (int)lora.Down.ByteLength);
        byte[] upBytes = ReadSlice(lora.LoraStream, (long)lora.Up.DataOffset, (int)lora.Up.ByteLength);

        float[] down = ScalarMath.DecodeToFloat32(downBytes, lora.Down.Dtype);
        float[] up = ScalarMath.DecodeToFloat32(upBytes, lora.Up.Dtype);

        if (lora.Down.Shape.Length < 2 || lora.Up.Shape.Length < 2) return;

        int rank = (int)lora.Down.Shape[0];
        if (rank <= 0) return;

        double effAlpha = lora.Alpha ?? rank;
        float scale = (float)(lora.WeightMultiplier * (effAlpha / rank));
        if (MathF.Abs(scale) < 1e-8f) return;

        int outFeatures = (int)lora.Up.Shape[0];
        int upRank = (int)lora.Up.Shape[1];
        if (upRank != rank) return;

        int inFeatures = 1;
        for (int i = 1; i < lora.Down.Shape.Length; i++) inFeatures *= (int)lora.Down.Shape[i];

        int upSpatial = 1;
        for (int i = 2; i < lora.Up.Shape.Length; i++) upSpatial *= (int)lora.Up.Shape[i];

        // Standard 2D Linear / 1x1 Conv / Flattened Down: W'[out, in] += scale * (Up[out, r] @ Down[r, in])
        if (upSpatial == 1 && (long)outFeatures * inFeatures == baseWeights.Length)
        {
            for (int o = 0; o < outFeatures; o++)
            {
                int wRow = o * inFeatures;
                int uRow = o * rank;
                for (int r = 0; r < rank; r++)
                {
                    float ur = up[uRow + r] * scale;
                    if (ur == 0f) continue;
                    int dRow = r * inFeatures;
                    for (int k = 0; k < inFeatures; k++)
                    {
                        baseWeights[wRow + k] += ur * down[dRow + k];
                    }
                }
            }
            return;
        }

        // Standard 2D conv (kh=kw=1 or matching kernel) with mismatched metadata dims guard: avoid corrupting weights on dimension mismatch
        if (baseShape.Length == 2 && (int)baseShape[0] == outFeatures && (int)baseShape[1] == inFeatures)
        {
            for (int o = 0; o < outFeatures; o++)
            {
                int wRow = o * inFeatures;
                int uRow = o * rank;
                for (int r = 0; r < rank; r++)
                {
                    float ur = up[uRow + r] * scale;
                    int dRow = r * inFeatures;
                    for (int k = 0; k < inFeatures; k++)
                    {
                        baseWeights[wRow + k] += ur * down[dRow + k];
                    }
                }
            }
        }
    }

    private static Dictionary<string, LoraDeltaPair> BuildLoraIndex(
        CheckpointInspectionReport loraReport,
        FileStream loraFs,
        double strength)
    {
        var downs = new Dictionary<string, CheckpointTensorInfo>(StringComparer.OrdinalIgnoreCase);
        var ups = new Dictionary<string, CheckpointTensorInfo>(StringComparer.OrdinalIgnoreCase);
        var alphas = new Dictionary<string, double>(StringComparer.OrdinalIgnoreCase);

        foreach (CheckpointTensorInfo t in loraReport.Tensors)
        {
            if (t.Name.EndsWith(".lora_down.weight", StringComparison.Ordinal) ||
                t.Name.EndsWith(".lora_A.default.weight", StringComparison.Ordinal) ||
                t.Name.EndsWith(".lora_A.weight", StringComparison.Ordinal))
            {
                string key = NormalizeLoraModuleKey(t.Name);
                downs[key] = t with { DataOffset = loraReport.TensorDataBaseOffset + t.DataOffset };
            }
            else if (t.Name.EndsWith(".lora_up.weight", StringComparison.Ordinal) ||
                     t.Name.EndsWith(".lora_B.default.weight", StringComparison.Ordinal) ||
                     t.Name.EndsWith(".lora_B.weight", StringComparison.Ordinal))
            {
                string key = NormalizeLoraModuleKey(t.Name);
                ups[key] = t with { DataOffset = loraReport.TensorDataBaseOffset + t.DataOffset };
            }
            else if (t.Name.EndsWith(".alpha", StringComparison.Ordinal))
            {
                string key = NormalizeLoraModuleKey(t.Name);
                byte[] alphaBytes = ReadSlice(loraFs, (long)(loraReport.TensorDataBaseOffset + t.DataOffset), (int)t.ByteLength);
                float[] alphaVec = ScalarMath.DecodeToFloat32(alphaBytes, t.Dtype);
                if (alphaVec.Length > 0) alphas[key] = alphaVec[0];
            }
        }

        var index = new Dictionary<string, LoraDeltaPair>(StringComparer.OrdinalIgnoreCase);
        foreach (var (key, down) in downs)
        {
            if (ups.TryGetValue(key, out var up))
            {
                double? alpha = alphas.TryGetValue(key, out double a) ? a : null;
                index[key] = new LoraDeltaPair(loraFs, down, up, strength, alpha);
            }
        }
        return index;
    }

    private static IReadOnlyList<LoraDeltaPair> MatchLoraPairs(string baseTensorName, List<Dictionary<string, LoraDeltaPair>> loraLookups)
    {
        if (loraLookups.Count == 0 || !baseTensorName.EndsWith(".weight", StringComparison.OrdinalIgnoreCase))
        {
            return Array.Empty<LoraDeltaPair>();
        }

        string norm = NormalizeBaseModuleKey(baseTensorName);
        var matches = new List<LoraDeltaPair>();
        foreach (var dict in loraLookups)
        {
            if (dict.TryGetValue(norm, out var pair))
            {
                matches.Add(pair);
            }
        }
        return matches;
    }

    private static string NormalizeLoraModuleKey(string loraTensorName)
    {
        string s = loraTensorName;
        foreach (string suffix in new[]
        {
            ".lora_down.weight", ".lora_up.weight",
            ".lora_A.default.weight", ".lora_B.default.weight",
            ".lora_A.weight", ".lora_B.weight",
            ".alpha"
        })
        {
            if (s.EndsWith(suffix, StringComparison.Ordinal))
            {
                s = s[..^suffix.Length];
                break;
            }
        }

        foreach (string prefix in new[]
        {
            "base_model.model.", "lora_unet_", "lora_te1_", "lora_te2_", "lora_te_",
            "model.diffusion_model.", "diffusion_model.", "unet.", "transformer."
        })
        {
            if (s.StartsWith(prefix, StringComparison.OrdinalIgnoreCase))
            {
                s = s[prefix.Length..];
                break;
            }
        }

        return new string(s.Select(ch => ch is '.' or '_' ? '_' : char.ToLowerInvariant(ch)).ToArray());
    }

    private static string NormalizeBaseModuleKey(string baseTensorName)
    {
        string s = baseTensorName;
        if (s.EndsWith(".weight", StringComparison.OrdinalIgnoreCase))
        {
            s = s[..^".weight".Length];
        }

        foreach (string prefix in new[]
        {
            "model.diffusion_model.", "diffusion_model.", "unet.", "transformer.",
            "cond_stage_model.transformer.", "conditioner.embedders.0.transformer.", "conditioner.embedders.1.model.",
            "text_encoders.clip_l.transformer.", "text_encoders.clip_g.transformer."
        })
        {
            if (s.StartsWith(prefix, StringComparison.OrdinalIgnoreCase))
            {
                s = s[prefix.Length..];
                break;
            }
        }

        return new string(s.Select(ch => ch is '.' or '_' ? '_' : char.ToLowerInvariant(ch)).ToArray());
    }

    private static string ResolveTargetDtype(CheckpointTensorInfo t, CheckpointForgeRecipe recipe)
    {
        if (recipe.KeepVaeFp32 && t.Component == ComponentKind.Vae) return "F32";
        if (recipe.KeepNormsFp32 && (t.Shape.Length <= 1 || t.Name.Contains("norm", StringComparison.OrdinalIgnoreCase))) return "F32";

        return recipe.TargetPrecision switch
        {
            ScalarPrecision.Fp32 => "F32",
            ScalarPrecision.Fp16 => "F16",
            ScalarPrecision.Bf16 => "BF16",
            _ => t.Dtype
        };
    }

    private static double ResolveMergeAlpha(CheckpointTensorInfo t, BlockWeightProfile profile)
    {
        if (t.Component == ComponentKind.Vae) return profile.VaeAlpha;
        if (t.Component == ComponentKind.TextEncoder) return profile.TextEncoderAlpha;
        if (t.Component == ComponentKind.Backbone)
        {
            return t.BlockGroup switch
            {
                BackboneBlockGroup.Input => profile.InputBlocksAlpha,
                BackboneBlockGroup.Middle => profile.MiddleBlockAlpha,
                BackboneBlockGroup.Output => profile.OutputBlocksAlpha,
                _ => profile.BaseAlpha
            };
        }
        return profile.BaseAlpha;
    }

    private static long ComputeOutputByteLength(long elemCount, string targetDtype, long originalBytes)
    {
        if (elemCount <= 0) return originalBytes;
        return elemCount * ScalarMath.GetScalarByteSize(targetDtype);
    }

    private static string DetectVaePrefix(CheckpointInspectionReport report)
    {
        if (report.Tensors.Any(t => t.Name.StartsWith("first_stage_model.", StringComparison.OrdinalIgnoreCase)))
            return "first_stage_model.";
        return "vae.";
    }

    private static string StripKnownVaePrefix(string name)
    {
        if (name.StartsWith("first_stage_model.", StringComparison.OrdinalIgnoreCase))
            return name["first_stage_model.".Length..];
        if (name.StartsWith("vae.", StringComparison.OrdinalIgnoreCase))
            return name["vae.".Length..];
        return name;
    }

    private static string DetectClipLPrefix(CheckpointInspectionReport report)
    {
        if (report.Tensors.Any(t => t.Name.StartsWith("conditioner.embedders.0.transformer.", StringComparison.OrdinalIgnoreCase)))
            return "conditioner.embedders.0.transformer.";
        if (report.Tensors.Any(t => t.Name.StartsWith("text_encoders.clip_l.transformer.", StringComparison.OrdinalIgnoreCase)))
            return "text_encoders.clip_l.transformer.";
        return "cond_stage_model.transformer.";
    }

    private static bool IsClipLTensor(string name) =>
        name.StartsWith("cond_stage_model.transformer.", StringComparison.OrdinalIgnoreCase) ||
        name.StartsWith("conditioner.embedders.0.transformer.", StringComparison.OrdinalIgnoreCase) ||
        name.StartsWith("text_encoders.clip_l.", StringComparison.OrdinalIgnoreCase);

    private static string StripKnownClipPrefix(string name)
    {
        foreach (string p in new[] { "conditioner.embedders.0.transformer.", "cond_stage_model.transformer.", "text_encoders.clip_l.transformer.", "text_encoders.clip_l." })
        {
            if (name.StartsWith(p, StringComparison.OrdinalIgnoreCase)) return name[p.Length..];
        }
        return name;
    }

    private static byte[] ReadSlice(Stream s, long offset, int byteLen)
    {
        byte[] buf = new byte[byteLen];
        s.Position = offset;
        s.ReadExactly(buf);
        return buf;
    }

    private static void CopyStreamSlice(Stream src, long offset, long length, Stream dst, byte[] buffer)
    {
        src.Position = offset;
        long remaining = length;
        while (remaining > 0)
        {
            int chunk = (int)Math.Min(buffer.Length, remaining);
            src.ReadExactly(buffer.AsSpan(0, chunk));
            dst.Write(buffer, 0, chunk);
            remaining -= chunk;
        }
    }
}
