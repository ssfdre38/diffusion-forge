// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-DiffusionForge-Commercial

using System.Diagnostics;
using System.Numerics;
using System.Text.Json;

namespace DiffusionForge.Core;

/// <summary>Result returned by the 100% Native C# Clean-Room Image Generator (Zero Python).</summary>
public sealed record NativeGenerateResult
{
    public required string OutputImagePath { get; init; }
    public int Width { get; init; }
    public int Height { get; init; }
    public long ElapsedMs { get; init; }
    public string LoadedSource { get; init; } = "";
}

/// <summary>In-memory PNG generation result used by DiffusionForgeApiServer for zero-disk-I/O HTTP serving.</summary>
public sealed record NativeGenerateBytesResult
{
    public required byte[] PngBytes { get; init; }
    public int Width { get; init; }
    public int Height { get; init; }
    public long ElapsedMs { get; init; }
    public int Seed { get; init; }
    public string LoadedSource { get; init; } = "";
}

/// <summary>
/// Hot-loaded Clean-Room model resident in RAM (HavenDiT + CleanRoomTextEncoder + CleanRoomVAE + Tokenizer)
/// for fast repeated API inference with zero Python and zero repeated disk loads.
/// </summary>
public sealed class LoadedCleanRoomModel
{
    internal LoadedCleanRoomModel(
        string modelId,
        string sourcePath,
        DateTime sourceLastWriteUtc,
        int defaultResolution,
        object ditStore,
        object textStore,
        object vaeStore,
        CleanRoomTokenizer tokenizer,
        object ditParams,
        object textParams,
        object vaeParams)
    {
        ModelId = modelId;
        SourcePath = sourcePath;
        SourceLastWriteUtc = sourceLastWriteUtc;
        DefaultResolution = defaultResolution;
        DitStore = ditStore;
        TextStore = textStore;
        VaeStore = vaeStore;
        Tokenizer = tokenizer;
        DitParamsObj = ditParams;
        TextParamsObj = textParams;
        VaeParamsObj = vaeParams;
    }

    public string ModelId { get; }
    public string SourcePath { get; }
    public DateTime SourceLastWriteUtc { get; }
    public int DefaultResolution { get; }
    public CleanRoomTokenizer Tokenizer { get; }

    internal object DitStore { get; }
    internal object TextStore { get; }
    internal object VaeStore { get; }
    internal object DitParamsObj { get; }
    internal object TextParamsObj { get; }
    internal object VaeParamsObj { get; }
}

/// <summary>
/// 100% Native zero-NuGet .NET 10 SIMD inference engine for Diffusion Forge Clean-Room models:
/// executes CleanRoomTokenizer -> CleanRoomTextEncoder -> HavenDiT (2D Axial RoPE + QK-RMSNorm + SwiGLU
/// + Cross-Attention + adaLN-Zero + Rectified Flow Euler CFG) -> CleanRoomVAE Decoder -> NativePngWriter
/// with ZERO Python, ZERO PyTorch, and ZERO external binaries required.
/// </summary>
public static class NativeImageGenerator
{
    private sealed class TensorStore
    {
        private readonly Dictionary<string, (float[] Data, long[] Shape)> _tensors = new(StringComparer.Ordinal);
        public Dictionary<string, string> Metadata { get; } = new(StringComparer.OrdinalIgnoreCase);

        public void LoadSafeTensors(string path, string? stripPrefix = null)
        {
            var rep = CheckpointInspector.Inspect(path);
            if (rep.Format != ContainerFormat.SafeTensors)
                throw new NotSupportedException($"NativeImageGenerator requires SafeTensors weights: {path}");

            foreach (var kv in rep.Metadata) Metadata[kv.Key] = kv.Value;

            using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite, 1024 * 1024);
            foreach (var t in rep.Tensors)
            {
                string key = t.Name;
                if (!string.IsNullOrEmpty(stripPrefix))
                {
                    if (!key.StartsWith(stripPrefix, StringComparison.Ordinal)) continue;
                    key = key[stripPrefix.Length..];
                }

                byte[] raw = new byte[t.ByteLength];
                fs.Position = (long)(rep.TensorDataBaseOffset + t.DataOffset);
                fs.ReadExactly(raw);
                float[] data = ScalarMath.DecodeToFloat32(raw, t.Dtype);
                _tensors[key] = (data, t.Shape);
            }
        }

        public bool Contains(string key) => _tensors.ContainsKey(key);

        public (float[] Data, long[] Shape) Get(string key)
        {
            if (!_tensors.TryGetValue(key, out var val))
                throw new KeyNotFoundException($"Required weight tensor '{key}' not found in SafeTensors file.");
            return val;
        }

        public float[] GetData(string key) => Get(key).Data;
    }

    private sealed record DitParams(
        int LatentChannels, int PatchSize, int HiddenDim, int Depth,
        int NumHeads, int SwiGluDim, int TextDim, int MaxTextTokens, float RopeTheta);

    private sealed record TextParams(
        int VocabSize, int HiddenDim, int Depth, int NumHeads, int MaxTokens);

    private sealed record VaeParams(
        int LatentChannels, int BaseChannels, int DownsampleFactor, float ScalingFactor);

    /// <summary>Loads a Clean-Room project or portable single-file HavenBundle .safetensors hot into RAM.</summary>
    public static LoadedCleanRoomModel LoadModel(
        string projectDirectoryOrBundle,
        string? ditCheckpointPath = null,
        IProgress<string>? log = null)
    {
        string rawInput = FoundryPaths.ExpandPath(projectDirectoryOrBundle);
        string? selectedPath = string.IsNullOrWhiteSpace(ditCheckpointPath)
            ? null
            : FoundryPaths.ExpandPath(ditCheckpointPath);

        string projDir;
        if (File.Exists(rawInput) && rawInput.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase))
        {
            selectedPath ??= rawInput;
            projDir = Path.GetDirectoryName(rawInput) ?? Environment.CurrentDirectory;
        }
        else
        {
            projDir = rawInput;
        }

        string outDir = Directory.Exists(Path.Combine(projDir, "out")) ? Path.Combine(projDir, "out") : projDir;
        string cfgPath = Path.Combine(projDir, "dit_config.json");

        bool isBundle = false;
        if (selectedPath is not null && File.Exists(selectedPath))
        {
            var rep = CheckpointInspector.Inspect(selectedPath);
            isBundle = rep.DetectedArchitecture == DiffusionArch.HavenBundle;
        }

        var ditStore = new TensorStore();
        var textStore = new TensorStore();
        var vaeStore = new TensorStore();
        CleanRoomTokenizer tokenizer;
        string rawCfgJson;
        string loadedSource;

        if (isBundle && selectedPath is not null)
        {
            log?.Report($"[Native C#] Loading single-file HavenBundle: {Path.GetFileName(selectedPath)}");
            ditStore.LoadSafeTensors(selectedPath, stripPrefix: "dit.");
            textStore.LoadSafeTensors(selectedPath, stripPrefix: "text_encoder.");
            vaeStore.LoadSafeTensors(selectedPath, stripPrefix: "vae.");

            rawCfgJson = ditStore.Metadata.TryGetValue("haven_bundle.config_json", out string? cjson)
                ? cjson
                : File.ReadAllText(cfgPath);
            if (!ditStore.Metadata.TryGetValue("haven_bundle.tokenizer_json", out string? tjson))
                throw new InvalidDataException("HavenBundle is missing embedded 'haven_bundle.tokenizer_json' metadata.");
            tokenizer = CleanRoomTokenizer.FromJson(tjson);
            loadedSource = selectedPath;
        }
        else
        {
            rawCfgJson = File.ReadAllText(cfgPath);
            string ditPath = selectedPath ?? FindNewest(outDir, "_ema.safetensors", exclude: "_text_ema.safetensors")
                             ?? throw new FileNotFoundException($"No trained HavenDiT *_ema.safetensors found in {outDir}.");
            string vaePath = FindNewest(outDir, "_vae.safetensors")
                             ?? throw new FileNotFoundException($"No trained CleanRoomVAE *_vae.safetensors found in {outDir}.");
            string textPath = FindNewest(outDir, "_text_ema.safetensors")
                              ?? throw new FileNotFoundException($"No trained CleanRoomTextEncoder *_text_ema.safetensors found in {outDir}.");
            string tokPath = Path.Combine(outDir, "tokenizer.json");
            if (!File.Exists(tokPath))
                throw new FileNotFoundException($"tokenizer.json not found in {outDir}.");

            log?.Report($"[Native C#] Loading Clean-Room weights (Zero Python): {Path.GetFileName(ditPath)}");
            ditStore.LoadSafeTensors(ditPath);
            vaeStore.LoadSafeTensors(vaePath);
            textStore.LoadSafeTensors(textPath);
            tokenizer = CleanRoomTokenizer.Load(tokPath);
            loadedSource = ditPath;
        }

        using var cfgDoc = JsonDocument.Parse(rawCfgJson);
        var root = cfgDoc.RootElement;

        DitParams ditCfg = ParseDitParams(ditStore.Metadata, root);
        int vocabFromWeights = textStore.Contains("token_emb.weight") && textStore.Get("token_emb.weight").Shape.Length >= 1
            ? (int)textStore.Get("token_emb.weight").Shape[0]
            : tokenizer.Vocab.Count;
        TextParams textCfg = ParseTextParams(textStore.Metadata, root, vocabFromWeights, ditCfg);
        VaeParams vaeCfg = ParseVaeParams(vaeStore.Metadata, ditStore.Metadata, root, ditCfg);

        int defaultRes = 128;
        if (root.TryGetProperty("stages", out var stagesEl) && stagesEl.ValueKind == JsonValueKind.Array && stagesEl.GetArrayLength() > 0)
        {
            defaultRes = stagesEl[stagesEl.GetArrayLength() - 1].GetProperty("resolution").GetInt32();
        }

        string modelId = Path.GetFileNameWithoutExtension(loadedSource);
        DateTime mtime = File.Exists(loadedSource) ? File.GetLastWriteTimeUtc(loadedSource) : DateTime.UtcNow;

        return new LoadedCleanRoomModel(
            modelId, loadedSource, mtime, defaultRes,
            ditStore, textStore, vaeStore, tokenizer,
            ditCfg, textCfg, vaeCfg);
    }

    /// <summary>Generates raw PNG bytes in RAM from an already-loaded Clean-Room model (Zero Python, Zero Disk I/O).</summary>
    public static NativeGenerateBytesResult GeneratePngBytes(
        LoadedCleanRoomModel loaded,
        string prompt,
        string negativePrompt = "",
        int steps = 28,
        double cfgScale = 5.0,
        int resolution = 0,
        int seed = 42,
        IProgress<string>? log = null,
        CancellationToken ct = default,
        int width = 0,
        int height = 0)
    {
        ArgumentNullException.ThrowIfNull(loaded);
        var sw = Stopwatch.StartNew();

        var ditStore = (TensorStore)loaded.DitStore;
        var textStore = (TensorStore)loaded.TextStore;
        var vaeStore = (TensorStore)loaded.VaeStore;
        var ditCfg = (DitParams)loaded.DitParamsObj;
        var textCfg = (TextParams)loaded.TextParamsObj;
        var vaeCfg = (VaeParams)loaded.VaeParamsObj;

        int baseRes = resolution > 0 ? resolution : loaded.DefaultResolution;
        int reqW = width > 0 ? width : baseRes;
        int reqH = height > 0 ? height : baseRes;
        int vDown = Math.Max(1, vaeCfg.DownsampleFactor);

        int latW = Math.Max(ditCfg.PatchSize, reqW / vDown);
        int latH = Math.Max(ditCfg.PatchSize, reqH / vDown);
        if (latW % ditCfg.PatchSize != 0) latW = ((latW + ditCfg.PatchSize - 1) / ditCfg.PatchSize) * ditCfg.PatchSize;
        if (latH % ditCfg.PatchSize != 0) latH = ((latH + ditCfg.PatchSize - 1) / ditCfg.PatchSize) * ditCfg.PatchSize;
        int outW = latW * vDown;
        int outH = latH * vDown;

        int maxTok = Math.Max(2, Math.Min(ditCfg.MaxTextTokens, textCfg.MaxTokens));
        log?.Report($"[Native C#] Encoding prompt ({maxTok} toks, {textCfg.Depth}L Text Transformer)...");
        var (cIds, cMask) = loaded.Tokenizer.Encode(prompt, maxTok);
        float[] condEmb = RunTextEncoder(textStore, textCfg, cIds, cMask);

        float[] uncondEmb;
        bool[] uncondMask;
        if (!string.IsNullOrWhiteSpace(negativePrompt))
        {
            var (uIds, uMask) = loaded.Tokenizer.Encode(negativePrompt, maxTok);
            uncondEmb = RunTextEncoder(textStore, textCfg, uIds, uMask);
            uncondMask = uMask;
        }
        else
        {
            uncondEmb = new float[condEmb.Length];
            uncondMask = new bool[cMask.Length];
        }

        int clampedSteps = Math.Clamp(steps, 1, 200);
        float cfgF = (float)cfgScale;
        int latLen = ditCfg.LatentChannels * latH * latW;
        float[] x = SampleGaussianNoise(latLen, seed);
        int nTok = Math.Max(1, (latH / ditCfg.PatchSize) * (latW / ditCfg.PatchSize));

        log?.Report($"[Native C#] Running HavenDiT Rectified Flow Euler ({clampedSteps} steps, CFG={cfgF:0.0}, {latW}x{latH} latent -> {outW}x{outH} RGB)...");
        for (int s = 0; s < clampedSteps; s++)
        {
            ct.ThrowIfCancellationRequested();
            float tCur = NativeAutogradMath.ApplyResolutionTimestepShift(1.0f - (float)s / clampedSteps, nTok);
            float tNext = NativeAutogradMath.ApplyResolutionTimestepShift(1.0f - (float)(s + 1) / clampedSteps, nTok);
            float dt = tCur - tNext;

            float[] vCond = RunDitForward(ditStore, ditCfg, x, latH, latW, tCur, condEmb, cMask);
            if (cfgF > 1.0f)
            {
                float[] vUncond = RunDitForward(ditStore, ditCfg, x, latH, latW, tCur, uncondEmb, uncondMask);
                for (int i = 0; i < latLen; i++)
                {
                    float v = vUncond[i] + cfgF * (vCond[i] - vUncond[i]);
                    x[i] -= dt * v;
                }
            }
            else
            {
                for (int i = 0; i < latLen; i++)
                {
                    x[i] -= dt * vCond[i];
                }
            }

            if ((s + 1) % Math.Max(1, clampedSteps / 4) == 0 || s + 1 == clampedSteps)
            {
                log?.Report($"[Native C#] Sampling step {s + 1}/{clampedSteps} (t={tCur:0.00})...");
            }
        }

        ct.ThrowIfCancellationRequested();
        log?.Report($"[Native C#] Decoding {latW}x{latH} latent through CleanRoomVAE ({vaeCfg.DownsampleFactor}x upsample)...");
        float[] rgbChw = RunVaeDecode(vaeStore, vaeCfg, x, latH, latW);

        int hw = outW * outH;
        byte[] rgbHwc = new byte[hw * 3];
        for (int i = 0; i < hw; i++)
        {
            rgbHwc[i * 3 + 0] = FloatToByte(rgbChw[0 * hw + i]);
            rgbHwc[i * 3 + 1] = FloatToByte(rgbChw[1 * hw + i]);
            rgbHwc[i * 3 + 2] = FloatToByte(rgbChw[2 * hw + i]);
        }

        byte[] pngBytes = NativePngWriter.EncodeRgbPngBytes(outW, outH, rgbHwc);
        sw.Stop();

        return new NativeGenerateBytesResult
        {
            PngBytes = pngBytes,
            Width = outW,
            Height = outH,
            ElapsedMs = sw.ElapsedMilliseconds,
            Seed = seed,
            LoadedSource = loaded.SourcePath
        };
    }

    /// <summary>Generates a PNG image natively in .NET 10 C# from a trained project or single-file HavenBundle .safetensors.</summary>
    public static Task<NativeGenerateResult> GenerateAsync(
        GenerateImageOptions options,
        IProgress<string>? log = null,
        CancellationToken ct = default) =>
        Task.Run(() => Generate(options, log, ct), ct);

    public static NativeGenerateResult Generate(
        GenerateImageOptions options,
        IProgress<string>? log = null,
        CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(options);
        var loaded = LoadModel(options.ProjectDirectory, options.DitCheckpointPath, log);
        var bytesRes = GeneratePngBytes(
            loaded,
            options.Prompt,
            options.NegativePrompt,
            options.Steps,
            options.CfgScale,
            options.Resolution,
            options.Seed,
            log,
            ct,
            width: options.Width,
            height: options.Height);

        string rawInput = Path.GetFullPath(options.ProjectDirectory);
        string baseDir = File.Exists(rawInput) ? (Path.GetDirectoryName(rawInput) ?? Environment.CurrentDirectory) : rawInput;
        string outDir = Directory.Exists(Path.Combine(baseDir, "out")) ? Path.Combine(baseDir, "out") : baseDir;
        string outPng = string.IsNullOrWhiteSpace(options.OutputImagePath)
            ? Path.Combine(outDir, "generated", $"gen_{DateTime.Now:yyyyMMdd_HHmmss}_s{options.Seed}.png")
            : Path.GetFullPath(options.OutputImagePath);

        string? parent = Path.GetDirectoryName(outPng);
        if (!string.IsNullOrEmpty(parent)) Directory.CreateDirectory(parent);
        string tmp = $"{outPng}.tmp.{Guid.NewGuid():N}";
        try
        {
            File.WriteAllBytes(tmp, bytesRes.PngBytes);
            File.Move(tmp, outPng, overwrite: true);
        }
        catch
        {
            try { if (File.Exists(tmp)) File.Delete(tmp); } catch { }
            throw;
        }

        log?.Report($"[Native C#] Saved {outPng} ({bytesRes.Width}x{bytesRes.Height}) in {bytesRes.ElapsedMs} ms (Zero Python!)");
        return new NativeGenerateResult
        {
            OutputImagePath = outPng,
            Width = bytesRes.Width,
            Height = bytesRes.Height,
            ElapsedMs = bytesRes.ElapsedMs,
            LoadedSource = loaded.SourcePath
        };
    }

    // ==================== 1. CLEAN-ROOM TEXT TRANSFORMER ====================

    private static float[] RunTextEncoder(TensorStore store, TextParams cfg, int[] tokenIds, bool[] mask)
    {
        int t = tokenIds.Length;
        int d = cfg.HiddenDim;
        float[] tokEmbW = store.GetData("token_emb.weight");
        float[] posEmb = store.GetData("pos_emb");

        float[] h = new float[t * d];
        for (int i = 0; i < t; i++)
        {
            int id = Math.Clamp(tokenIds[i], 0, cfg.VocabSize - 1);
            int srcOff = id * d;
            int dstOff = i * d;
            for (int j = 0; j < d; j++)
            {
                h[dstOff + j] = tokEmbW[srcOff + j] + posEmb[dstOff + j];
            }
        }

        // Guard against all-false mask (unmask token 0)
        bool[] safeMask = (bool[])mask.Clone();
        if (!safeMask.Any(m => m)) safeMask[0] = true;

        int hd = d / cfg.NumHeads;
        float scale = 1.0f / MathF.Sqrt(hd);

        for (int l = 0; l < cfg.Depth; l++)
        {
            string pfx = $"encoder.layers.{l}";
            float[] norm1 = LayerNormAffine(h, t, d, store.GetData($"{pfx}.norm1.weight"), store.GetData($"{pfx}.norm1.bias"));

            float[] inW = store.GetData($"{pfx}.self_attn.in_proj_weight");
            float[] inB = store.GetData($"{pfx}.self_attn.in_proj_bias");
            float[] qkv = Linear(norm1, t, d, inW, inB, 3 * d);

            float[] attnOut = new float[t * d];
            Parallel.For(0, cfg.NumHeads, head =>
            {
                int hOff = head * hd;
                float[] scores = new float[t];
                for (int qi = 0; qi < t; qi++)
                {
                    int qBase = qi * 3 * d + hOff;
                    float maxS = float.NegativeInfinity;
                    for (int ki = 0; ki < t; ki++)
                    {
                        if (!safeMask[ki]) { scores[ki] = float.NegativeInfinity; continue; }
                        int kBase = ki * 3 * d + d + hOff;
                        float s = DotSpan(qkv.AsSpan(qBase, hd), qkv.AsSpan(kBase, hd)) * scale;
                        scores[ki] = s;
                        if (s > maxS) maxS = s;
                    }
                    float sumExp = 0f;
                    for (int ki = 0; ki < t; ki++)
                    {
                        if (float.IsNegativeInfinity(scores[ki])) { scores[ki] = 0f; continue; }
                        scores[ki] = MathF.Exp(scores[ki] - maxS);
                        sumExp += scores[ki];
                    }
                    float inv = sumExp > 0f ? 1f / sumExp : 0f;
                    int outBase = qi * d + hOff;
                    Span<float> outSlice = attnOut.AsSpan(outBase, hd);
                    for (int ki = 0; ki < t; ki++)
                    {
                        float w = scores[ki] * inv;
                        if (w == 0f) continue;
                        AxpySpan(outSlice, qkv.AsSpan(ki * 3 * d + 2 * d + hOff, hd), w);
                    }
                }
            });

            float[] proj = Linear(attnOut, t, d, store.GetData($"{pfx}.self_attn.out_proj.weight"), store.GetData($"{pfx}.self_attn.out_proj.bias"), d);
            AddInPlace(h, proj);

            float[] norm2 = LayerNormAffine(h, t, d, store.GetData($"{pfx}.norm2.weight"), store.GetData($"{pfx}.norm2.bias"));
            var (l1W, l1Shape) = store.Get($"{pfx}.linear1.weight");
            int ffnDim = (int)l1Shape[0];
            float[] ff = Linear(norm2, t, d, l1W, store.GetData($"{pfx}.linear1.bias"), ffnDim);
            GeluInPlace(ff);
            float[] ff2 = Linear(ff, t, ffnDim, store.GetData($"{pfx}.linear2.weight"), store.GetData($"{pfx}.linear2.bias"), d);
            AddInPlace(h, ff2);
        }

        return LayerNormAffine(h, t, d, store.GetData("final_norm.weight"), store.GetData("final_norm.bias"));
    }

    // ==================== 2. HAVEN DiT FORWARD PASS ====================

    private static float[] RunDitForward(
        TensorStore store, DitParams cfg, float[] xLatent, int hLat, int wLat,
        float timestep, float[] textEmb, bool[] textMask)
    {
        int p = cfg.PatchSize;
        int c = cfg.LatentChannels;
        int d = cfg.HiddenDim;
        int hd = d / cfg.NumHeads;
        int gh = hLat / p;
        int gw = wLat / p;
        int nTok = gh * gw;
        int patchDim = c * p * p;
        int nTxt = textMask.Length;

        // 1. Patchify [C, H, W] -> [N, C*P*P]
        float[] patches = new float[nTok * patchDim];
        for (int py = 0; py < gh; py++)
        {
            for (int px = 0; px < gw; px++)
            {
                int tokIdx = py * gw + px;
                int dst = tokIdx * patchDim;
                int k = 0;
                for (int ch = 0; ch < c; ch++)
                {
                    int chOff = ch * hLat * wLat;
                    for (int dy = 0; dy < p; dy++)
                    {
                        int rowOff = chOff + (py * p + dy) * wLat + px * p;
                        for (int dx = 0; dx < p; dx++)
                        {
                            patches[dst + k++] = xLatent[rowOff + dx];
                        }
                    }
                }
            }
        }

        float[] h = Linear(patches, nTok, patchDim, store.GetData("patch_embed.weight"), store.GetData("patch_embed.bias"), d);

        // 2. Sinusoidal Timestep Embedder (t * 1000.0 -> 256 -> D -> SiLU -> D)
        float[] sinEmb = BuildSinusoidalTimestep(timestep, 256);
        float[] t0 = Linear(sinEmb, 1, 256, store.GetData("t_embedder.mlp.0.weight"), store.GetData("t_embedder.mlp.0.bias"), d);
        SiluInPlace(t0);
        float[] tEmb = Linear(t0, 1, d, store.GetData("t_embedder.mlp.2.weight"), store.GetData("t_embedder.mlp.2.bias"), d);

        // 3. Text projection [Ntxt, Dtxt] -> [Ntxt, D]
        float[] ctx = Linear(textEmb, nTxt, cfg.TextDim, store.GetData("text_proj.weight"), store.GetData("text_proj.bias"), d);
        bool[] safeMask = (bool[])textMask.Clone();
        if (!safeMask.Any(m => m)) safeMask[0] = true;

        // 4. 2D Axial RoPE tables [nTok, hd/2]
        var (ropeCos, ropeSin) = Build2dRope(gh, gw, hd, cfg.RopeTheta);
        float attnScale = 1.0f / MathF.Sqrt(hd);

        // 5. Transformer Blocks
        float[] tSilu = (float[])tEmb.Clone();
        SiluInPlace(tSilu);

        for (int l = 0; l < cfg.Depth; l++)
        {
            string pfx = $"blocks.{l}";
            float[] mod = Linear(tSilu, 1, d, store.GetData($"{pfx}.adaLN_modulation.1.weight"), store.GetData($"{pfx}.adaLN_modulation.1.bias"), 6 * d);
            ReadOnlySpan<float> shiftMsa = mod.AsSpan(0 * d, d);
            ReadOnlySpan<float> scaleMsa = mod.AsSpan(1 * d, d);
            ReadOnlySpan<float> gateMsa  = mod.AsSpan(2 * d, d);
            ReadOnlySpan<float> shiftMlp = mod.AsSpan(3 * d, d);
            ReadOnlySpan<float> scaleMlp = mod.AsSpan(4 * d, d);
            ReadOnlySpan<float> gateMlp  = mod.AsSpan(5 * d, d);

            // Self-Attention2D with QK-RMSNorm + 2D Axial RoPE
            float[] hNorm1 = LayerNormModulate(h, nTok, d, shiftMsa, scaleMsa);
            float[] q = LinearNoBias(hNorm1, nTok, d, store.GetData($"{pfx}.self_attn.q_proj.weight"), d);
            float[] k = LinearNoBias(hNorm1, nTok, d, store.GetData($"{pfx}.self_attn.k_proj.weight"), d);
            float[] v = LinearNoBias(hNorm1, nTok, d, store.GetData($"{pfx}.self_attn.v_proj.weight"), d);
            ApplyHeadRmsNormAndRope(q, nTok, cfg.NumHeads, hd, store.GetData($"{pfx}.self_attn.q_norm.weight"), ropeCos, ropeSin);
            ApplyHeadRmsNormAndRope(k, nTok, cfg.NumHeads, hd, store.GetData($"{pfx}.self_attn.k_norm.weight"), ropeCos, ropeSin);

            float[] sa = MultiHeadAttention(q, k, v, nTok, nTok, cfg.NumHeads, hd, attnScale, null);
            float[] saOut = LinearNoBias(sa, nTok, d, store.GetData($"{pfx}.self_attn.o_proj.weight"), d);
            AddGatedInPlace(h, saOut, nTok, d, gateMsa);

            // Cross-Attention with QK-RMSNorm
            float[] hNormC = LayerNormNoAffine(h, nTok, d);
            float[] cq = LinearNoBias(hNormC, nTok, d, store.GetData($"{pfx}.cross_attn.q_proj.weight"), d);
            float[] ck = LinearNoBias(ctx, nTxt, d, store.GetData($"{pfx}.cross_attn.k_proj.weight"), d);
            float[] cv = LinearNoBias(ctx, nTxt, d, store.GetData($"{pfx}.cross_attn.v_proj.weight"), d);
            ApplyHeadRmsNorm(cq, nTok, cfg.NumHeads, hd, store.GetData($"{pfx}.cross_attn.q_norm.weight"));
            ApplyHeadRmsNorm(ck, nTxt, cfg.NumHeads, hd, store.GetData($"{pfx}.cross_attn.k_norm.weight"));

            float[] ca = MultiHeadAttention(cq, ck, cv, nTok, nTxt, cfg.NumHeads, hd, attnScale, safeMask);
            float[] caOut = LinearNoBias(ca, nTok, d, store.GetData($"{pfx}.cross_attn.o_proj.weight"), d);
            AddInPlace(h, caOut);

            // SwiGLU FFN
            float[] hNorm2 = LayerNormModulate(h, nTok, d, shiftMlp, scaleMlp);
            float[] fGate = LinearNoBias(hNorm2, nTok, d, store.GetData($"{pfx}.ffn.w_gate.weight"), cfg.SwiGluDim);
            float[] fUp = LinearNoBias(hNorm2, nTok, d, store.GetData($"{pfx}.ffn.w_up.weight"), cfg.SwiGluDim);
            for (int i = 0; i < fGate.Length; i++)
            {
                float g = fGate[i];
                fGate[i] = (g / (1.0f + MathF.Exp(-g))) * fUp[i];
            }
            float[] fOut = LinearNoBias(fGate, nTok, cfg.SwiGluDim, store.GetData($"{pfx}.ffn.w_down.weight"), d);
            AddGatedInPlace(h, fOut, nTok, d, gateMlp);
        }

        // 6. FinalLayer + Unpatchify
        float[] fMod = Linear(tSilu, 1, d, store.GetData("final_layer.adaLN_modulation.1.weight"), store.GetData("final_layer.adaLN_modulation.1.bias"), 2 * d);
        float[] hFinal = LayerNormModulate(h, nTok, d, fMod.AsSpan(0, d), fMod.AsSpan(d, d));
        float[] outTokens = Linear(hFinal, nTok, d, store.GetData("final_layer.linear.weight"), store.GetData("final_layer.linear.bias"), patchDim);

        float[] velocity = new float[c * hLat * wLat];
        for (int py = 0; py < gh; py++)
        {
            for (int px = 0; px < gw; px++)
            {
                int src = (py * gw + px) * patchDim;
                int k = 0;
                for (int ch = 0; ch < c; ch++)
                {
                    int chOff = ch * hLat * wLat;
                    for (int dy = 0; dy < p; dy++)
                    {
                        int rowOff = chOff + (py * p + dy) * wLat + px * p;
                        for (int dx = 0; dx < p; dx++)
                        {
                            velocity[rowOff + dx] = outTokens[src + k++];
                        }
                    }
                }
            }
        }
        return velocity;
    }

    // ==================== 3. CLEAN-ROOM VAE DECODER ====================

    private static float[] RunVaeDecode(TensorStore store, VaeParams cfg, float[] zScaled, int h, int w)
    {
        float invScale = 1.0f / MathF.Max(1e-6f, cfg.ScalingFactor);
        float[] z = new float[zScaled.Length];
        for (int i = 0; i < z.Length; i++) z[i] = zScaled[i] * invScale;

        int[] revMults = cfg.DownsampleFactor == 4 ? [4, 2, 1] : [4, 4, 2, 1];
        int bc = cfg.BaseChannels;
        int ch = bc * revMults[0];

        float[] x = Conv2d(z, cfg.LatentChannels, h, w, store.GetData("post_quant_conv.weight"), store.GetData("post_quant_conv.bias"), ch, kernel: 1, pad: 0);

        int idx = 0;
        x = RunVaeResBlock(store, $"decoder.{idx++}", x, ch, ch, h, w);
        x = RunVaeMidAttention(store, $"decoder.{idx++}", x, ch, h, w);
        x = RunVaeResBlock(store, $"decoder.{idx++}", x, ch, ch, h, w);

        for (int s = 0; s < revMults.Length; s++)
        {
            int outCh = bc * revMults[s];
            x = RunVaeResBlock(store, $"decoder.{idx++}", x, ch, outCh, h, w);
            ch = outCh;
            x = RunVaeResBlock(store, $"decoder.{idx++}", x, ch, ch, h, w);

            if (s < revMults.Length - 1)
            {
                idx++; // nn.Upsample has no weights
                x = UpsampleNearest2x(x, ch, h, w);
                h *= 2;
                w *= 2;
                x = Conv2d(x, ch, h, w, store.GetData($"decoder.{idx}.weight"), store.GetData($"decoder.{idx}.bias"), ch, kernel: 3, pad: 1);
                idx++;
            }
        }

        x = GroupNorm(x, ch, h, w, store.GetData($"decoder.{idx}.weight"), store.GetData($"decoder.{idx}.bias"));
        idx++;
        SiluInPlace(x);
        idx++; // nn.SiLU has no weights
        x = Conv2d(x, ch, h, w, store.GetData($"decoder.{idx}.weight"), store.GetData($"decoder.{idx}.bias"), 3, kernel: 3, pad: 1);
        return x;
    }

    private static float[] RunVaeResBlock(TensorStore store, string pfx, float[] x, int inCh, int outCh, int h, int w)
    {
        float[] h1 = GroupNorm(x, inCh, h, w, store.GetData($"{pfx}.norm1.weight"), store.GetData($"{pfx}.norm1.bias"));
        SiluInPlace(h1);
        h1 = Conv2d(h1, inCh, h, w, store.GetData($"{pfx}.conv1.weight"), store.GetData($"{pfx}.conv1.bias"), outCh, kernel: 3, pad: 1);

        float[] h2 = GroupNorm(h1, outCh, h, w, store.GetData($"{pfx}.norm2.weight"), store.GetData($"{pfx}.norm2.bias"));
        SiluInPlace(h2);
        h2 = Conv2d(h2, outCh, h, w, store.GetData($"{pfx}.conv2.weight"), store.GetData($"{pfx}.conv2.bias"), outCh, kernel: 3, pad: 1);

        float[] skip = inCh == outCh
            ? x
            : Conv2d(x, inCh, h, w, store.GetData($"{pfx}.skip.weight"), store.GetData($"{pfx}.skip.bias"), outCh, kernel: 1, pad: 0);

        AddInPlace(h2, skip);
        return h2;
    }

    private static float[] RunVaeMidAttention(TensorStore store, string pfx, float[] x, int ch, int h, int w)
    {
        int hw = h * w;
        float[] xn = GroupNorm(x, ch, h, w, store.GetData($"{pfx}.norm.weight"), store.GetData($"{pfx}.norm.bias"));
        float[] qkv = Conv2d(xn, ch, h, w, store.GetData($"{pfx}.qkv.weight"), store.GetData($"{pfx}.qkv.bias"), ch * 3, kernel: 1, pad: 0);

        // Layout in qkv: [3*ch, hw]; transpose Q, K, V to [hw, ch] for fast DotSpan
        float[] q = new float[hw * ch];
        float[] k = new float[hw * ch];
        float[] v = new float[hw * ch];
        for (int c = 0; c < ch; c++)
        {
            for (int i = 0; i < hw; i++)
            {
                q[i * ch + c] = qkv[(0 * ch + c) * hw + i];
                k[i * ch + c] = qkv[(1 * ch + c) * hw + i];
                v[i * ch + c] = qkv[(2 * ch + c) * hw + i];
            }
        }

        float scale = 1.0f / MathF.Sqrt(ch);
        float[] attnHwC = MultiHeadAttention(q, k, v, hw, hw, 1, ch, scale, null);

        float[] attnChw = new float[ch * hw];
        for (int i = 0; i < hw; i++)
            for (int c = 0; c < ch; c++)
                attnChw[c * hw + i] = attnHwC[i * ch + c];

        float[] proj = Conv2d(attnChw, ch, h, w, store.GetData($"{pfx}.proj.weight"), store.GetData($"{pfx}.proj.bias"), ch, kernel: 1, pad: 0);
        AddInPlace(proj, x);
        return proj;
    }

    // ==================== SIMD MATH PRIMITIVES ====================

    private static float DotSpan(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        int len = a.Length;
        int vecLen = Vector<float>.Count;
        int i = 0;
        Vector<float> acc = Vector<float>.Zero;
        while (i <= len - vecLen)
        {
            acc += new Vector<float>(a.Slice(i, vecLen)) * new Vector<float>(b.Slice(i, vecLen));
            i += vecLen;
        }
        float sum = Vector.Sum(acc);
        for (; i < len; i++) sum += a[i] * b[i];
        return sum;
    }

    private static void AxpySpan(Span<float> dst, ReadOnlySpan<float> src, float scale)
    {
        int len = dst.Length;
        int vecLen = Vector<float>.Count;
        int i = 0;
        if (len >= vecLen)
        {
            var vScale = new Vector<float>(scale);
            while (i <= len - vecLen)
            {
                var vDst = new Vector<float>(dst.Slice(i, vecLen));
                var vSrc = new Vector<float>(src.Slice(i, vecLen));
                (vDst + vSrc * vScale).CopyTo(dst.Slice(i, vecLen));
                i += vecLen;
            }
        }
        for (; i < len; i++) dst[i] += scale * src[i];
    }

    private static float[] Linear(float[] x, int rows, int inDim, float[] w, float[] bias, int outDim)
    {
        float[] y = new float[rows * outDim];
        if (rows >= 4)
        {
            Parallel.For(0, rows, r =>
            {
                ReadOnlySpan<float> xRow = x.AsSpan(r * inDim, inDim);
                int yOff = r * outDim;
                for (int o = 0; o < outDim; o++)
                {
                    y[yOff + o] = bias[o] + DotSpan(xRow, w.AsSpan(o * inDim, inDim));
                }
            });
        }
        else
        {
            Parallel.For(0, outDim, o =>
            {
                ReadOnlySpan<float> wRow = w.AsSpan(o * inDim, inDim);
                float b = bias[o];
                for (int r = 0; r < rows; r++)
                {
                    y[r * outDim + o] = b + DotSpan(x.AsSpan(r * inDim, inDim), wRow);
                }
            });
        }
        return y;
    }

    private static float[] LinearNoBias(float[] x, int rows, int inDim, float[] w, int outDim)
    {
        float[] y = new float[rows * outDim];
        Parallel.For(0, rows, r =>
        {
            ReadOnlySpan<float> xRow = x.AsSpan(r * inDim, inDim);
            int yOff = r * outDim;
            for (int o = 0; o < outDim; o++)
            {
                y[yOff + o] = DotSpan(xRow, w.AsSpan(o * inDim, inDim));
            }
        });
        return y;
    }

    private static float[] Conv2d(float[] x, int inCh, int h, int w, float[] weight, float[] bias, int outCh, int kernel, int pad)
    {
        int hw = h * w;
        float[] y = new float[outCh * hw];
        if (kernel == 1 && pad == 0)
        {
            // Transpose [inCh, hw] -> [hw, inCh] once so every output channel/pixel is a SIMD Vector<float> dot product
            float[] xHwC = new float[hw * inCh];
            for (int ic = 0; ic < inCh; ic++)
            {
                int srcBase = ic * hw;
                for (int p = 0; p < hw; p++) xHwC[p * inCh + ic] = x[srcBase + p];
            }
            Parallel.For(0, outCh, oc =>
            {
                float b = bias[oc];
                int yBase = oc * hw;
                ReadOnlySpan<float> wRow = weight.AsSpan(oc * inCh, inCh);
                for (int p = 0; p < hw; p++)
                {
                    y[yBase + p] = b + DotSpan(xHwC.AsSpan(p * inCh, inCh), wRow);
                }
            });
            return y;
        }

        // Fast im2col [hw, inCh * k * k] + SIMD Vector<float> GEMM against weight [outCh, inCh * k * k]
        int kk = kernel * kernel;
        int colDim = inCh * kk;
        float[] col = new float[hw * colDim];
        Parallel.For(0, h, oy =>
        {
            for (int ox = 0; ox < w; ox++)
            {
                int colBase = (oy * w + ox) * colDim;
                for (int ic = 0; ic < inCh; ic++)
                {
                    int xCh = ic * hw;
                    int dstIc = colBase + ic * kk;
                    for (int ky = 0; ky < kernel; ky++)
                    {
                        int iy = oy + ky - pad;
                        if ((uint)iy >= (uint)h) continue;
                        int xRow = xCh + iy * w;
                        int dstRow = dstIc + ky * kernel;
                        for (int kx = 0; kx < kernel; kx++)
                        {
                            int ix = ox + kx - pad;
                            if ((uint)ix >= (uint)w) continue;
                            col[dstRow + kx] = x[xRow + ix];
                        }
                    }
                }
            }
        });

        Parallel.For(0, outCh, oc =>
        {
            float b = bias[oc];
            int yBase = oc * hw;
            ReadOnlySpan<float> wRow = weight.AsSpan(oc * colDim, colDim);
            for (int p = 0; p < hw; p++)
            {
                y[yBase + p] = b + DotSpan(col.AsSpan(p * colDim, colDim), wRow);
            }
        });
        return y;
    }

    private static float[] GroupNorm(float[] x, int ch, int h, int w, float[] gamma, float[] beta)
    {
        int groups = 32;
        while (groups > 1 && ch % groups != 0) groups /= 2;
        int cPerG = ch / groups;
        int hw = h * w;
        int groupElems = cPerG * hw;
        float[] y = new float[x.Length];

        Parallel.For(0, groups, g =>
        {
            int cStart = g * cPerG;
            double mean = 0.0;
            for (int c = 0; c < cPerG; c++)
            {
                int off = (cStart + c) * hw;
                for (int i = 0; i < hw; i++) mean += x[off + i];
            }
            mean /= groupElems;

            double var = 0.0;
            for (int c = 0; c < cPerG; c++)
            {
                int off = (cStart + c) * hw;
                for (int i = 0; i < hw; i++)
                {
                    double diff = x[off + i] - mean;
                    var += diff * diff;
                }
            }
            float invStd = (float)(1.0 / Math.Sqrt(var / groupElems + 1e-6));
            float meanF = (float)mean;

            for (int c = 0; c < cPerG; c++)
            {
                int ci = cStart + c;
                float gam = gamma[ci];
                float bet = beta[ci];
                int off = ci * hw;
                for (int i = 0; i < hw; i++)
                {
                    y[off + i] = ((x[off + i] - meanF) * invStd) * gam + bet;
                }
            }
        });
        return y;
    }

    private static float[] UpsampleNearest2x(float[] x, int ch, int h, int w)
    {
        int nh = h * 2, nw = w * 2;
        float[] y = new float[ch * nh * nw];
        for (int c = 0; c < ch; c++)
        {
            int srcC = c * h * w;
            int dstC = c * nh * nw;
            for (int oy = 0; oy < nh; oy++)
            {
                int iy = oy >> 1;
                for (int ox = 0; ox < nw; ox++)
                {
                    y[dstC + oy * nw + ox] = x[srcC + iy * w + (ox >> 1)];
                }
            }
        }
        return y;
    }

    private static float[] MultiHeadAttention(float[] q, float[] k, float[] v, int qLen, int kvLen, int numHeads, int hd, float scale, bool[]? kvMask)
    {
        int d = numHeads * hd;
        float[] outBuf = new float[qLen * d];
        Parallel.For(0, numHeads, head =>
        {
            int hOff = head * hd;
            float[] scores = new float[kvLen];
            for (int qi = 0; qi < qLen; qi++)
            {
                int qBase = qi * d + hOff;
                float maxS = float.NegativeInfinity;
                for (int ki = 0; ki < kvLen; ki++)
                {
                    if (kvMask is not null && !kvMask[ki]) { scores[ki] = float.NegativeInfinity; continue; }
                    float s = DotSpan(q.AsSpan(qBase, hd), k.AsSpan(ki * d + hOff, hd)) * scale;
                    scores[ki] = s;
                    if (s > maxS) maxS = s;
                }
                float sumExp = 0f;
                for (int ki = 0; ki < kvLen; ki++)
                {
                    if (float.IsNegativeInfinity(scores[ki])) { scores[ki] = 0f; continue; }
                    scores[ki] = MathF.Exp(scores[ki] - maxS);
                    sumExp += scores[ki];
                }
                float inv = sumExp > 0f ? 1f / sumExp : 0f;
                int outBase = qi * d + hOff;
                Span<float> outSlice = outBuf.AsSpan(outBase, hd);
                for (int ki = 0; ki < kvLen; ki++)
                {
                    float wt = scores[ki] * inv;
                    if (wt == 0f) continue;
                    AxpySpan(outSlice, v.AsSpan(ki * d + hOff, hd), wt);
                }
            }
        });
        return outBuf;
    }

    private static (float[] Cos, float[] Sin) Build2dRope(int gh, int gw, int hd, float theta)
    {
        int half = hd / 2;
        int quarter = half / 2;
        float[] freqs = new float[quarter];
        for (int i = 0; i < quarter; i++)
        {
            freqs[i] = 1.0f / MathF.Pow(theta, (2.0f * i) / half);
        }
        int n = gh * gw;
        float[] cos = new float[n * half];
        float[] sin = new float[n * half];
        for (int y = 0; y < gh; y++)
        {
            for (int x = 0; x < gw; x++)
            {
                int off = (y * gw + x) * half;
                for (int i = 0; i < quarter; i++)
                {
                    float ay = y * freqs[i];
                    cos[off + i] = MathF.Cos(ay);
                    sin[off + i] = MathF.Sin(ay);
                    float ax = x * freqs[i];
                    cos[off + quarter + i] = MathF.Cos(ax);
                    sin[off + quarter + i] = MathF.Sin(ax);
                }
            }
        }
        return (cos, sin);
    }

    private static void ApplyHeadRmsNormAndRope(float[] x, int nTok, int numHeads, int hd, float[] normW, float[] cos, float[] sin)
    {
        int d = numHeads * hd;
        int half = hd / 2;
        Parallel.For(0, nTok, t =>
        {
            int rOff = t * half;
            for (int h = 0; h < numHeads; h++)
            {
                int off = t * d + h * hd;
                float sq = 0f;
                for (int j = 0; j < hd; j++) { float v = x[off + j]; sq += v * v; }
                float inv = 1.0f / MathF.Sqrt(sq / hd + 1e-6f);
                for (int j = 0; j < half; j++)
                {
                    float x0 = x[off + 2 * j] * inv * normW[2 * j];
                    float x1 = x[off + 2 * j + 1] * inv * normW[2 * j + 1];
                    float c = cos[rOff + j];
                    float s = sin[rOff + j];
                    x[off + 2 * j] = x0 * c - x1 * s;
                    x[off + 2 * j + 1] = x0 * s + x1 * c;
                }
            }
        });
    }

    private static void ApplyHeadRmsNorm(float[] x, int nTok, int numHeads, int hd, float[] normW)
    {
        int d = numHeads * hd;
        Parallel.For(0, nTok, t =>
        {
            for (int h = 0; h < numHeads; h++)
            {
                int off = t * d + h * hd;
                float sq = 0f;
                for (int j = 0; j < hd; j++) { float v = x[off + j]; sq += v * v; }
                float inv = 1.0f / MathF.Sqrt(sq / hd + 1e-6f);
                for (int j = 0; j < hd; j++) x[off + j] = x[off + j] * inv * normW[j];
            }
        });
    }

    private static float[] LayerNormAffine(float[] x, int rows, int d, float[] gamma, float[] beta)
    {
        float[] y = new float[x.Length];
        for (int r = 0; r < rows; r++)
        {
            int off = r * d;
            float mean = 0f;
            for (int j = 0; j < d; j++) mean += x[off + j];
            mean /= d;
            float var = 0f;
            for (int j = 0; j < d; j++) { float diff = x[off + j] - mean; var += diff * diff; }
            float inv = 1.0f / MathF.Sqrt(var / d + 1e-5f);
            for (int j = 0; j < d; j++) y[off + j] = ((x[off + j] - mean) * inv) * gamma[j] + beta[j];
        }
        return y;
    }

    private static float[] LayerNormNoAffine(float[] x, int rows, int d)
    {
        float[] y = new float[x.Length];
        for (int r = 0; r < rows; r++)
        {
            int off = r * d;
            float mean = 0f;
            for (int j = 0; j < d; j++) mean += x[off + j];
            mean /= d;
            float var = 0f;
            for (int j = 0; j < d; j++) { float diff = x[off + j] - mean; var += diff * diff; }
            float inv = 1.0f / MathF.Sqrt(var / d + 1e-6f);
            for (int j = 0; j < d; j++) y[off + j] = (x[off + j] - mean) * inv;
        }
        return y;
    }

    private static float[] LayerNormModulate(float[] x, int rows, int d, ReadOnlySpan<float> shift, ReadOnlySpan<float> scale)
    {
        float[] y = new float[x.Length];
        for (int r = 0; r < rows; r++)
        {
            int off = r * d;
            float mean = 0f;
            for (int j = 0; j < d; j++) mean += x[off + j];
            mean /= d;
            float var = 0f;
            for (int j = 0; j < d; j++) { float diff = x[off + j] - mean; var += diff * diff; }
            float inv = 1.0f / MathF.Sqrt(var / d + 1e-6f);
            for (int j = 0; j < d; j++) y[off + j] = ((x[off + j] - mean) * inv) * (1.0f + scale[j]) + shift[j];
        }
        return y;
    }

    private static float[] BuildSinusoidalTimestep(float t, int freqDim)
    {
        int half = freqDim / 2;
        float[] emb = new float[freqDim];
        float tScaled = t * 1000.0f;
        float logMax = MathF.Log(10000.0f);
        for (int i = 0; i < half; i++)
        {
            float freq = MathF.Exp(-logMax * i / half);
            float arg = tScaled * freq;
            emb[i] = MathF.Cos(arg);
            emb[half + i] = MathF.Sin(arg);
        }
        return emb;
    }

    private static void SiluInPlace(float[] x)
    {
        for (int i = 0; i < x.Length; i++) x[i] = x[i] / (1.0f + MathF.Exp(-x[i]));
    }

    private static void GeluInPlace(float[] x)
    {
        const float InvSqrt2 = 0.7071067811865475f;
        for (int i = 0; i < x.Length; i++)
        {
            // Fast exact erf-based GELU matching PyTorch nn.GELU()
            float v = x[i];
            x[i] = 0.5f * v * (1.0f + ErfApprox(v * InvSqrt2));
        }
    }

    private static float ErfApprox(float x)
    {
        float sign = x < 0 ? -1f : 1f;
        x = MathF.Abs(x);
        float t = 1.0f / (1.0f + 0.3275911f * x);
        float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * MathF.Exp(-x * x));
        return sign * y;
    }

    private static void AddInPlace(float[] dst, float[] add)
    {
        int len = dst.Length;
        int vecLen = Vector<float>.Count;
        int i = 0;
        while (i <= len - vecLen)
        {
            (new Vector<float>(dst, i) + new Vector<float>(add, i)).CopyTo(dst, i);
            i += vecLen;
        }
        for (; i < len; i++) dst[i] += add[i];
    }

    private static void AddGatedInPlace(float[] dst, float[] add, int rows, int d, ReadOnlySpan<float> gate)
    {
        int vecLen = Vector<float>.Count;
        for (int r = 0; r < rows; r++)
        {
            int off = r * d;
            int j = 0;
            while (j <= d - vecLen)
            {
                var vDst = new Vector<float>(dst, off + j);
                var vAdd = new Vector<float>(add, off + j);
                var vGate = new Vector<float>(gate.Slice(j, vecLen));
                (vDst + vAdd * vGate).CopyTo(dst, off + j);
                j += vecLen;
            }
            for (; j < d; j++) dst[off + j] += gate[j] * add[off + j];
        }
    }

    private static float[] SampleGaussianNoise(int count, int seed)
    {
        var rng = new Random(seed);
        float[] z = new float[count];
        for (int i = 0; i < count; i += 2)
        {
            double u1 = Math.Max(1e-12, 1.0 - rng.NextDouble());
            double u2 = 1.0 - rng.NextDouble();
            double mag = Math.Sqrt(-2.0 * Math.Log(u1));
            z[i] = (float)(mag * Math.Cos(2.0 * Math.PI * u2));
            if (i + 1 < count) z[i + 1] = (float)(mag * Math.Sin(2.0 * Math.PI * u2));
        }
        return z;
    }

    private static byte FloatToByte(float v) => (byte)Math.Clamp((int)MathF.Round((Math.Clamp(v, -1f, 1f) + 1f) * 127.5f), 0, 255);

    private static DitParams ParseDitParams(Dictionary<string, string> meta, JsonElement root)
    {
        JsonElement src = root;
        using JsonDocument? mdoc = meta.TryGetValue("haven_dit.config_json", out string? j) ? JsonDocument.Parse(j) : null;
        if (mdoc is not null) src = mdoc.RootElement;

        return new DitParams(
            GetInt(src, "latent_channels", 4),
            GetInt(src, "patch_size", 2),
            GetInt(src, "hidden_dim", 384),
            GetInt(src, "depth", 8),
            GetInt(src, "num_heads", 6),
            GetInt(src, "swiglu_hidden_dim", 1024),
            GetInt(src, "text_dim", 384),
            GetInt(src, "max_text_tokens", 64),
            (float)GetDouble(src, "rope_theta", 10000.0));
    }

    private static TextParams ParseTextParams(Dictionary<string, string> meta, JsonElement root, int vocabFallback, DitParams ditCfg)
    {
        if (meta.TryGetValue("haven_text.config_json", out string? j))
        {
            using var doc = JsonDocument.Parse(j);
            var r = doc.RootElement;
            return new TextParams(
                GetInt(r, "vocab_size", vocabFallback),
                GetInt(r, "hidden_dim", ditCfg.TextDim),
                GetInt(r, "depth", 4),
                GetInt(r, "num_heads", 6),
                GetInt(r, "max_tokens", ditCfg.MaxTextTokens));
        }
        return new TextParams(
            vocabFallback,
            GetInt(root, "cleanroom_text_dim", ditCfg.TextDim),
            GetInt(root, "cleanroom_text_depth", 4),
            GetInt(root, "cleanroom_text_heads", 6),
            ditCfg.MaxTextTokens);
    }

    private static VaeParams ParseVaeParams(Dictionary<string, string> vaeMeta, Dictionary<string, string> bundleMeta, JsonElement root, DitParams ditCfg)
    {
        string? cfgJson = vaeMeta.TryGetValue("haven_vae.config_json", out string? vj)
            ? vj
            : (bundleMeta.TryGetValue("haven_vae.config_json", out string? bj) ? bj : null);

        if (cfgJson is not null)
        {
            using var doc = JsonDocument.Parse(cfgJson);
            var r = doc.RootElement;
            return new VaeParams(
                GetInt(r, "latent_channels", ditCfg.LatentChannels),
                GetInt(r, "base_channels", 64),
                GetInt(r, "downsample_factor", 4),
                (float)GetDouble(r, "scaling_factor", 1.0));
        }

        float sf = bundleMeta.TryGetValue("haven_vae.scaling_factor", out string? sfs) && float.TryParse(sfs, System.Globalization.CultureInfo.InvariantCulture, out float parsedSf)
            ? parsedSf
            : 1.0f;

        return new VaeParams(
            ditCfg.LatentChannels,
            GetInt(root, "vae_base_channels", 64),
            GetInt(root, "vae_downsample_factor", 4),
            sf);
    }

    private static int GetInt(JsonElement el, string key, int fallback) =>
        el.TryGetProperty(key, out var v) && v.TryGetInt32(out int res) ? res : fallback;

    private static double GetDouble(JsonElement el, string key, double fallback) =>
        el.TryGetProperty(key, out var v) && v.TryGetDouble(out double res) ? res : fallback;

    private static string? FindNewest(string dir, string suffix, string? exclude = null)
    {
        if (!Directory.Exists(dir)) return null;
        return Directory.EnumerateFiles(dir, $"*{suffix}", SearchOption.AllDirectories)
            .Where(f => exclude is null || !f.EndsWith(exclude, StringComparison.OrdinalIgnoreCase))
            .OrderByDescending(File.GetLastWriteTimeUtc)
            .FirstOrDefault();
    }
}
