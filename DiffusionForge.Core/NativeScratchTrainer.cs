// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-DiffusionForge-Commercial

using System.Diagnostics;
using System.Globalization;
using System.Runtime.Intrinsics.X86;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace DiffusionForge.Core;

// ==================== ZERO-COPY STREAMING .TAR / RAW SAMPLE LOADER ====================

internal sealed class NativeStreamingSampleLoader : IDisposable
{
    private static readonly HashSet<string> ImageExts = new(StringComparer.OrdinalIgnoreCase)
        { ".png", ".jpg", ".jpeg", ".webp", ".bmp" };

    private readonly record struct TarSampleEntry(int ShardIndex, long Offset, int Size, string Caption);

    private readonly List<string> _tarShards = new();
    private readonly List<TarSampleEntry> _tarIndex = new();
    private readonly List<string> _rawFiles = new();
    private readonly Dictionary<int, FileStream> _openShards = new();
    private readonly LinkedList<int> _lruOrder = new();
    private const int MaxOpenShards = 16;

    public int SampleCount => _tarIndex.Count > 0 ? _tarIndex.Count : _rawFiles.Count;
    public bool HasData => SampleCount > 0;

    public NativeStreamingSampleLoader(string? shardsDir, string? rawDir, IProgress<string>? log = null, CancellationToken ct = default)
    {
        if (!string.IsNullOrWhiteSpace(shardsDir))
        {
            string expanded = FoundryPaths.ExpandPath(shardsDir);
            if (Directory.Exists(expanded))
            {
                var tars = Directory.EnumerateFiles(expanded, "*.tar")
                    .OrderBy(p => p, StringComparer.OrdinalIgnoreCase)
                    .ToList();
                if (tars.Count > 0)
                {
                    _tarShards.AddRange(tars);
                    log?.Report($"[Data] Indexing headers across {_tarShards.Count:N0} .tar shards (zero-copy seek, global cross-shard shuffle)...");
                    for (int s = 0; s < _tarShards.Count; s++)
                    {
                        ct.ThrowIfCancellationRequested();
                        IndexTarFile(s, _tarShards[s], ct);
                    }
                    log?.Report($"[Data] Indexed {_tarIndex.Count:N0} samples across {_tarShards.Count:N0} shards for uniform I.I.D. batching.");
                }
            }
        }

        if (_tarIndex.Count == 0 && !string.IsNullOrWhiteSpace(rawDir))
        {
            string expanded = FoundryPaths.ExpandPath(rawDir);
            if (Directory.Exists(expanded))
            {
                foreach (string f in FoundryPaths.SafeEnumerateFiles(expanded)
                             .Where(p => ImageExts.Contains(Path.GetExtension(p)))
                             .OrderBy(p => p, StringComparer.OrdinalIgnoreCase))
                {
                    ct.ThrowIfCancellationRequested();
                    _rawFiles.Add(f);
                }
                if (_rawFiles.Count > 0)
                    log?.Report($"[Data] Indexed {_rawFiles.Count:N0} raw image files from {expanded}.");
            }
        }
    }

    private void IndexTarFile(int shardIdx, string tarPath, CancellationToken ct)
    {
        var imgMap = new Dictionary<string, (long Off, int Size)>(StringComparer.Ordinal);
        var txtMap = new Dictionary<string, string>(StringComparer.Ordinal);

        using var fs = new FileStream(tarPath, FileMode.Open, FileAccess.Read, FileShare.ReadWrite, 4096, FileOptions.RandomAccess);
        long fileLen = fs.Length;
        byte[] hdr = new byte[512];

        while (fs.Position + 512 <= fileLen)
        {
            ct.ThrowIfCancellationRequested();
            if (fs.Read(hdr, 0, 512) != 512) break;
            bool allZero = true;
            for (int i = 0; i < 512; i++) { if (hdr[i] != 0) { allZero = false; break; } }
            if (allZero) break;

            int nameEnd = Array.IndexOf(hdr, (byte)0, 0, 100);
            if (nameEnd < 0) nameEnd = 100;
            string name = Encoding.UTF8.GetString(hdr, 0, nameEnd);
            string sizeStr = Encoding.ASCII.GetString(hdr, 124, 12).Trim('\0', ' ');
            long size = string.IsNullOrEmpty(sizeStr) ? 0 : Convert.ToInt64(sizeStr, 8);
            long dataOff = fs.Position;
            long padded = (size + 511L) & ~511L;
            if (size < 0 || dataOff + size > fileLen) break;

            string ext = Path.GetExtension(name);
            string stem = Path.GetFileNameWithoutExtension(name);
            if (ImageExts.Contains(ext) && size > 0 && size <= int.MaxValue)
            {
                imgMap[stem] = (dataOff, (int)size);
                fs.Seek(Math.Min(fileLen, dataOff + padded), SeekOrigin.Begin);
            }
            else if (ext.Equals(".txt", StringComparison.OrdinalIgnoreCase) && size > 0 && size <= 4 * 1024 * 1024)
            {
                byte[] buf = new byte[size];
                fs.ReadExactly(buf);
                txtMap[stem] = Encoding.UTF8.GetString(buf).Trim();
                long rem = padded - size;
                if (rem > 0 && fs.Position + rem <= fileLen) fs.Seek(rem, SeekOrigin.Current);
            }
            else if (padded > 0)
            {
                fs.Seek(Math.Min(fileLen, dataOff + padded), SeekOrigin.Begin);
            }
        }

        foreach (string key in imgMap.Keys.OrderBy(k => k, StringComparer.Ordinal))
        {
            var (off, sz) = imgMap[key];
            txtMap.TryGetValue(key, out string? cap);
            _tarIndex.Add(new TarSampleEntry(shardIdx, off, sz, cap ?? ""));
        }
    }

    public List<string> SampleCaptions(int count)
    {
        var caps = new List<string>(count);
        if (_tarIndex.Count > 0)
        {
            foreach (var e in _tarIndex)
            {
                if (!string.IsNullOrWhiteSpace(e.Caption)) caps.Add(e.Caption);
                if (caps.Count >= count) break;
            }
        }
        else
        {
            foreach (string f in _rawFiles)
            {
                string txt = Path.ChangeExtension(f, ".txt");
                string c = File.Exists(txt)
                    ? File.ReadAllText(txt).Trim()
                    : Path.GetFileNameWithoutExtension(f).Replace('_', ' ').Replace('-', ' ');
                if (!string.IsNullOrWhiteSpace(c)) caps.Add(c);
                if (caps.Count >= count) break;
            }
        }
        return caps;
    }

    public IEnumerable<(byte[] ImageBytes, string Caption)> EnumerateOnce()
    {
        if (_tarIndex.Count > 0)
        {
            for (int idx = 0; idx < _tarIndex.Count; idx++)
            {
                var e = _tarIndex[idx];
                byte[]? data = ReadTarEntrySafe(e.ShardIndex, e.Offset, e.Size);
                if (data is not null) yield return (data, e.Caption);
            }
        }
        else
        {
            for (int idx = 0; idx < _rawFiles.Count; idx++)
            {
                string f = _rawFiles[idx];
                byte[]? data = null;
                string cap = "";
                try
                {
                    data = File.ReadAllBytes(f);
                    string txt = Path.ChangeExtension(f, ".txt");
                    cap = File.Exists(txt)
                        ? File.ReadAllText(txt).Trim()
                        : Path.GetFileNameWithoutExtension(f).Replace('_', ' ').Replace('-', ' ');
                }
                catch { }
                if (data is not null) yield return (data, cap);
            }
        }
    }

    public IEnumerable<(byte[] ImageBytes, string Caption)> EnumerateShuffledForever(int seed)
    {
        var rng = new Random(seed);
        int n = SampleCount;
        if (n == 0) yield break;
        int[] order = new int[n];
        for (int i = 0; i < n; i++) order[i] = i;

        while (true)
        {
            for (int i = n - 1; i > 0; i--)
            {
                int j = rng.Next(i + 1);
                (order[i], order[j]) = (order[j], order[i]);
            }

            for (int k = 0; k < n; k++)
            {
                int idx = order[k];
                if (_tarIndex.Count > 0)
                {
                    var e = _tarIndex[idx];
                    byte[]? data = ReadTarEntrySafe(e.ShardIndex, e.Offset, e.Size);
                    if (data is not null) yield return (data, e.Caption);
                }
                else
                {
                    string f = _rawFiles[idx];
                    byte[]? data = null;
                    string cap = "";
                    try
                    {
                        data = File.ReadAllBytes(f);
                        string txt = Path.ChangeExtension(f, ".txt");
                        cap = File.Exists(txt)
                            ? File.ReadAllText(txt).Trim()
                            : Path.GetFileNameWithoutExtension(f).Replace('_', ' ').Replace('-', ' ');
                    }
                    catch { }
                    if (data is not null) yield return (data, cap);
                }
            }
        }
    }

    private byte[]? ReadTarEntrySafe(int shardIdx, long offset, int size)
    {
        try
        {
            if (!_openShards.TryGetValue(shardIdx, out var fs))
            {
                while (_openShards.Count >= MaxOpenShards && _lruOrder.First is not null)
                {
                    int evict = _lruOrder.First.Value;
                    _lruOrder.RemoveFirst();
                    if (_openShards.Remove(evict, out var oldFs)) oldFs.Dispose();
                }
                fs = new FileStream(_tarShards[shardIdx], FileMode.Open, FileAccess.Read, FileShare.ReadWrite, 4096, FileOptions.RandomAccess);
                _openShards[shardIdx] = fs;
                _lruOrder.AddLast(shardIdx);
            }
            else
            {
                _lruOrder.Remove(shardIdx);
                _lruOrder.AddLast(shardIdx);
            }

            byte[] buf = new byte[size];
            fs.Position = offset;
            fs.ReadExactly(buf);
            return buf;
        }
        catch
        {
            return null;
        }
    }

    public void Dispose()
    {
        foreach (var fs in _openShards.Values) fs.Dispose();
        _openShards.Clear();
        _lruOrder.Clear();
    }
}

// ==================== 1. NATIVE CLEAN-ROOM KL-VAE (EXACT PYTORCH PARITY) ====================

public sealed class NativeCleanRoomVae
{
    public int InChannels { get; } = 3;
    public int LatentChannels { get; }
    public int BaseChannels { get; }
    public int DownsampleFactor { get; }
    public float ScalingFactor { get; set; } = 1.0f;

    public List<NativeParam> Parameters { get; } = new();
    public long ParameterCount => Parameters.Sum(p => (long)p.Data.Length);

    private sealed class ConvLayer
    {
        public readonly NativeParam Weight, Bias;
        public readonly int InCh, OutCh, Kernel, Stride, Pad;
        public ConvLayer(string pfx, int inCh, int outCh, int k, int stride, int pad, List<NativeParam> list, Random rng)
        {
            InCh = inCh; OutCh = outCh; Kernel = k; Stride = stride; Pad = pad;
            Weight = new NativeParam($"{pfx}.weight", [outCh, inCh, k, k], NativeAutogradMath.InitKaimingConv(outCh, inCh, k, rng), decayWeight: true);
            Bias = new NativeParam($"{pfx}.bias", [outCh], new float[outCh], decayWeight: false);
            list.Add(Weight); list.Add(Bias);
        }
    }

    private sealed class GnLayer
    {
        public readonly NativeParam Weight, Bias;
        public readonly int Ch;
        public GnLayer(string pfx, int ch, List<NativeParam> list)
        {
            Ch = ch;
            Weight = new NativeParam($"{pfx}.weight", [ch], NativeAutogradMath.InitOnes(ch), decayWeight: false);
            Bias = new NativeParam($"{pfx}.bias", [ch], new float[ch], decayWeight: false);
            list.Add(Weight); list.Add(Bias);
        }
    }

    private sealed class ResBlockLayer
    {
        public readonly int InCh, OutCh;
        public readonly GnLayer Norm1, Norm2;
        public readonly ConvLayer Conv1, Conv2;
        public readonly ConvLayer? Skip;

        public ResBlockLayer(string pfx, int inCh, int outCh, List<NativeParam> list, Random rng)
        {
            InCh = inCh; OutCh = outCh;
            Norm1 = new GnLayer($"{pfx}.norm1", inCh, list);
            Conv1 = new ConvLayer($"{pfx}.conv1", inCh, outCh, 3, 1, 1, list, rng);
            Norm2 = new GnLayer($"{pfx}.norm2", outCh, list);
            Conv2 = new ConvLayer($"{pfx}.conv2", outCh, outCh, 3, 1, 1, list, rng);
            if (inCh != outCh)
                Skip = new ConvLayer($"{pfx}.skip", inCh, outCh, 1, 1, 0, list, rng);
        }
    }

    private sealed class MidAttnLayer
    {
        public readonly int Ch;
        public readonly GnLayer Norm;
        public readonly ConvLayer Qkv, Proj;
        public MidAttnLayer(string pfx, int ch, List<NativeParam> list, Random rng)
        {
            Ch = ch;
            Norm = new GnLayer($"{pfx}.norm", ch, list);
            Qkv = new ConvLayer($"{pfx}.qkv", ch, ch * 3, 1, 1, 0, list, rng);
            Proj = new ConvLayer($"{pfx}.proj", ch, ch, 1, 1, 0, list, rng);
        }
    }

    private sealed record ResBlockCache(
        float[] X, float[] Gn1, float[] M1, float[] Is1, float[] S1,
        float[] C1, float[] Gn2, float[] M2, float[] Is2, float[] S2, int H, int W);

    private sealed record MidAttnCache(
        float[] X, float[] Xn, float[] M, float[] Is,
        float[] Q, float[] K, float[] V, float[] AttnW, float[] AttnChw, int H, int W);

    private readonly List<object> _encoderOps = new();
    private readonly ConvLayer _quantConv;
    private readonly ConvLayer _postQuantConv;
    private readonly List<object> _decoderOps = new();

    private sealed record UpsampleOp;
    private sealed record SiluOp;

    public NativeCleanRoomVae(int latentChannels, int baseChannels, int downsampleFactor, float scalingFactor = 1.0f, int seed = 42)
    {
        LatentChannels = latentChannels;
        BaseChannels = baseChannels;
        DownsampleFactor = downsampleFactor == 4 ? 4 : 8;
        ScalingFactor = scalingFactor;

        var rng = new Random(seed);
        int[] mults = DownsampleFactor == 4 ? [1, 2, 4] : [1, 2, 4, 4];
        int bc = BaseChannels;

        // Encoder (exact PyTorch CleanRoomVAE nn.Sequential indices)
        int eIdx = 0;
        _encoderOps.Add(new ConvLayer($"encoder.{eIdx++}", 3, bc, 3, 1, 1, Parameters, rng));
        int ch = bc;
        for (int s = 0; s < mults.Length; s++)
        {
            int outCh = bc * mults[s];
            _encoderOps.Add(new ResBlockLayer($"encoder.{eIdx++}", ch, outCh, Parameters, rng));
            ch = outCh;
            _encoderOps.Add(new ResBlockLayer($"encoder.{eIdx++}", ch, ch, Parameters, rng));
            if (s < mults.Length - 1)
                _encoderOps.Add(new ConvLayer($"encoder.{eIdx++}", ch, ch, 3, 2, 1, Parameters, rng));
        }
        _encoderOps.Add(new ResBlockLayer($"encoder.{eIdx++}", ch, ch, Parameters, rng));
        _encoderOps.Add(new MidAttnLayer($"encoder.{eIdx++}", ch, Parameters, rng));
        _encoderOps.Add(new ResBlockLayer($"encoder.{eIdx++}", ch, ch, Parameters, rng));
        _encoderOps.Add(new GnLayer($"encoder.{eIdx++}", ch, Parameters));
        eIdx++; // nn.SiLU()
        _encoderOps.Add(new SiluOp());

        _quantConv = new ConvLayer("quant_conv", ch, LatentChannels * 2, 1, 1, 0, Parameters, rng);
        _postQuantConv = new ConvLayer("post_quant_conv", LatentChannels, ch, 1, 1, 0, Parameters, rng);

        // Decoder (exact PyTorch CleanRoomVAE nn.Sequential indices)
        int dIdx = 0;
        _decoderOps.Add(new ResBlockLayer($"decoder.{dIdx++}", ch, ch, Parameters, rng));
        _decoderOps.Add(new MidAttnLayer($"decoder.{dIdx++}", ch, Parameters, rng));
        _decoderOps.Add(new ResBlockLayer($"decoder.{dIdx++}", ch, ch, Parameters, rng));
        int[] rev = mults.Reverse().ToArray();
        for (int s = 0; s < rev.Length; s++)
        {
            int outCh = bc * rev[s];
            _decoderOps.Add(new ResBlockLayer($"decoder.{dIdx++}", ch, outCh, Parameters, rng));
            ch = outCh;
            _decoderOps.Add(new ResBlockLayer($"decoder.{dIdx++}", ch, ch, Parameters, rng));
            if (s < rev.Length - 1)
            {
                dIdx++; // nn.Upsample
                _decoderOps.Add(new UpsampleOp());
                _decoderOps.Add(new ConvLayer($"decoder.{dIdx++}", ch, ch, 3, 1, 1, Parameters, rng));
            }
        }
        _decoderOps.Add(new GnLayer($"decoder.{dIdx++}", ch, Parameters));
        dIdx++; // nn.SiLU()
        _decoderOps.Add(new SiluOp());
        _decoderOps.Add(new ConvLayer($"decoder.{dIdx++}", ch, 3, 3, 1, 1, Parameters, rng));
    }

    public void ZeroGrad()
    {
        foreach (var p in Parameters) p.ZeroGrad();
    }

    public Dictionary<string, string> BuildMetadata(string modelName, int step) => new()
    {
        ["modelspec.title"] = $"{modelName}_vae",
        ["modelspec.architecture"] = "haven_vae",
        ["diffusion.source_architecture"] = "HavenVae",
        ["haven_vae.step"] = step.ToString(CultureInfo.InvariantCulture),
        ["haven_vae.config_json"] = JsonSerializer.Serialize(new
        {
            in_channels = InChannels,
            latent_channels = LatentChannels,
            base_channels = BaseChannels,
            downsample_factor = DownsampleFactor,
            scaling_factor = Math.Round(ScalingFactor, 6)
        })
    };

    /// <summary>Inference-only encode moments (zero activation retention).</summary>
    public (float[] Mu, float[] Logvar, int LatH, int LatW) EncodeMoments(float[] x, int h, int w)
    {
        float[] cur = x;
        int ch = 3, curH = h, curW = w;
        foreach (object op in _encoderOps)
            (cur, ch, curH, curW) = RunOpForwardNoGrad(op, cur, ch, curH, curW);

        float[] q = NativeAutogradMath.Conv2dForward(cur, _quantConv.InCh, curH, curW, _quantConv.Weight, _quantConv.Bias, _quantConv.OutCh, 1, 1, 0, out curH, out curW);
        int half = LatentChannels * curH * curW;
        float[] mu = new float[half];
        float[] logvar = new float[half];
        Buffer.BlockCopy(q, 0, mu, 0, half * sizeof(float));
        for (int i = 0; i < half; i++) logvar[i] = Math.Clamp(q[half + i], -20f, 10f);
        return (mu, logvar, curH, curW);
    }

    /// <summary>Inference-only scaled encode for Phase 2 DiT latent generation.</summary>
    public (float[] ZScaled, int LatH, int LatW) Encode(float[] x, int h, int w, bool sample, Random rng)
    {
        var (mu, logvar, lh, lw) = EncodeMoments(x, h, w);
        float[] z = new float[mu.Length];
        if (sample)
        {
            float[] eps = NativeAutogradMath.InitNormal(mu.Length, 1f, rng);
            for (int i = 0; i < mu.Length; i++)
                z[i] = (mu[i] + MathF.Exp(0.5f * logvar[i]) * eps[i]) * ScalingFactor;
        }
        else
        {
            for (int i = 0; i < mu.Length; i++) z[i] = mu[i] * ScalingFactor;
        }
        return (z, lh, lw);
    }

    /// <summary>Inference-only scaled decode -> clamped [-1, 1] RGB CHW.</summary>
    public float[] Decode(float[] zScaled, int latH, int latW)
    {
        float invScale = 1f / MathF.Max(1e-6f, ScalingFactor);
        float[] z = new float[zScaled.Length];
        for (int i = 0; i < z.Length; i++) z[i] = zScaled[i] * invScale;

        float[] cur = NativeAutogradMath.Conv2dForward(z, _postQuantConv.InCh, latH, latW, _postQuantConv.Weight, _postQuantConv.Bias, _postQuantConv.OutCh, 1, 1, 0, out int curH, out int curW);
        int ch = _postQuantConv.OutCh;
        foreach (object op in _decoderOps)
            (cur, ch, curH, curW) = RunOpForwardNoGrad(op, cur, ch, curH, curW);

        for (int i = 0; i < cur.Length; i++) cur[i] = Math.Clamp(cur[i], -1f, 1f);
        return cur;
    }

    /// <summary>Full forward + analytical backward pass accumulating gradients into all Parameters.</summary>
    public float ForwardAndBackward(
        float[] x, int h, int w,
        float klScale, float gradScale,
        Random rng,
        out float[] reconOut,
        float[]? fixedEps = null,
        NativePatchDiscriminator? patchDisc = null,
        float advWeight = 0f)
    {
        // 1. Encoder forward with activation caches
        var encCaches = new List<(object Op, object? Cache, int InCh, int InH, int InW)>(_encoderOps.Count);
        float[] cur = x;
        int ch = 3, curH = h, curW = w;
        foreach (object op in _encoderOps)
        {
            int inCh = ch, inH = curH, inW = curW;
            (cur, ch, curH, curW, object? cache) = RunOpForwardTrain(op, cur, ch, curH, curW);
            encCaches.Add((op, cache, inCh, inH, inW));
        }
        float[] encOut = cur;
        int lh = curH, lw = curW;

        // 2. Quant conv + reparameterization
        float[] quantOut = NativeAutogradMath.Conv2dForward(encOut, _quantConv.InCh, lh, lw, _quantConv.Weight, _quantConv.Bias, _quantConv.OutCh, 1, 1, 0, out _, out _);
        int half = LatentChannels * lh * lw;
        float[] mu = new float[half];
        float[] logvarRaw = new float[half];
        float[] logvar = new float[half];
        float[] std = new float[half];
        float[] z = new float[half];
        float[] eps = fixedEps ?? NativeAutogradMath.InitNormal(half, 1f, rng);

        for (int i = 0; i < half; i++)
        {
            mu[i] = quantOut[i];
            float lr = quantOut[half + i];
            logvarRaw[i] = lr;
            float lv = Math.Clamp(lr, -20f, 10f);
            logvar[i] = lv;
            float s = MathF.Exp(0.5f * lv);
            std[i] = s;
            z[i] = mu[i] + s * eps[i];
        }

        // 3. Post-quant conv + Decoder forward
        float[] decIn = NativeAutogradMath.Conv2dForward(z, _postQuantConv.InCh, lh, lw, _postQuantConv.Weight, _postQuantConv.Bias, _postQuantConv.OutCh, 1, 1, 0, out _, out _);
        var decCaches = new List<(object Op, object? Cache, int InCh, int InH, int InW)>(_decoderOps.Count);
        cur = decIn;
        ch = _postQuantConv.OutCh; curH = lh; curW = lw;
        foreach (object op in _decoderOps)
        {
            int inCh = ch, inH = curH, inW = curW;
            (cur, ch, curH, curW, object? cache) = RunOpForwardTrain(op, cur, ch, curH, curW);
            decCaches.Add((op, cache, inCh, inH, inW));
        }
        reconOut = cur;

        // 4. Multi-scale structural + Laplacian high-freq + chroma loss + KL divergence + optional PatchGAN adversarial loss
        float rLoss = NativeAutogradMath.VaeReconstructionLossForwardBackward(reconOut, x, h, w, gradScale, out float[] dGrad);
        float klLoss = NativeAutogradMath.KlDivergenceForwardBackward(mu, logvarRaw, klScale, gradScale, out float[] dMuKl, out float[] dLogvarKl);
        float totalLoss = rLoss + klScale * klLoss;
        if (patchDisc is not null && advWeight > 0f)
        {
            float gAdv = patchDisc.GeneratorAdversarialForwardBackward(reconOut, h, w, advWeight, gradScale, out float[] dAdv);
            NativeAutogradMath.AddInPlace(dGrad, dAdv);
            totalLoss += advWeight * gAdv;
        }

        // 5. Decoder backward
        for (int i = decCaches.Count - 1; i >= 0; i--)
        {
            var (op, cache, inCh, inH, inW) = decCaches[i];
            dGrad = RunOpBackward(op, cache, dGrad, inCh, inH, inW);
        }
        decCaches.Clear();

        // 6. Post-quant conv backward -> dZ
        float[] dZ = NativeAutogradMath.Conv2dBackward(z, dGrad, _postQuantConv.InCh, lh, lw, _postQuantConv.Weight, _postQuantConv.Bias, _postQuantConv.OutCh, 1, 1, 0);

        // 7. Reparameterization + KL backward -> dQuantOut
        float[] dQuant = new float[half * 2];
        for (int i = 0; i < half; i++)
        {
            dQuant[i] = dZ[i] + dMuKl[i];
            float dLvFromZ = (logvarRaw[i] >= -20f && logvarRaw[i] <= 10f) ? (dZ[i] * 0.5f * std[i] * eps[i]) : 0f;
            dQuant[half + i] = dLvFromZ + dLogvarKl[i];
        }

        // 8. Quant conv backward -> dEncOut
        dGrad = NativeAutogradMath.Conv2dBackward(encOut, dQuant, _quantConv.InCh, lh, lw, _quantConv.Weight, _quantConv.Bias, _quantConv.OutCh, 1, 1, 0);

        // 9. Encoder backward
        for (int i = encCaches.Count - 1; i >= 0; i--)
        {
            var (op, cache, inCh, inH, inW) = encCaches[i];
            dGrad = RunOpBackward(op, cache, dGrad, inCh, inH, inW);
        }
        encCaches.Clear();

        return totalLoss;
    }

    private static (float[] Out, int OutCh, int OutH, int OutW) RunOpForwardNoGrad(object op, float[] x, int ch, int h, int w)
    {
        switch (op)
        {
            case ConvLayer c:
                float[] cy = NativeAutogradMath.Conv2dForward(x, c.InCh, h, w, c.Weight, c.Bias, c.OutCh, c.Kernel, c.Stride, c.Pad, out int oh, out int ow);
                return (cy, c.OutCh, oh, ow);
            case GnLayer g:
                return (NativeAutogradMath.GroupNormForward(x, ch, h, w, g.Weight, g.Bias, out _, out _), ch, h, w);
            case SiluOp:
                return (NativeAutogradMath.SiluForward(x), ch, h, w);
            case UpsampleOp:
                return (NativeAutogradMath.UpsampleNearest2xForward(x, ch, h, w), ch, h * 2, w * 2);
            case ResBlockLayer rb:
                float[] h1 = NativeAutogradMath.SiluForward(NativeAutogradMath.GroupNormForward(x, rb.InCh, h, w, rb.Norm1.Weight, rb.Norm1.Bias, out _, out _));
                h1 = NativeAutogradMath.Conv2dForward(h1, rb.InCh, h, w, rb.Conv1.Weight, rb.Conv1.Bias, rb.OutCh, 3, 1, 1, out _, out _);
                float[] h2 = NativeAutogradMath.SiluForward(NativeAutogradMath.GroupNormForward(h1, rb.OutCh, h, w, rb.Norm2.Weight, rb.Norm2.Bias, out _, out _));
                h2 = NativeAutogradMath.Conv2dForward(h2, rb.OutCh, h, w, rb.Conv2.Weight, rb.Conv2.Bias, rb.OutCh, 3, 1, 1, out _, out _);
                float[] skip = rb.Skip is not null
                    ? NativeAutogradMath.Conv2dForward(x, rb.InCh, h, w, rb.Skip.Weight, rb.Skip.Bias, rb.OutCh, 1, 1, 0, out _, out _)
                    : x;
                NativeAutogradMath.AddInPlace(h2, skip);
                return (h2, rb.OutCh, h, w);
            case MidAttnLayer ma:
                int hw = h * w;
                float[] xn = NativeAutogradMath.GroupNormForward(x, ch, h, w, ma.Norm.Weight, ma.Norm.Bias, out _, out _);
                float[] qkv = NativeAutogradMath.Conv2dForward(xn, ch, h, w, ma.Qkv.Weight, ma.Qkv.Bias, ch * 3, 1, 1, 0, out _, out _);
                var (q, k, v) = SplitTransposeQkv(qkv, ch, hw);
                float[] aHwC = NativeAutogradMath.MultiHeadAttentionForward(q, k, v, hw, hw, 1, ch, 1f / MathF.Sqrt(ch), null, out _);
                float[] aChw = TransposeHwCToChw(aHwC, ch, hw);
                float[] pr = NativeAutogradMath.Conv2dForward(aChw, ch, h, w, ma.Proj.Weight, ma.Proj.Bias, ch, 1, 1, 0, out _, out _);
                NativeAutogradMath.AddInPlace(pr, x);
                return (pr, ch, h, w);
            default:
                throw new NotSupportedException($"Unknown VAE op: {op.GetType().Name}");
        }
    }

    private static (float[] Out, int OutCh, int OutH, int OutW, object? Cache) RunOpForwardTrain(object op, float[] x, int ch, int h, int w)
    {
        switch (op)
        {
            case ConvLayer c:
                float[] cy = NativeAutogradMath.Conv2dForward(x, c.InCh, h, w, c.Weight, c.Bias, c.OutCh, c.Kernel, c.Stride, c.Pad, out int oh, out int ow);
                return (cy, c.OutCh, oh, ow, x);
            case GnLayer g:
                float[] gy = NativeAutogradMath.GroupNormForward(x, ch, h, w, g.Weight, g.Bias, out float[] m, out float[] istd);
                return (gy, ch, h, w, (x, m, istd));
            case SiluOp:
                return (NativeAutogradMath.SiluForward(x), ch, h, w, x);
            case UpsampleOp:
                return (NativeAutogradMath.UpsampleNearest2xForward(x, ch, h, w), ch, h * 2, w * 2, null);
            case ResBlockLayer rb:
                float[] gn1 = NativeAutogradMath.GroupNormForward(x, rb.InCh, h, w, rb.Norm1.Weight, rb.Norm1.Bias, out float[] m1, out float[] is1);
                float[] s1 = NativeAutogradMath.SiluForward(gn1);
                float[] c1 = NativeAutogradMath.Conv2dForward(s1, rb.InCh, h, w, rb.Conv1.Weight, rb.Conv1.Bias, rb.OutCh, 3, 1, 1, out _, out _);
                float[] gn2 = NativeAutogradMath.GroupNormForward(c1, rb.OutCh, h, w, rb.Norm2.Weight, rb.Norm2.Bias, out float[] m2, out float[] is2);
                float[] s2 = NativeAutogradMath.SiluForward(gn2);
                float[] c2 = NativeAutogradMath.Conv2dForward(s2, rb.OutCh, h, w, rb.Conv2.Weight, rb.Conv2.Bias, rb.OutCh, 3, 1, 1, out _, out _);
                float[] skip = rb.Skip is not null
                    ? NativeAutogradMath.Conv2dForward(x, rb.InCh, h, w, rb.Skip.Weight, rb.Skip.Bias, rb.OutCh, 1, 1, 0, out _, out _)
                    : x;
                NativeAutogradMath.AddInPlace(c2, skip);
                return (c2, rb.OutCh, h, w, new ResBlockCache(x, gn1, m1, is1, s1, c1, gn2, m2, is2, s2, h, w));
            case MidAttnLayer ma:
                int hw = h * w;
                float[] xn = NativeAutogradMath.GroupNormForward(x, ch, h, w, ma.Norm.Weight, ma.Norm.Bias, out float[] mm, out float[] mis);
                float[] qkv = NativeAutogradMath.Conv2dForward(xn, ch, h, w, ma.Qkv.Weight, ma.Qkv.Bias, ch * 3, 1, 1, 0, out _, out _);
                var (q, k, v) = SplitTransposeQkv(qkv, ch, hw);
                float[] aHwC = NativeAutogradMath.MultiHeadAttentionForward(q, k, v, hw, hw, 1, ch, 1f / MathF.Sqrt(ch), null, out float[] attnW);
                float[] aChw = TransposeHwCToChw(aHwC, ch, hw);
                float[] pr = NativeAutogradMath.Conv2dForward(aChw, ch, h, w, ma.Proj.Weight, ma.Proj.Bias, ch, 1, 1, 0, out _, out _);
                NativeAutogradMath.AddInPlace(pr, x);
                return (pr, ch, h, w, new MidAttnCache(x, xn, mm, mis, q, k, v, attnW, aChw, h, w));
            default:
                throw new NotSupportedException($"Unknown VAE op: {op.GetType().Name}");
        }
    }

    private static float[] RunOpBackward(object op, object? cache, float[] dY, int inCh, int inH, int inW)
    {
        switch (op)
        {
            case ConvLayer c:
                return NativeAutogradMath.Conv2dBackward((float[])cache!, dY, c.InCh, inH, inW, c.Weight, c.Bias, c.OutCh, c.Kernel, c.Stride, c.Pad);
            case GnLayer g:
                var (gx, gm, gis) = ((float[], float[], float[]))cache!;
                return NativeAutogradMath.GroupNormBackward(gx, dY, g.Ch, inH, inW, g.Weight, g.Bias, gm, gis);
            case SiluOp:
                return NativeAutogradMath.SiluBackward((float[])cache!, dY);
            case UpsampleOp:
                return NativeAutogradMath.UpsampleNearest2xBackward(dY, inCh, inH, inW);
            case ResBlockLayer rb:
                var rbc = (ResBlockCache)cache!;
                float[] dS2 = NativeAutogradMath.Conv2dBackward(rbc.S2, dY, rb.OutCh, rbc.H, rbc.W, rb.Conv2.Weight, rb.Conv2.Bias, rb.OutCh, 3, 1, 1);
                float[] dGn2 = NativeAutogradMath.SiluBackward(rbc.Gn2, dS2);
                float[] dC1 = NativeAutogradMath.GroupNormBackward(rbc.C1, dGn2, rb.OutCh, rbc.H, rbc.W, rb.Norm2.Weight, rb.Norm2.Bias, rbc.M2, rbc.Is2);
                float[] dS1 = NativeAutogradMath.Conv2dBackward(rbc.S1, dC1, rb.InCh, rbc.H, rbc.W, rb.Conv1.Weight, rb.Conv1.Bias, rb.OutCh, 3, 1, 1);
                float[] dGn1 = NativeAutogradMath.SiluBackward(rbc.Gn1, dS1);
                float[] dXMain = NativeAutogradMath.GroupNormBackward(rbc.X, dGn1, rb.InCh, rbc.H, rbc.W, rb.Norm1.Weight, rb.Norm1.Bias, rbc.M1, rbc.Is1);
                if (rb.Skip is not null)
                {
                    float[] dXSkip = NativeAutogradMath.Conv2dBackward(rbc.X, dY, rb.InCh, rbc.H, rbc.W, rb.Skip.Weight, rb.Skip.Bias, rb.OutCh, 1, 1, 0);
                    NativeAutogradMath.AddInPlace(dXMain, dXSkip);
                }
                else
                {
                    NativeAutogradMath.AddInPlace(dXMain, dY);
                }
                return dXMain;
            case MidAttnLayer ma:
                var mac = (MidAttnCache)cache!;
                int hw = mac.H * mac.W;
                float[] dAChw = NativeAutogradMath.Conv2dBackward(mac.AttnChw, dY, ma.Ch, mac.H, mac.W, ma.Proj.Weight, ma.Proj.Bias, ma.Ch, 1, 1, 0);
                float[] dAHwC = TransposeChwToHwC(dAChw, ma.Ch, hw);
                var (dQ, dK, dV) = NativeAutogradMath.MultiHeadAttentionBackward(mac.Q, mac.K, mac.V, mac.AttnW, dAHwC, hw, hw, 1, ma.Ch, 1f / MathF.Sqrt(ma.Ch));
                float[] dQkv = PackTransposeQkv(dQ, dK, dV, ma.Ch, hw);
                float[] dXn = NativeAutogradMath.Conv2dBackward(mac.Xn, dQkv, ma.Ch, mac.H, mac.W, ma.Qkv.Weight, ma.Qkv.Bias, ma.Ch * 3, 1, 1, 0);
                float[] dX = NativeAutogradMath.GroupNormBackward(mac.X, dXn, ma.Ch, mac.H, mac.W, ma.Norm.Weight, ma.Norm.Bias, mac.M, mac.Is);
                NativeAutogradMath.AddInPlace(dX, dY);
                return dX;
            default:
                throw new NotSupportedException($"Unknown VAE op: {op.GetType().Name}");
        }
    }

    private static (float[] Q, float[] K, float[] V) SplitTransposeQkv(float[] qkv, int ch, int hw)
    {
        float[] q = new float[hw * ch], k = new float[hw * ch], v = new float[hw * ch];
        for (int c = 0; c < ch; c++)
            for (int i = 0; i < hw; i++)
            {
                q[i * ch + c] = qkv[(0 * ch + c) * hw + i];
                k[i * ch + c] = qkv[(1 * ch + c) * hw + i];
                v[i * ch + c] = qkv[(2 * ch + c) * hw + i];
            }
        return (q, k, v);
    }

    private static float[] PackTransposeQkv(float[] q, float[] k, float[] v, int ch, int hw)
    {
        float[] qkv = new float[3 * ch * hw];
        for (int c = 0; c < ch; c++)
            for (int i = 0; i < hw; i++)
            {
                qkv[(0 * ch + c) * hw + i] = q[i * ch + c];
                qkv[(1 * ch + c) * hw + i] = k[i * ch + c];
                qkv[(2 * ch + c) * hw + i] = v[i * ch + c];
            }
        return qkv;
    }

    private static float[] TransposeHwCToChw(float[] src, int ch, int hw)
    {
        float[] dst = new float[ch * hw];
        for (int i = 0; i < hw; i++)
            for (int c = 0; c < ch; c++)
                dst[c * hw + i] = src[i * ch + c];
        return dst;
    }

    private static float[] TransposeChwToHwC(float[] src, int ch, int hw)
    {
        float[] dst = new float[hw * ch];
        for (int c = 0; c < ch; c++)
            for (int i = 0; i < hw; i++)
                dst[i * ch + c] = src[c * hw + i];
        return dst;
    }
}

// ==================== 1B. LIGHTWEIGHT HINGE PATCHGAN DISCRIMINATOR (SHARP FACES/HANDS) ====================

/// <summary>
/// Ultra-lightweight (~94K param) PatchGAN discriminator trained with Hinge GAN loss alongside
/// the Clean-Room KL-VAE decoder so reconstructions stay razor-sharp on fine facial features, eyes,
/// skin texture, and fingers instead of averaging into soft L1/MSE blur.
/// </summary>
public sealed class NativePatchDiscriminator
{
    public List<NativeParam> Parameters { get; } = new();
    public long ParameterCount => Parameters.Sum(p => (long)p.Data.Length);

    private readonly NativeParam _c1W, _c1B;
    private readonly NativeParam _c2W, _c2B, _g2W, _g2B;
    private readonly NativeParam _c3W, _c3B, _g3W, _g3B;
    private readonly NativeParam _headW, _headB;

    public sealed record ForwardCache(
        float[] X, int H, int W,
        float[] C1, float[] A1, int H1, int W1,
        float[] C2, float[] Gn2, float[] M2, float[] Is2, float[] A2, int H2, int W2,
        float[] C3, float[] Gn3, float[] M3, float[] Is3, float[] A3, int H3, int W3);

    public NativePatchDiscriminator(int seed = 1337)
    {
        var rng = new Random(seed);
        _c1W = Add("disc.c1.weight", [32, 3, 3, 3], NativeAutogradMath.InitKaimingConv(32, 3, 3, rng), true);
        _c1B = Add("disc.c1.bias", [32], new float[32], false);

        _c2W = Add("disc.c2.weight", [64, 32, 3, 3], NativeAutogradMath.InitKaimingConv(64, 32, 3, rng), true);
        _c2B = Add("disc.c2.bias", [64], new float[64], false);
        _g2W = Add("disc.g2.weight", [64], NativeAutogradMath.InitOnes(64), false);
        _g2B = Add("disc.g2.bias", [64], new float[64], false);

        _c3W = Add("disc.c3.weight", [128, 64, 3, 3], NativeAutogradMath.InitKaimingConv(128, 64, 3, rng), true);
        _c3B = Add("disc.c3.bias", [128], new float[128], false);
        _g3W = Add("disc.g3.weight", [128], NativeAutogradMath.InitOnes(128), false);
        _g3B = Add("disc.g3.bias", [128], new float[128], false);

        _headW = Add("disc.head.weight", [1, 128, 3, 3], NativeAutogradMath.InitKaimingConv(1, 128, 3, rng), true);
        _headB = Add("disc.head.bias", [1], new float[1], false);
    }

    private NativeParam Add(string name, long[] shape, float[] data, bool decay)
    {
        var p = new NativeParam(name, shape, data, decay);
        Parameters.Add(p);
        return p;
    }

    public void ZeroGrad()
    {
        foreach (var p in Parameters) p.ZeroGrad();
    }

    public float[] Forward(float[] x, int h, int w, out ForwardCache cache)
    {
        float[] c1 = NativeAutogradMath.Conv2dForward(x, 3, h, w, _c1W, _c1B, 32, 3, 2, 1, out int h1, out int w1);
        float[] a1 = NativeAutogradMath.LeakyReluForward(c1, 0.2f);

        float[] c2 = NativeAutogradMath.Conv2dForward(a1, 32, h1, w1, _c2W, _c2B, 64, 3, 2, 1, out int h2, out int w2);
        float[] gn2 = NativeAutogradMath.GroupNormForward(c2, 64, h2, w2, _g2W, _g2B, out float[] m2, out float[] is2);
        float[] a2 = NativeAutogradMath.LeakyReluForward(gn2, 0.2f);

        float[] c3 = NativeAutogradMath.Conv2dForward(a2, 64, h2, w2, _c3W, _c3B, 128, 3, 2, 1, out int h3, out int w3);
        float[] gn3 = NativeAutogradMath.GroupNormForward(c3, 128, h3, w3, _g3W, _g3B, out float[] m3, out float[] is3);
        float[] a3 = NativeAutogradMath.LeakyReluForward(gn3, 0.2f);

        float[] logits = NativeAutogradMath.Conv2dForward(a3, 128, h3, w3, _headW, _headB, 1, 3, 1, 1, out _, out _);
        cache = new ForwardCache(x, h, w, c1, a1, h1, w1, c2, gn2, m2, is2, a2, h2, w2, c3, gn3, m3, is3, a3, h3, w3);
        return logits;
    }

    public float[] Backward(ForwardCache cache, float[] dLogits)
    {
        float[] dA3 = NativeAutogradMath.Conv2dBackward(cache.A3, dLogits, 128, cache.H3, cache.W3, _headW, _headB, 1, 3, 1, 1);
        float[] dGn3 = NativeAutogradMath.LeakyReluBackward(cache.Gn3, dA3, 0.2f);
        float[] dC3 = NativeAutogradMath.GroupNormBackward(cache.C3, dGn3, 128, cache.H3, cache.W3, _g3W, _g3B, cache.M3, cache.Is3);
        float[] dA2 = NativeAutogradMath.Conv2dBackward(cache.A2, dC3, 64, cache.H2, cache.W2, _c3W, _c3B, 128, 3, 2, 1);

        float[] dGn2 = NativeAutogradMath.LeakyReluBackward(cache.Gn2, dA2, 0.2f);
        float[] dC2 = NativeAutogradMath.GroupNormBackward(cache.C2, dGn2, 64, cache.H2, cache.W2, _g2W, _g2B, cache.M2, cache.Is2);
        float[] dA1 = NativeAutogradMath.Conv2dBackward(cache.A1, dC2, 32, cache.H1, cache.W1, _c2W, _c2B, 64, 3, 2, 1);

        float[] dC1 = NativeAutogradMath.LeakyReluBackward(cache.C1, dA1, 0.2f);
        return NativeAutogradMath.Conv2dBackward(cache.X, dC1, 3, cache.H, cache.W, _c1W, _c1B, 32, 3, 2, 1);
    }

    /// <summary>
    /// Computes Hinge GAN discriminator loss 0.5 * (mean(relu(1 - D(real))) + mean(relu(1 + D(fake))))
    /// and accumulates gradients into discriminator Parameters.
    /// </summary>
    public float HingeDiscriminatorStepBackward(float[] realX, float[] fakeX, int h, int w, float gradScale)
    {
        float[] realLogits = Forward(realX, h, w, out var realCache);
        float invN = 1f / Math.Max(1, realLogits.Length);
        double realLoss = 0.0;
        float[] dReal = new float[realLogits.Length];
        for (int i = 0; i < realLogits.Length; i++)
        {
            float margin = 1f - realLogits[i];
            if (margin > 0f)
            {
                realLoss += margin;
                dReal[i] = -0.5f * invN * gradScale;
            }
        }
        _ = Backward(realCache, dReal);

        float[] fakeLogits = Forward(fakeX, h, w, out var fakeCache);
        double fakeLoss = 0.0;
        float[] dFake = new float[fakeLogits.Length];
        for (int i = 0; i < fakeLogits.Length; i++)
        {
            float margin = 1f + fakeLogits[i];
            if (margin > 0f)
            {
                fakeLoss += margin;
                dFake[i] = 0.5f * invN * gradScale;
            }
        }
        _ = Backward(fakeCache, dFake);

        return (float)(0.5 * (realLoss + fakeLoss) * invN);
    }

    /// <summary>
    /// Computes generator adversarial loss (-mean(D(fake))) and returns exact d(advWeight * gAdv)/d(fakeX)
    /// without mutating discriminator parameter gradients.
    /// </summary>
    public float GeneratorAdversarialForwardBackward(float[] fakeX, int h, int w, float advWeight, float gradScale, out float[] dFakeX)
    {
        float[][] savedGrads = new float[Parameters.Count][];
        for (int i = 0; i < Parameters.Count; i++)
        {
            savedGrads[i] = new float[Parameters[i].Grad.Length];
            Buffer.BlockCopy(Parameters[i].Grad, 0, savedGrads[i], 0, savedGrads[i].Length * sizeof(float));
        }

        try
        {
            float[] logits = Forward(fakeX, h, w, out var cache);
            double mean = 0.0;
            for (int i = 0; i < logits.Length; i++) mean += logits[i];
            float invN = 1f / Math.Max(1, logits.Length);
            float gAdv = (float)(-mean * invN);

            float[] dLogits = new float[logits.Length];
            float dVal = -advWeight * gradScale * invN;
            Array.Fill(dLogits, dVal);
            dFakeX = Backward(cache, dLogits);
            return gAdv;
        }
        finally
        {
            for (int i = 0; i < Parameters.Count; i++)
            {
                Buffer.BlockCopy(savedGrads[i], 0, Parameters[i].Grad, 0, savedGrads[i].Length * sizeof(float));
            }
        }
    }
}

// ==================== 2. NATIVE CLEAN-ROOM TEXT ENCODER (EXACT PYTORCH PARITY) ====================

public sealed class NativeCleanRoomTextEncoder
{
    public int VocabSize { get; }
    public int HiddenDim { get; }
    public int Depth { get; }
    public int NumHeads { get; }
    public int MaxTokens { get; }

    public List<NativeParam> Parameters { get; } = new();
    public long ParameterCount => Parameters.Sum(p => (long)p.Data.Length);

    private readonly NativeParam _tokenEmb;
    private readonly NativeParam _posEmb;
    private readonly List<TextLayer> _layers = new();
    private readonly NativeParam _finalNormW, _finalNormB;

    private sealed class TextLayer
    {
        public readonly NativeParam Norm1W, Norm1B;
        public readonly NativeParam InProjW, InProjB;
        public readonly NativeParam OutProjW, OutProjB;
        public readonly NativeParam Norm2W, Norm2B;
        public readonly NativeParam Linear1W, Linear1B;
        public readonly NativeParam Linear2W, Linear2B;

        public TextLayer(int l, int d, List<NativeParam> list, Random rng)
        {
            string pfx = $"encoder.layers.{l}";
            int ffn = d * 4;
            Norm1W = Add(list, $"{pfx}.norm1.weight", [d], NativeAutogradMath.InitOnes(d), false);
            Norm1B = Add(list, $"{pfx}.norm1.bias", [d], new float[d], false);
            InProjW = Add(list, $"{pfx}.self_attn.in_proj_weight", [3 * d, d], NativeAutogradMath.InitXavierLinear(3 * d, d, rng), true);
            InProjB = Add(list, $"{pfx}.self_attn.in_proj_bias", [3 * d], new float[3 * d], false);
            OutProjW = Add(list, $"{pfx}.self_attn.out_proj.weight", [d, d], NativeAutogradMath.InitXavierLinear(d, d, rng), true);
            OutProjB = Add(list, $"{pfx}.self_attn.out_proj.bias", [d], new float[d], false);
            Norm2W = Add(list, $"{pfx}.norm2.weight", [d], NativeAutogradMath.InitOnes(d), false);
            Norm2B = Add(list, $"{pfx}.norm2.bias", [d], new float[d], false);
            Linear1W = Add(list, $"{pfx}.linear1.weight", [ffn, d], NativeAutogradMath.InitXavierLinear(ffn, d, rng), true);
            Linear1B = Add(list, $"{pfx}.linear1.bias", [ffn], new float[ffn], false);
            Linear2W = Add(list, $"{pfx}.linear2.weight", [d, ffn], NativeAutogradMath.InitXavierLinear(d, ffn, rng), true);
            Linear2B = Add(list, $"{pfx}.linear2.bias", [d], new float[d], false);
        }
    }

    public sealed class ForwardCache
    {
        internal int[] TokenIds = [];
        internal int SeqLen;
        internal List<LayerCache> Layers = new();
        internal float[] PreFinalNorm = [];
        internal float[] FinalMeans = [];
        internal float[] FinalInvStds = [];
    }

    internal sealed record LayerCache(
        float[] HIn, float[] Norm1, float[] M1, float[] Is1,
        float[] Q, float[] K, float[] V, float[] AttnW, float[] AttnOut,
        float[] HMid, float[] Norm2, float[] M2, float[] Is2,
        float[] Ff1, float[] GeluOut);

    public NativeCleanRoomTextEncoder(int vocabSize, int hiddenDim, int depth, int numHeads, int maxTokens, int seed = 101)
    {
        VocabSize = Math.Max(4, vocabSize);
        HiddenDim = hiddenDim;
        Depth = depth;
        NumHeads = numHeads;
        MaxTokens = maxTokens;

        var rng = new Random(seed);
        float[] tokData = NativeAutogradMath.InitNormal(VocabSize * HiddenDim, 0.02f, rng);
        Array.Clear(tokData, 0, HiddenDim); // padding_idx = 0
        _tokenEmb = Add(Parameters, "token_emb.weight", [VocabSize, HiddenDim], tokData, false);
        _posEmb = Add(Parameters, "pos_emb", [1, MaxTokens, HiddenDim], NativeAutogradMath.InitNormal(MaxTokens * HiddenDim, 0.02f, rng), false);

        for (int l = 0; l < Depth; l++)
            _layers.Add(new TextLayer(l, HiddenDim, Parameters, rng));

        _finalNormW = Add(Parameters, "final_norm.weight", [HiddenDim], NativeAutogradMath.InitOnes(HiddenDim), false);
        _finalNormB = Add(Parameters, "final_norm.bias", [HiddenDim], new float[HiddenDim], false);

        foreach (var p in Parameters) p.InitEma();
    }

    private static NativeParam Add(List<NativeParam> list, string name, long[] shape, float[] data, bool decay)
    {
        var p = new NativeParam(name, shape, data, decay);
        list.Add(p);
        return p;
    }

    public void UpdateEma(float decay)
    {
        foreach (var p in Parameters) p.UpdateEma(decay);
    }

    public Dictionary<string, string> BuildMetadata(string modelName) => new()
    {
        ["modelspec.title"] = $"{modelName}_text",
        ["modelspec.architecture"] = "haven_text",
        ["diffusion.source_architecture"] = "HavenTextEncoder",
        ["haven_text.config_json"] = JsonSerializer.Serialize(new
        {
            vocab_size = VocabSize,
            hidden_dim = HiddenDim,
            depth = Depth,
            num_heads = NumHeads,
            max_tokens = MaxTokens
        })
    };

    public float[] Forward(int[] tokenIds, bool[] mask, out ForwardCache cache, bool useEma = false)
    {
        int t = tokenIds.Length;
        int d = HiddenDim;
        int hd = d / NumHeads;
        float scale = 1f / MathF.Sqrt(hd);
        bool[] safeMask = (bool[])mask.Clone();
        if (!safeMask.Any(m => m)) safeMask[0] = true;

        float[] tokW = useEma && _tokenEmb.Ema is not null ? _tokenEmb.Ema : _tokenEmb.Data;
        float[] posW = useEma && _posEmb.Ema is not null ? _posEmb.Ema : _posEmb.Data;
        float[] h = new float[t * d];
        for (int i = 0; i < t; i++)
        {
            int id = Math.Clamp(tokenIds[i], 0, VocabSize - 1);
            int sOff = id * d, dOff = i * d;
            for (int j = 0; j < d; j++) h[dOff + j] = tokW[sOff + j] + posW[dOff + j];
        }

        cache = new ForwardCache { TokenIds = tokenIds, SeqLen = t };

        foreach (var layer in _layers)
        {
            float[] hIn = (float[])h.Clone();
            float[] n1 = NativeAutogradMath.LayerNormForward(hIn, t, d, EmaView(layer.Norm1W, useEma), EmaView(layer.Norm1B, useEma), 1e-5f, out float[] m1, out float[] is1);
            float[] qkv = NativeAutogradMath.LinearForward(n1, t, d, EmaView(layer.InProjW, useEma), EmaView(layer.InProjB, useEma), 3 * d);
            DeinterleaveQkv(qkv, t, d, out float[] q, out float[] k, out float[] v);
            float[] attnOut = NativeAutogradMath.MultiHeadAttentionForward(q, k, v, t, t, NumHeads, hd, scale, safeMask, out float[] attnW);
            float[] proj = NativeAutogradMath.LinearForward(attnOut, t, d, EmaView(layer.OutProjW, useEma), EmaView(layer.OutProjB, useEma), d);

            float[] hMid = new float[t * d];
            for (int i = 0; i < hMid.Length; i++) hMid[i] = hIn[i] + proj[i];

            float[] n2 = NativeAutogradMath.LayerNormForward(hMid, t, d, EmaView(layer.Norm2W, useEma), EmaView(layer.Norm2B, useEma), 1e-5f, out float[] m2, out float[] is2);
            float[] ff1 = NativeAutogradMath.LinearForward(n2, t, d, EmaView(layer.Linear1W, useEma), EmaView(layer.Linear1B, useEma), 4 * d);
            float[] g = NativeAutogradMath.GeluForward(ff1);
            float[] ff2 = NativeAutogradMath.LinearForward(g, t, 4 * d, EmaView(layer.Linear2W, useEma), EmaView(layer.Linear2B, useEma), d);

            h = new float[t * d];
            for (int i = 0; i < h.Length; i++) h[i] = hMid[i] + ff2[i];

            if (!useEma)
                cache.Layers.Add(new LayerCache(hIn, n1, m1, is1, q, k, v, attnW, attnOut, hMid, n2, m2, is2, ff1, g));
        }

        float[] finalOut = NativeAutogradMath.LayerNormForward(h, t, d, EmaView(_finalNormW, useEma), EmaView(_finalNormB, useEma), 1e-5f, out float[] fm, out float[] fis);
        if (!useEma)
        {
            cache.PreFinalNorm = h;
            cache.FinalMeans = fm;
            cache.FinalInvStds = fis;
        }
        return finalOut;
    }

    public void Backward(ForwardCache cache, float[] dOut)
    {
        int t = cache.SeqLen;
        int d = HiddenDim;
        int hd = d / NumHeads;
        float scale = 1f / MathF.Sqrt(hd);

        float[] dH = NativeAutogradMath.LayerNormBackward(cache.PreFinalNorm, dOut, t, d, _finalNormW, _finalNormB, cache.FinalMeans, cache.FinalInvStds);

        for (int l = _layers.Count - 1; l >= 0; l--)
        {
            var layer = _layers[l];
            var lc = cache.Layers[l];

            // FFN backward
            float[] dG = NativeAutogradMath.LinearBackward(lc.GeluOut, dH, t, 4 * d, layer.Linear2W, layer.Linear2B, d);
            float[] dFf1 = NativeAutogradMath.GeluBackward(lc.Ff1, dG);
            float[] dN2 = NativeAutogradMath.LinearBackward(lc.Norm2, dFf1, t, d, layer.Linear1W, layer.Linear1B, 4 * d);
            float[] dHMidBranch = NativeAutogradMath.LayerNormBackward(lc.HMid, dN2, t, d, layer.Norm2W, layer.Norm2B, lc.M2, lc.Is2);
            float[] dHMid = new float[dH.Length];
            for (int i = 0; i < dH.Length; i++) dHMid[i] = dH[i] + dHMidBranch[i];

            // Self-Attention backward
            float[] dAttnOut = NativeAutogradMath.LinearBackward(lc.AttnOut, dHMid, t, d, layer.OutProjW, layer.OutProjB, d);
            var (dQ, dK, dV) = NativeAutogradMath.MultiHeadAttentionBackward(lc.Q, lc.K, lc.V, lc.AttnW, dAttnOut, t, t, NumHeads, hd, scale);
            float[] dQkv = InterleaveQkv(dQ, dK, dV, t, d);
            float[] dN1 = NativeAutogradMath.LinearBackward(lc.Norm1, dQkv, t, d, layer.InProjW, layer.InProjB, 3 * d);
            float[] dHInBranch = NativeAutogradMath.LayerNormBackward(lc.HIn, dN1, t, d, layer.Norm1W, layer.Norm1B, lc.M1, lc.Is1);

            dH = new float[dHMid.Length];
            for (int i = 0; i < dH.Length; i++) dH[i] = dHMid[i] + dHInBranch[i];
        }

        // Token & Position embedding scatter-add backward (respecting padding_idx=0)
        for (int i = 0; i < t; i++)
        {
            int id = Math.Clamp(cache.TokenIds[i], 0, VocabSize - 1);
            int dOff = i * d;
            for (int j = 0; j < d; j++) _posEmb.Grad[dOff + j] += dH[dOff + j];
            if (id != 0)
            {
                int tOff = id * d;
                for (int j = 0; j < d; j++) _tokenEmb.Grad[tOff + j] += dH[dOff + j];
            }
        }
    }

    private static NativeParam EmaView(NativeParam p, bool useEma) =>
        useEma ? p.AsEmaReadOnlyView() : p;

    private static void DeinterleaveQkv(float[] qkv, int t, int d, out float[] q, out float[] k, out float[] v)
    {
        q = new float[t * d]; k = new float[t * d]; v = new float[t * d];
        for (int i = 0; i < t; i++)
        {
            Buffer.BlockCopy(qkv, (i * 3 * d + 0 * d) * sizeof(float), q, i * d * sizeof(float), d * sizeof(float));
            Buffer.BlockCopy(qkv, (i * 3 * d + 1 * d) * sizeof(float), k, i * d * sizeof(float), d * sizeof(float));
            Buffer.BlockCopy(qkv, (i * 3 * d + 2 * d) * sizeof(float), v, i * d * sizeof(float), d * sizeof(float));
        }
    }

    private static float[] InterleaveQkv(float[] q, float[] k, float[] v, int t, int d)
    {
        float[] qkv = new float[t * 3 * d];
        for (int i = 0; i < t; i++)
        {
            Buffer.BlockCopy(q, i * d * sizeof(float), qkv, (i * 3 * d + 0 * d) * sizeof(float), d * sizeof(float));
            Buffer.BlockCopy(k, i * d * sizeof(float), qkv, (i * 3 * d + 1 * d) * sizeof(float), d * sizeof(float));
            Buffer.BlockCopy(v, i * d * sizeof(float), qkv, (i * 3 * d + 2 * d) * sizeof(float), d * sizeof(float));
        }
        return qkv;
    }
}

// ==================== 3. NATIVE HAVEN DiT (RECTIFIED FLOW, EXACT PYTORCH PARITY) ====================

public sealed class NativeHavenDiT
{
    public int LatentChannels { get; }
    public int PatchSize { get; }
    public int HiddenDim { get; }
    public int Depth { get; }
    public int NumHeads { get; }
    public int HeadDim { get; }
    public int SwiGluDim { get; }
    public int TextDim { get; }
    public int MaxTextTokens { get; }
    public float RopeTheta { get; }

    public List<NativeParam> Parameters { get; } = new();
    public long ParameterCount => Parameters.Sum(p => (long)p.Data.Length);

    private readonly NativeParam _patchW, _patchB;
    private readonly NativeParam _tMlp0W, _tMlp0B, _tMlp2W, _tMlp2B;
    private readonly NativeParam _textProjW, _textProjB;
    private readonly List<DitBlock> _blocks = new();
    private readonly NativeParam _finalAdaW, _finalAdaB, _finalLinW, _finalLinB;

    private sealed class DitBlock
    {
        public readonly NativeParam SaQ, SaK, SaV, SaO, SaQNorm, SaKNorm;
        public readonly NativeParam CaQ, CaK, CaV, CaO, CaQNorm, CaKNorm;
        public readonly NativeParam WGate, WUp, WDown;
        public readonly NativeParam AdaW, AdaB;

        public DitBlock(int l, int d, int hd, int ffn, List<NativeParam> list, Random rng)
        {
            string pfx = $"blocks.{l}";
            SaQ = Add(list, $"{pfx}.self_attn.q_proj.weight", [d, d], NativeAutogradMath.InitXavierLinear(d, d, rng), true);
            SaK = Add(list, $"{pfx}.self_attn.k_proj.weight", [d, d], NativeAutogradMath.InitXavierLinear(d, d, rng), true);
            SaV = Add(list, $"{pfx}.self_attn.v_proj.weight", [d, d], NativeAutogradMath.InitXavierLinear(d, d, rng), true);
            SaO = Add(list, $"{pfx}.self_attn.o_proj.weight", [d, d], NativeAutogradMath.InitXavierLinear(d, d, rng), true);
            SaQNorm = Add(list, $"{pfx}.self_attn.q_norm.weight", [hd], NativeAutogradMath.InitOnes(hd), false);
            SaKNorm = Add(list, $"{pfx}.self_attn.k_norm.weight", [hd], NativeAutogradMath.InitOnes(hd), false);

            CaQ = Add(list, $"{pfx}.cross_attn.q_proj.weight", [d, d], NativeAutogradMath.InitXavierLinear(d, d, rng), true);
            CaK = Add(list, $"{pfx}.cross_attn.k_proj.weight", [d, d], NativeAutogradMath.InitXavierLinear(d, d, rng), true);
            CaV = Add(list, $"{pfx}.cross_attn.v_proj.weight", [d, d], NativeAutogradMath.InitXavierLinear(d, d, rng), true);
            CaO = Add(list, $"{pfx}.cross_attn.o_proj.weight", [d, d], NativeAutogradMath.InitXavierLinear(d, d, rng), true);
            CaQNorm = Add(list, $"{pfx}.cross_attn.q_norm.weight", [hd], NativeAutogradMath.InitOnes(hd), false);
            CaKNorm = Add(list, $"{pfx}.cross_attn.k_norm.weight", [hd], NativeAutogradMath.InitOnes(hd), false);

            WGate = Add(list, $"{pfx}.ffn.w_gate.weight", [ffn, d], NativeAutogradMath.InitXavierLinear(ffn, d, rng), true);
            WUp = Add(list, $"{pfx}.ffn.w_up.weight", [ffn, d], NativeAutogradMath.InitXavierLinear(ffn, d, rng), true);
            WDown = Add(list, $"{pfx}.ffn.w_down.weight", [d, ffn], NativeAutogradMath.InitXavierLinear(d, ffn, rng), true);

            AdaW = Add(list, $"{pfx}.adaLN_modulation.1.weight", [6 * d, d], new float[6 * d * d], true); // adaLN-Zero
            AdaB = Add(list, $"{pfx}.adaLN_modulation.1.bias", [6 * d], new float[6 * d], false);
        }
    }

    private sealed record BlockCache(
        float[] HIn, float[] Mod,
        float[] N1, float[] M1, float[] Is1, float[] HMod1,
        float[] QRaw, float[] KRaw, float[] V, float[] QInvRms, float[] KInvRms, float[] QRope, float[] KRope, float[] SaAttnW, float[] SaAttn, float[] SaOut,
        float[] HAfterSa, float[] NCross, float[] MC, float[] IsC,
        float[] CqRaw, float[] CkRaw, float[] Cv, float[] CqInvRms, float[] CkInvRms, float[] CqNorm, float[] CkNorm, float[] CaAttnW, float[] CaAttn,
        float[] HAfterCa, float[] N2, float[] M2, float[] Is2, float[] HMod2,
        float[] FGate, float[] FUp, float[] FSiluGate, float[] FProd, float[] FOut);

    public NativeHavenDiT(
        int latentChannels, int patchSize, int hiddenDim, int depth, int numHeads,
        int swiGluDim, int textDim, int maxTextTokens, float ropeTheta = 10000f, int seed = 42)
    {
        LatentChannels = latentChannels;
        PatchSize = patchSize;
        HiddenDim = hiddenDim;
        Depth = depth;
        NumHeads = numHeads;
        HeadDim = hiddenDim / numHeads;
        SwiGluDim = swiGluDim;
        TextDim = textDim;
        MaxTextTokens = maxTextTokens;
        RopeTheta = ropeTheta;

        var rng = new Random(seed);
        int patchDim = LatentChannels * PatchSize * PatchSize;

        _patchW = Add(Parameters, "patch_embed.weight", [HiddenDim, patchDim], NativeAutogradMath.InitXavierLinear(HiddenDim, patchDim, rng), true);
        _patchB = Add(Parameters, "patch_embed.bias", [HiddenDim], new float[HiddenDim], false);

        _tMlp0W = Add(Parameters, "t_embedder.mlp.0.weight", [HiddenDim, 256], NativeAutogradMath.InitNormal(HiddenDim * 256, 0.02f, rng), true);
        _tMlp0B = Add(Parameters, "t_embedder.mlp.0.bias", [HiddenDim], new float[HiddenDim], false);
        _tMlp2W = Add(Parameters, "t_embedder.mlp.2.weight", [HiddenDim, HiddenDim], NativeAutogradMath.InitNormal(HiddenDim * HiddenDim, 0.02f, rng), true);
        _tMlp2B = Add(Parameters, "t_embedder.mlp.2.bias", [HiddenDim], new float[HiddenDim], false);

        _textProjW = Add(Parameters, "text_proj.weight", [HiddenDim, TextDim], NativeAutogradMath.InitXavierLinear(HiddenDim, TextDim, rng), true);
        _textProjB = Add(Parameters, "text_proj.bias", [HiddenDim], new float[HiddenDim], false);

        for (int l = 0; l < Depth; l++)
            _blocks.Add(new DitBlock(l, HiddenDim, HeadDim, SwiGluDim, Parameters, rng));

        _finalAdaW = Add(Parameters, "final_layer.adaLN_modulation.1.weight", [2 * HiddenDim, HiddenDim], new float[2 * HiddenDim * HiddenDim], true);
        _finalAdaB = Add(Parameters, "final_layer.adaLN_modulation.1.bias", [2 * HiddenDim], new float[2 * HiddenDim], false);
        _finalLinW = Add(Parameters, "final_layer.linear.weight", [patchDim, HiddenDim], new float[patchDim * HiddenDim], true);
        _finalLinB = Add(Parameters, "final_layer.linear.bias", [patchDim], new float[patchDim], false);

        foreach (var p in Parameters) p.InitEma();
    }

    private static NativeParam Add(List<NativeParam> list, string name, long[] shape, float[] data, bool decay)
    {
        var p = new NativeParam(name, shape, data, decay);
        list.Add(p);
        return p;
    }

    public void UpdateEma(float decay)
    {
        foreach (var p in Parameters) p.UpdateEma(decay);
    }

    public Dictionary<string, string> BuildMetadata(string modelName, int step, int stage) => new()
    {
        ["modelspec.title"] = modelName,
        ["modelspec.architecture"] = "haven_dit_rf",
        ["modelspec.prediction_type"] = "flow_matching",
        ["diffusion.source_architecture"] = "HavenDit",
        ["haven_dit.stage"] = stage.ToString(CultureInfo.InvariantCulture),
        ["haven_dit.step"] = step.ToString(CultureInfo.InvariantCulture),
        ["haven_dit.config_json"] = JsonSerializer.Serialize(new
        {
            latent_channels = LatentChannels,
            patch_size = PatchSize,
            hidden_dim = HiddenDim,
            depth = Depth,
            num_heads = NumHeads,
            swiglu_hidden_dim = SwiGluDim,
            text_dim = TextDim,
            max_text_tokens = MaxTextTokens,
            rope_theta = RopeTheta
        })
    };

    /// <summary>Inference-only HavenDiT velocity prediction (uses EMA weights when useEma=true).</summary>
    public float[] ForwardInference(float[] xLatent, int hLat, int wLat, float timestep, float[] textEmb, bool[] textMask, bool useEma = true)
    {
        int p = PatchSize, c = LatentChannels, d = HiddenDim, hd = HeadDim;
        int gh = hLat / p, gw = wLat / p, nTok = gh * gw, patchDim = c * p * p, nTxt = textMask.Length;

        float[] patches = Patchify(xLatent, c, hLat, wLat, p);
        float[] h = NativeAutogradMath.LinearForward(patches, nTok, patchDim, EmaView(_patchW, useEma), EmaView(_patchB, useEma), d);

        float[] sinEmb = BuildSinusoidalTimestep(timestep, 256);
        float[] t0 = NativeAutogradMath.SiluForward(NativeAutogradMath.LinearForward(sinEmb, 1, 256, EmaView(_tMlp0W, useEma), EmaView(_tMlp0B, useEma), d));
        float[] tEmb = NativeAutogradMath.LinearForward(t0, 1, d, EmaView(_tMlp2W, useEma), EmaView(_tMlp2B, useEma), d);
        float[] tSilu = NativeAutogradMath.SiluForward(tEmb);

        float[] ctx = NativeAutogradMath.LinearForward(textEmb, nTxt, TextDim, EmaView(_textProjW, useEma), EmaView(_textProjB, useEma), d);
        bool[] safeMask = (bool[])textMask.Clone();
        if (!safeMask.Any(m => m)) safeMask[0] = true;

        var (ropeCos, ropeSin) = NativeAutogradMath.Build2dRope(gh, gw, hd, RopeTheta);
        float attnScale = 1f / MathF.Sqrt(hd);

        foreach (var blk in _blocks)
        {
            float[] mod = NativeAutogradMath.LinearForward(tSilu, 1, d, EmaView(blk.AdaW, useEma), EmaView(blk.AdaB, useEma), 6 * d);
            float[] n1 = NativeAutogradMath.LayerNormForward(h, nTok, d, null, null, 1e-6f, out _, out _);
            float[] hMod1 = Modulate(n1, nTok, d, mod.AsSpan(0, d), mod.AsSpan(d, d));

            float[] q = NativeAutogradMath.HeadRmsNormForward(NativeAutogradMath.LinearForward(hMod1, nTok, d, EmaView(blk.SaQ, useEma), null, d), nTok, NumHeads, hd, EmaView(blk.SaQNorm, useEma), ropeCos, ropeSin, out _);
            float[] k = NativeAutogradMath.HeadRmsNormForward(NativeAutogradMath.LinearForward(hMod1, nTok, d, EmaView(blk.SaK, useEma), null, d), nTok, NumHeads, hd, EmaView(blk.SaKNorm, useEma), ropeCos, ropeSin, out _);
            float[] v = NativeAutogradMath.LinearForward(hMod1, nTok, d, EmaView(blk.SaV, useEma), null, d);
            float[] sa = NativeAutogradMath.MultiHeadAttentionForward(q, k, v, nTok, nTok, NumHeads, hd, attnScale, null, out _);
            float[] saOut = NativeAutogradMath.LinearForward(sa, nTok, d, EmaView(blk.SaO, useEma), null, d);
            AddGated(h, saOut, nTok, d, mod.AsSpan(2 * d, d));

            float[] nC = NativeAutogradMath.LayerNormForward(h, nTok, d, null, null, 1e-6f, out _, out _);
            float[] cq = NativeAutogradMath.HeadRmsNormForward(NativeAutogradMath.LinearForward(nC, nTok, d, EmaView(blk.CaQ, useEma), null, d), nTok, NumHeads, hd, EmaView(blk.CaQNorm, useEma), null, null, out _);
            float[] ck = NativeAutogradMath.HeadRmsNormForward(NativeAutogradMath.LinearForward(ctx, nTxt, d, EmaView(blk.CaK, useEma), null, d), nTxt, NumHeads, hd, EmaView(blk.CaKNorm, useEma), null, null, out _);
            float[] cv = NativeAutogradMath.LinearForward(ctx, nTxt, d, EmaView(blk.CaV, useEma), null, d);
            float[] ca = NativeAutogradMath.MultiHeadAttentionForward(cq, ck, cv, nTok, nTxt, NumHeads, hd, attnScale, safeMask, out _);
            float[] caOut = NativeAutogradMath.LinearForward(ca, nTok, d, EmaView(blk.CaO, useEma), null, d);
            NativeAutogradMath.AddInPlace(h, caOut);

            float[] n2 = NativeAutogradMath.LayerNormForward(h, nTok, d, null, null, 1e-6f, out _, out _);
            float[] hMod2 = Modulate(n2, nTok, d, mod.AsSpan(3 * d, d), mod.AsSpan(4 * d, d));
            float[] fg = NativeAutogradMath.SiluForward(NativeAutogradMath.LinearForward(hMod2, nTok, d, EmaView(blk.WGate, useEma), null, SwiGluDim));
            float[] fu = NativeAutogradMath.LinearForward(hMod2, nTok, d, EmaView(blk.WUp, useEma), null, SwiGluDim);
            for (int i = 0; i < fg.Length; i++) fg[i] *= fu[i];
            float[] fOut = NativeAutogradMath.LinearForward(fg, nTok, SwiGluDim, EmaView(blk.WDown, useEma), null, d);
            AddGated(h, fOut, nTok, d, mod.AsSpan(5 * d, d));
        }

        float[] fMod = NativeAutogradMath.LinearForward(tSilu, 1, d, EmaView(_finalAdaW, useEma), EmaView(_finalAdaB, useEma), 2 * d);
        float[] nFin = NativeAutogradMath.LayerNormForward(h, nTok, d, null, null, 1e-6f, out _, out _);
        float[] hFin = Modulate(nFin, nTok, d, fMod.AsSpan(0, d), fMod.AsSpan(d, d));
        float[] outTok = NativeAutogradMath.LinearForward(hFin, nTok, d, EmaView(_finalLinW, useEma), EmaView(_finalLinB, useEma), patchDim);
        return Unpatchify(outTok, c, hLat, wLat, p);
    }

    /// <summary>Full forward + exact analytical backward for Rectified Flow velocity MSE loss. Returns loss & dTextEmb.</summary>
    public float ForwardAndBackward(
        float[] xLatent, int hLat, int wLat,
        float timestep, float[] textEmb, bool[] textMask,
        float[] vTarget, float gradScale,
        out float[] dTextEmb, out float[] dXLatent)
    {
        int p = PatchSize, c = LatentChannels, d = HiddenDim, hd = HeadDim;
        int gh = hLat / p, gw = wLat / p, nTok = gh * gw, patchDim = c * p * p, nTxt = textMask.Length;

        // 1. Patchify & Embed
        float[] patches = Patchify(xLatent, c, hLat, wLat, p);
        float[] h = NativeAutogradMath.LinearForward(patches, nTok, patchDim, _patchW, _patchB, d);

        // 2. Sinusoidal Timestep MLP
        float[] sinEmb = BuildSinusoidalTimestep(timestep, 256);
        float[] t0Pre = NativeAutogradMath.LinearForward(sinEmb, 1, 256, _tMlp0W, _tMlp0B, d);
        float[] t0 = NativeAutogradMath.SiluForward(t0Pre);
        float[] tEmb = NativeAutogradMath.LinearForward(t0, 1, d, _tMlp2W, _tMlp2B, d);
        float[] tSilu = NativeAutogradMath.SiluForward(tEmb);

        // 3. Text Projection
        float[] ctx = NativeAutogradMath.LinearForward(textEmb, nTxt, TextDim, _textProjW, _textProjB, d);
        bool[] safeMask = (bool[])textMask.Clone();
        if (!safeMask.Any(m => m)) safeMask[0] = true;

        var (ropeCos, ropeSin) = NativeAutogradMath.Build2dRope(gh, gw, hd, RopeTheta);
        float attnScale = 1f / MathF.Sqrt(hd);

        // 4. Blocks Forward
        var caches = new List<BlockCache>(_blocks.Count);
        foreach (var blk in _blocks)
        {
            float[] hIn = (float[])h.Clone();
            float[] mod = NativeAutogradMath.LinearForward(tSilu, 1, d, blk.AdaW, blk.AdaB, 6 * d);

            // Self-Attention
            float[] n1 = NativeAutogradMath.LayerNormForward(hIn, nTok, d, null, null, 1e-6f, out float[] m1, out float[] is1);
            float[] hMod1 = Modulate(n1, nTok, d, mod.AsSpan(0, d), mod.AsSpan(d, d));
            float[] qRaw = NativeAutogradMath.LinearForward(hMod1, nTok, d, blk.SaQ, null, d);
            float[] kRaw = NativeAutogradMath.LinearForward(hMod1, nTok, d, blk.SaK, null, d);
            float[] v = NativeAutogradMath.LinearForward(hMod1, nTok, d, blk.SaV, null, d);
            float[] qRope = NativeAutogradMath.HeadRmsNormForward(qRaw, nTok, NumHeads, hd, blk.SaQNorm, ropeCos, ropeSin, out float[] qInv);
            float[] kRope = NativeAutogradMath.HeadRmsNormForward(kRaw, nTok, NumHeads, hd, blk.SaKNorm, ropeCos, ropeSin, out float[] kInv);
            float[] saAttn = NativeAutogradMath.MultiHeadAttentionForward(qRope, kRope, v, nTok, nTok, NumHeads, hd, attnScale, null, out float[] saW);
            float[] saOut = NativeAutogradMath.LinearForward(saAttn, nTok, d, blk.SaO, null, d);

            float[] hAfterSa = (float[])hIn.Clone();
            AddGated(hAfterSa, saOut, nTok, d, mod.AsSpan(2 * d, d));

            // Cross-Attention
            float[] nC = NativeAutogradMath.LayerNormForward(hAfterSa, nTok, d, null, null, 1e-6f, out float[] mC, out float[] isC);
            float[] cqRaw = NativeAutogradMath.LinearForward(nC, nTok, d, blk.CaQ, null, d);
            float[] ckRaw = NativeAutogradMath.LinearForward(ctx, nTxt, d, blk.CaK, null, d);
            float[] cv = NativeAutogradMath.LinearForward(ctx, nTxt, d, blk.CaV, null, d);
            float[] cqN = NativeAutogradMath.HeadRmsNormForward(cqRaw, nTok, NumHeads, hd, blk.CaQNorm, null, null, out float[] cqInv);
            float[] ckN = NativeAutogradMath.HeadRmsNormForward(ckRaw, nTxt, NumHeads, hd, blk.CaKNorm, null, null, out float[] ckInv);
            float[] caAttn = NativeAutogradMath.MultiHeadAttentionForward(cqN, ckN, cv, nTok, nTxt, NumHeads, hd, attnScale, safeMask, out float[] caW);
            float[] caOut = NativeAutogradMath.LinearForward(caAttn, nTok, d, blk.CaO, null, d);

            float[] hAfterCa = new float[hAfterSa.Length];
            for (int i = 0; i < hAfterCa.Length; i++) hAfterCa[i] = hAfterSa[i] + caOut[i];

            // SwiGLU FFN
            float[] n2 = NativeAutogradMath.LayerNormForward(hAfterCa, nTok, d, null, null, 1e-6f, out float[] m2, out float[] is2);
            float[] hMod2 = Modulate(n2, nTok, d, mod.AsSpan(3 * d, d), mod.AsSpan(4 * d, d));
            float[] fGate = NativeAutogradMath.LinearForward(hMod2, nTok, d, blk.WGate, null, SwiGluDim);
            float[] fUp = NativeAutogradMath.LinearForward(hMod2, nTok, d, blk.WUp, null, SwiGluDim);
            float[] fSilu = NativeAutogradMath.SiluForward(fGate);
            float[] fProd = new float[fSilu.Length];
            for (int i = 0; i < fProd.Length; i++) fProd[i] = fSilu[i] * fUp[i];
            float[] fOut = NativeAutogradMath.LinearForward(fProd, nTok, SwiGluDim, blk.WDown, null, d);

            h = (float[])hAfterCa.Clone();
            AddGated(h, fOut, nTok, d, mod.AsSpan(5 * d, d));

            caches.Add(new BlockCache(
                hIn, mod, n1, m1, is1, hMod1,
                qRaw, kRaw, v, qInv, kInv, qRope, kRope, saW, saAttn, saOut,
                hAfterSa, nC, mC, isC, cqRaw, ckRaw, cv, cqInv, ckInv, cqN, ckN, caW, caAttn,
                hAfterCa, n2, m2, is2, hMod2, fGate, fUp, fSilu, fProd, fOut));
        }

        // 5. Final Layer & Velocity MSE Loss
        float[] fMod = NativeAutogradMath.LinearForward(tSilu, 1, d, _finalAdaW, _finalAdaB, 2 * d);
        float[] nFin = NativeAutogradMath.LayerNormForward(h, nTok, d, null, null, 1e-6f, out float[] mFin, out float[] isFin);
        float[] hFin = Modulate(nFin, nTok, d, fMod.AsSpan(0, d), fMod.AsSpan(d, d));
        float[] outTok = NativeAutogradMath.LinearForward(hFin, nTok, d, _finalLinW, _finalLinB, patchDim);
        float[] vPred = Unpatchify(outTok, c, hLat, wLat, p);

        double mseSum = 0.0;
        float invN = 1f / vPred.Length;
        float[] dVPred = new float[vPred.Length];
        for (int i = 0; i < vPred.Length; i++)
        {
            float diff = vPred[i] - vTarget[i];
            mseSum += diff * diff;
            dVPred[i] = 2f * diff * invN * gradScale;
        }
        float loss = (float)(mseSum * invN);

        // 6. Final Layer Backward
        float[] dOutTok = Patchify(dVPred, c, hLat, wLat, p);
        float[] dHFin = NativeAutogradMath.LinearBackward(hFin, dOutTok, nTok, d, _finalLinW, _finalLinB, patchDim);

        float[] dFMod = new float[2 * d];
        float[] dNFin = ModulateBackward(dHFin, nFin, nTok, d, fMod.AsSpan(d, d), dFMod.AsSpan(0, d), dFMod.AsSpan(d, d));
        float[] dTSiluTotal = NativeAutogradMath.LinearBackward(tSilu, dFMod, 1, d, _finalAdaW, _finalAdaB, 2 * d);
        float[] dH = NativeAutogradMath.LayerNormBackward(h, dNFin, nTok, d, null, null, mFin, isFin);

        // 7. Blocks Backward
        float[] dCtxTotal = new float[ctx.Length];
        for (int l = _blocks.Count - 1; l >= 0; l--)
        {
            var blk = _blocks[l];
            var bc = caches[l];
            float[] dMod = new float[6 * d];

            // FFN backward
            float[] dFOut = GateBackward(dH, bc.FOut, nTok, d, bc.Mod.AsSpan(5 * d, d), dMod.AsSpan(5 * d, d));
            float[] dFProd = NativeAutogradMath.LinearBackward(bc.FProd, dFOut, nTok, SwiGluDim, blk.WDown, null, d);
            float[] dFSilu = new float[dFProd.Length];
            float[] dFUp = new float[dFProd.Length];
            for (int i = 0; i < dFProd.Length; i++)
            {
                dFSilu[i] = dFProd[i] * bc.FUp[i];
                dFUp[i] = dFProd[i] * bc.FSiluGate[i];
            }
            float[] dFGate = NativeAutogradMath.SiluBackward(bc.FGate, dFSilu);
            float[] dHMod2 = NativeAutogradMath.LinearBackward(bc.HMod2, dFGate, nTok, d, blk.WGate, null, SwiGluDim);
            NativeAutogradMath.AddInPlace(dHMod2, NativeAutogradMath.LinearBackward(bc.HMod2, dFUp, nTok, d, blk.WUp, null, SwiGluDim));
            float[] dN2 = ModulateBackward(dHMod2, bc.N2, nTok, d, bc.Mod.AsSpan(4 * d, d), dMod.AsSpan(3 * d, d), dMod.AsSpan(4 * d, d));
            float[] dHAfterCa = NativeAutogradMath.LayerNormBackward(bc.HAfterCa, dN2, nTok, d, null, null, bc.M2, bc.Is2);
            NativeAutogradMath.AddInPlace(dHAfterCa, dH);

            // Cross-Attention backward
            float[] dCaAttn = NativeAutogradMath.LinearBackward(bc.CaAttn, dHAfterCa, nTok, d, blk.CaO, null, d);
            var (dCqN, dCkN, dCv) = NativeAutogradMath.MultiHeadAttentionBackward(bc.CqNorm, bc.CkNorm, bc.Cv, bc.CaAttnW, dCaAttn, nTok, nTxt, NumHeads, hd, attnScale);
            float[] dCqRaw = NativeAutogradMath.HeadRmsNormBackward(bc.CqRaw, dCqN, nTok, NumHeads, hd, blk.CaQNorm, null, null, bc.CqInvRms);
            float[] dCkRaw = NativeAutogradMath.HeadRmsNormBackward(bc.CkRaw, dCkN, nTxt, NumHeads, hd, blk.CaKNorm, null, null, bc.CkInvRms);
            float[] dNC = NativeAutogradMath.LinearBackward(bc.NCross, dCqRaw, nTok, d, blk.CaQ, null, d);
            NativeAutogradMath.AddInPlace(dCtxTotal, NativeAutogradMath.LinearBackward(ctx, dCkRaw, nTxt, d, blk.CaK, null, d));
            NativeAutogradMath.AddInPlace(dCtxTotal, NativeAutogradMath.LinearBackward(ctx, dCv, nTxt, d, blk.CaV, null, d));
            float[] dHAfterSa = NativeAutogradMath.LayerNormBackward(bc.HAfterSa, dNC, nTok, d, null, null, bc.MC, bc.IsC);
            NativeAutogradMath.AddInPlace(dHAfterSa, dHAfterCa);

            // Self-Attention backward
            float[] dSaOut = GateBackward(dHAfterSa, bc.SaOut, nTok, d, bc.Mod.AsSpan(2 * d, d), dMod.AsSpan(2 * d, d));
            float[] dSaAttn = NativeAutogradMath.LinearBackward(bc.SaAttn, dSaOut, nTok, d, blk.SaO, null, d);
            var (dQRope, dKRope, dV) = NativeAutogradMath.MultiHeadAttentionBackward(bc.QRope, bc.KRope, bc.V, bc.SaAttnW, dSaAttn, nTok, nTok, NumHeads, hd, attnScale);
            float[] dQRaw = NativeAutogradMath.HeadRmsNormBackward(bc.QRaw, dQRope, nTok, NumHeads, hd, blk.SaQNorm, ropeCos, ropeSin, bc.QInvRms);
            float[] dKRaw = NativeAutogradMath.HeadRmsNormBackward(bc.KRaw, dKRope, nTok, NumHeads, hd, blk.SaKNorm, ropeCos, ropeSin, bc.KInvRms);
            float[] dHMod1 = NativeAutogradMath.LinearBackward(bc.HMod1, dQRaw, nTok, d, blk.SaQ, null, d);
            NativeAutogradMath.AddInPlace(dHMod1, NativeAutogradMath.LinearBackward(bc.HMod1, dKRaw, nTok, d, blk.SaK, null, d));
            NativeAutogradMath.AddInPlace(dHMod1, NativeAutogradMath.LinearBackward(bc.HMod1, dV, nTok, d, blk.SaV, null, d));
            float[] dN1 = ModulateBackward(dHMod1, bc.N1, nTok, d, bc.Mod.AsSpan(d, d), dMod.AsSpan(0, d), dMod.AsSpan(d, d));
            dH = NativeAutogradMath.LayerNormBackward(bc.HIn, dN1, nTok, d, null, null, bc.M1, bc.Is1);
            NativeAutogradMath.AddInPlace(dH, dHAfterSa);

            NativeAutogradMath.AddInPlace(dTSiluTotal, NativeAutogradMath.LinearBackward(tSilu, dMod, 1, d, blk.AdaW, blk.AdaB, 6 * d));
        }

        // 8. Text Projection, Timestep MLP, and Patch Embed Backward
        dTextEmb = NativeAutogradMath.LinearBackward(textEmb, dCtxTotal, nTxt, TextDim, _textProjW, _textProjB, d);

        float[] dTEmb = NativeAutogradMath.SiluBackward(tEmb, dTSiluTotal);
        float[] dT0 = NativeAutogradMath.LinearBackward(t0, dTEmb, 1, d, _tMlp2W, _tMlp2B, d);
        float[] dT0Pre = NativeAutogradMath.SiluBackward(t0Pre, dT0);
        _ = NativeAutogradMath.LinearBackward(sinEmb, dT0Pre, 1, 256, _tMlp0W, _tMlp0B, d);

        float[] dPatches = NativeAutogradMath.LinearBackward(patches, dH, nTok, patchDim, _patchW, _patchB, d);
        dXLatent = Unpatchify(dPatches, c, hLat, wLat, p);
        return loss;
    }

    public float[] SampleRectifiedFlow(
        int latH, int latW, float[] condEmb, bool[] condMask,
        int steps = 16, float cfgScale = 4.5f, int seed = 42)
    {
        var rng = new Random(seed);
        int len = LatentChannels * latH * latW;
        float[] x = NativeAutogradMath.InitNormal(len, 1f, rng);
        float[] uncondEmb = new float[condEmb.Length];
        bool[] uncondMask = new bool[condMask.Length];

        int nTok = Math.Max(1, (latH / PatchSize) * (latW / PatchSize));
        for (int s = 0; s < steps; s++)
        {
            float tCur = NativeAutogradMath.ApplyResolutionTimestepShift(1f - (float)s / steps, nTok);
            float tNext = NativeAutogradMath.ApplyResolutionTimestepShift(1f - (float)(s + 1) / steps, nTok);
            float dt = tCur - tNext;
            float[] vCond = ForwardInference(x, latH, latW, tCur, condEmb, condMask, useEma: true);
            if (cfgScale > 1f)
            {
                float[] vUncond = ForwardInference(x, latH, latW, tCur, uncondEmb, uncondMask, useEma: true);
                for (int i = 0; i < len; i++)
                    x[i] -= dt * (vUncond[i] + cfgScale * (vCond[i] - vUncond[i]));
            }
            else
            {
                for (int i = 0; i < len; i++) x[i] -= dt * vCond[i];
            }
        }
        return x;
    }

    private static NativeParam EmaView(NativeParam p, bool useEma) =>
        useEma ? p.AsEmaReadOnlyView() : p;

    private static float[] Patchify(float[] x, int c, int h, int w, int p)
    {
        int gh = h / p, gw = w / p, patchDim = c * p * p;
        float[] tokens = new float[gh * gw * patchDim];
        for (int py = 0; py < gh; py++)
            for (int px = 0; px < gw; px++)
            {
                int dst = (py * gw + px) * patchDim;
                int k = 0;
                for (int ch = 0; ch < c; ch++)
                {
                    int chOff = ch * h * w;
                    for (int dy = 0; dy < p; dy++)
                    {
                        int row = chOff + (py * p + dy) * w + px * p;
                        for (int dx = 0; dx < p; dx++) tokens[dst + k++] = x[row + dx];
                    }
                }
            }
        return tokens;
    }

    private static float[] Unpatchify(float[] tokens, int c, int h, int w, int p)
    {
        int gh = h / p, gw = w / p, patchDim = c * p * p;
        float[] x = new float[c * h * w];
        for (int py = 0; py < gh; py++)
            for (int px = 0; px < gw; px++)
            {
                int src = (py * gw + px) * patchDim;
                int k = 0;
                for (int ch = 0; ch < c; ch++)
                {
                    int chOff = ch * h * w;
                    for (int dy = 0; dy < p; dy++)
                    {
                        int row = chOff + (py * p + dy) * w + px * p;
                        for (int dx = 0; dx < p; dx++) x[row + dx] = tokens[src + k++];
                    }
                }
            }
        return x;
    }

    private static float[] BuildSinusoidalTimestep(float t, int freqDim)
    {
        int half = freqDim / 2;
        float[] emb = new float[freqDim];
        float tScaled = t * 1000f;
        float logMax = MathF.Log(10000f);
        for (int i = 0; i < half; i++)
        {
            float arg = tScaled * MathF.Exp(-logMax * i / half);
            emb[i] = MathF.Cos(arg);
            emb[half + i] = MathF.Sin(arg);
        }
        return emb;
    }

    private static float[] Modulate(float[] x, int rows, int d, ReadOnlySpan<float> shift, ReadOnlySpan<float> scale)
    {
        float[] y = new float[x.Length];
        for (int r = 0; r < rows; r++)
        {
            int off = r * d;
            for (int j = 0; j < d; j++) y[off + j] = x[off + j] * (1f + scale[j]) + shift[j];
        }
        return y;
    }

    private static float[] ModulateBackward(float[] dY, float[] xNorm, int rows, int d, ReadOnlySpan<float> scale, Span<float> dShift, Span<float> dScale)
    {
        float[] dXNorm = new float[dY.Length];
        for (int r = 0; r < rows; r++)
        {
            int off = r * d;
            for (int j = 0; j < d; j++)
            {
                float dy = dY[off + j];
                dShift[j] += dy;
                dScale[j] += dy * xNorm[off + j];
                dXNorm[off + j] = dy * (1f + scale[j]);
            }
        }
        return dXNorm;
    }

    private static void AddGated(float[] dst, float[] add, int rows, int d, ReadOnlySpan<float> gate)
    {
        for (int r = 0; r < rows; r++)
        {
            int off = r * d;
            for (int j = 0; j < d; j++) dst[off + j] += gate[j] * add[off + j];
        }
    }

    private static float[] GateBackward(float[] dOut, float[] branch, int rows, int d, ReadOnlySpan<float> gate, Span<float> dGate)
    {
        float[] dBranch = new float[dOut.Length];
        for (int r = 0; r < rows; r++)
        {
            int off = r * d;
            for (int j = 0; j < d; j++)
            {
                float dy = dOut[off + j];
                dGate[j] += dy * branch[off + j];
                dBranch[off + j] = dy * gate[j];
            }
        }
        return dBranch;
    }
}

// ==================== 4. ZERO-PYTHON NATIVE C# CLEAN-ROOM TRAINER ENGINE ====================

/// <summary>
/// 100% Zero-Python, Zero-NuGet .NET 10 AVX2/FMA SIMD from-scratch training engine for Clean-Room
/// Diffusion Forge models (Phase 1 KL-VAE + Phase 2 Joint CleanRoomTextEncoder &amp; Rectified Flow HavenDiT).
/// Produces 100% interchangeable SafeTensors checkpoints, metrics.jsonl, ColorScopeTelemetry, and sample grids.
/// </summary>
public static partial class NativeScratchTrainer
{
    private static readonly UTF8Encoding Utf8NoBom = new(encoderShouldEmitUTF8Identifier: false);

    [GeneratedRegex(@"_step(\d+)")]
    private static partial Regex StepNumberRegex();

    public static Task<(int ExitCode, bool StoppedCleanly)> RunTrainingAsync(
        TrainingRunOptions options,
        ScratchDitProfile profile,
        string resolvedDir,
        string resolvedShards,
        string resolvedRaw,
        IProgress<string>? log,
        IProgress<TrainingTelemetryEvent>? telemetry,
        CancellationToken ct) =>
        Task.Run(() => RunTrainingSync(options, profile, resolvedDir, resolvedShards, resolvedRaw, log, telemetry, ct), ct);

    private static (int ExitCode, bool StoppedCleanly) RunTrainingSync(
        TrainingRunOptions options,
        ScratchDitProfile profile,
        string dir,
        string shardsDir,
        string rawDir,
        IProgress<string>? log,
        IProgress<TrainingTelemetryEvent>? telemetry,
        CancellationToken ct)
    {
        string phase = options.Phase.Trim().ToLowerInvariant();
        string outDir = Path.Combine(dir, "out");
        Directory.CreateDirectory(outDir);
        ClearStopSentinel(outDir);

        bool useCalibration = options.InjectCalibrationPriorsOverride ?? profile.InjectCalibrationPriors;
        bool useSmartAug = options.SmartAugmentationsOverride ?? profile.SmartAugmentations;
        bool usePatchGan = options.EnableVaePatchGanOverride ?? profile.EnableVaePatchGan;
        bool useAspectBucket = options.EnableAspectBucketingOverride ?? profile.EnableAspectBucketing;
        bool useLatentCache = options.UseLatentCacheOverride ?? true;
        var gpuInfo = NativeGpuCompute.Probe();
        string simdTag = (Avx2.IsSupported && Fma.IsSupported) ? "AVX2+FMA" : "SIMD";
        string computeTag = gpuInfo.Kind switch
        {
            NativeComputeKind.CudaCuBlas => $"CUDA/cuBLAS ({gpuInfo.DeviceName} — Zero Python)",
            NativeComputeKind.VulkanCompute => $"Vulkan Compute ({gpuInfo.DeviceName} — Zero Python)",
            _ => $"CPU (Native C# {simdTag} — Zero Python)"
        };

        if (phase == "precache")
        {
            int stage = Math.Max(1, options.Stage);
            int targetRes = options.ResolutionOverride > 0
                ? options.ResolutionOverride
                : (profile.Stages.Count > 0 ? profile.Stages[Math.Clamp(stage - 1, 0, profile.Stages.Count - 1)].Resolution : 128);
            string vaePath = Path.Combine(outDir, $"{profile.ModelName}_vae.safetensors");
            string cacheDir = NativeLatentCache.GetCacheDirectory(outDir, targetRes, useAspectBucket);
            _ = NativeLatentCache.Build(vaePath, shardsDir, rawDir, cacheDir, targetRes, profile.PatchSize, useAspectBucket, includeFlipTwins: useSmartAug, log: log, telemetry: telemetry, ct: ct);
            return (0, false);
        }

        if (phase is "vae" or "all")
        {
            string completedVae = Path.Combine(outDir, $"{profile.ModelName}_vae.safetensors");
            if (phase == "all" && !options.SyntheticSmokeTest && File.Exists(completedVae))
            {
                log?.Report($"[Native C# Train] Found completed Clean-Room KL-VAE ({Path.GetFileName(completedVae)}) — skipping Phase 1 and continuing to Phase 2 DiT.");
            }
            else
            {
                var (rc, stopped) = RunPhaseVae(options, profile, outDir, shardsDir, rawDir, useCalibration, useSmartAug, usePatchGan, useAspectBucket, computeTag, log, telemetry, ct);
                if (rc != 0 || stopped || phase == "vae") return (rc, stopped);
            }
        }

        if (phase == "all" && !options.SyntheticSmokeTest && useLatentCache)
        {
            int stage = Math.Max(1, options.Stage);
            int targetRes = options.ResolutionOverride > 0
                ? options.ResolutionOverride
                : (profile.Stages.Count > 0 ? profile.Stages[Math.Clamp(stage - 1, 0, profile.Stages.Count - 1)].Resolution : 128);
            string vaePath = Path.Combine(outDir, $"{profile.ModelName}_vae.safetensors");
            string cacheDir = NativeLatentCache.GetCacheDirectory(outDir, targetRes, useAspectBucket);
            if (File.Exists(vaePath) && !NativeLatentCache.TryLoadValidManifest(cacheDir, vaePath, targetRes, useAspectBucket, out _))
            {
                log?.Report($"[Native C# Train] Auto-building FP16 Clean-Room .dflat latent cache at {targetRes}px before Phase 2 DiT...");
                NativeLatentCache.Build(vaePath, shardsDir, rawDir, cacheDir, targetRes, profile.PatchSize, useAspectBucket, includeFlipTwins: useSmartAug, log: log, telemetry: telemetry, ct: ct);
            }
        }

        if (phase is "dit" or "all")
        {
            return RunPhaseDit(options, profile, outDir, shardsDir, rawDir, useCalibration, useSmartAug, useAspectBucket, useLatentCache, computeTag, log, telemetry, ct);
        }

        return (0, false);
    }

    // ==================== PHASE 1: CLEAN-ROOM KL-VAE ====================

    private static (int ExitCode, bool StoppedCleanly) RunPhaseVae(
        TrainingRunOptions options,
        ScratchDitProfile profile,
        string outDir,
        string shardsDir,
        string rawDir,
        bool injectCalibration,
        bool smartAug,
        bool usePatchGan,
        bool useAspectBucket,
        string computeTag,
        IProgress<string>? log,
        IProgress<TrainingTelemetryEvent>? telemetry,
        CancellationToken ct)
    {
        int defaultRes = profile.Stages.Count > 0 ? profile.Stages[0].Resolution : 128;
        int resolution = options.ResolutionOverride > 0 ? options.ResolutionOverride : defaultRes;
        int maxSteps = options.MaxStepsOverride > 0 ? options.MaxStepsOverride : profile.VaeTrainSteps;
        int batchSize = options.BatchSizeOverride > 0 ? options.BatchSizeOverride : 8;
        float baseLr = (float)profile.VaeLearningRate;
        float klWeight = (float)profile.VaeKlWeight;
        int valEvery = Math.Max(0, profile.ValidationEverySteps);
        int saveEvery = profile.CheckpointEverySteps > 0 ? Math.Min(profile.CheckpointEverySteps, 250) : 0;
        int bucketAlign = Math.Max(8, profile.EffectiveVaeDownsample * Math.Max(1, profile.PatchSize));

        var vae = new NativeCleanRoomVae(profile.LatentChannels, profile.VaeBaseChannels, profile.EffectiveVaeDownsample);
        var patchDisc = usePatchGan ? new NativePatchDiscriminator(seed: 1337) : null;
        int discStart = maxSteps >= 12 ? Math.Min(200, Math.Max(2, maxSteps / 6)) : Math.Max(1, maxSteps / 2);
        int startStep = 0;

        string latestVae = Path.Combine(outDir, $"{profile.ModelName}_vae_latest.safetensors");
        if (!options.SyntheticSmokeTest && File.Exists(latestVae))
        {
            var meta = NativeAutogradMath.LoadSafeTensorsIntoParams(latestVae, vae.Parameters);
            if (meta.TryGetValue("haven_vae.step", out string? stStr) && int.TryParse(stStr, CultureInfo.InvariantCulture, out int parsedSt))
                startStep = parsedSt;
            string optBin = Path.Combine(outDir, "checkpoints", $"{profile.ModelName}_vae_latest_opt.bin");
            int optStep = NativeAutogradMath.TryLoadNativeOptimizerState(optBin, vae.Parameters);
            if (startStep == 0 && optStep > 0) startStep = optStep;
            log?.Report($"[Native C# VAE] Resumed from {Path.GetFileName(latestVae)} at step {startStep:N0}/{maxSteps:N0}.");
        }

        if (startStep == 0)
        {
            try { string mp = Path.Combine(outDir, "metrics.jsonl"); if (File.Exists(mp)) File.Delete(mp); } catch { }
        }

        using var loader = options.SyntheticSmokeTest ? null : new NativeStreamingSampleLoader(shardsDir, rawDir, log, ct);
        if (!options.SyntheticSmokeTest && (loader is null || !loader.HasData))
            throw new InvalidOperationException("No training images found in shards or raw images directory.");

        using IEnumerator<(byte[] Bytes, string Caption)>? stream = loader?.EnumerateShuffledForever(42 + startStep).GetEnumerator();
        var augRng = new Random(42 + startStep + 1337);

        EmitTelemetry(new TrainingTelemetryEvent
        {
            EventType = "start", Phase = "vae", Stage = 0, Step = startStep, TotalSteps = maxSteps, Parameters = vae.ParameterCount
        }, outDir, telemetry);

        log?.Report($"[Kernel] Device: {computeTag} | VAE {vae.ParameterCount / 1e6:0.0}M params ({profile.LatentChannels}-ch) | res={resolution}px | batch=1x{batchSize} (eff {batchSize}) | 2-scale+Laplacian+chroma{(usePatchGan ? $"+PatchGAN@{discStart}" : "")} | aspect_buckets={(useAspectBucket ? "ON" : "OFF")} | priors={(injectCalibration ? "ON(5%)" : "OFF")} | smart_aug={(smartAug ? "ON" : "OFF")} | auto-checkpoint every {saveEvery} steps.");

        int warmup = Math.Min(200, Math.Max(10, maxSteps / 15));
        var sw = Stopwatch.StartNew();
        int stepsThisRun = 0;

        for (int step = startStep + 1; step <= maxSteps; step++)
        {
            ct.ThrowIfCancellationRequested();

            float lr = NativeAutogradMath.CosineLr(step - 1, maxSteps, baseLr, warmup);
            float klScale = klWeight * MathF.Min(1f, (float)step / MathF.Max(1f, warmup * 2f));
            bool wantSample = valEvery > 0 && (step % valEvery == 0 || step == maxSteps);
            bool discTrainActive = patchDisc is not null && step >= discStart;
            float advWeight = (patchDisc is not null && step > discStart)
                ? 0.05f * MathF.Min(1f, (float)(step - discStart) / MathF.Max(1f, MathF.Min(200f, discStart)))
                : 0f;

            vae.ZeroGrad();
            double accumLoss = 0.0;
            float gradScale = 1f / batchSize;
            var sampleTargets = wantSample ? new List<float[]>(4) : null;
            var sampleRecons = wantSample ? new List<float[]>(4) : null;
            var discPairs = discTrainActive ? new List<(float[] RealX, float[] FakeX, int H, int W)>(batchSize) : null;
            float[]? lastX = null, lastRecon = null;
            int lastH = resolution, lastW = resolution;

            for (int mb = 0; mb < batchSize; mb++)
            {
                ct.ThrowIfCancellationRequested();
                bool allowBucket = useAspectBucket && !wantSample && !options.SyntheticSmokeTest;
                var (x, bh, bw) = NextVaeSample(options.SyntheticSmokeTest, injectCalibration && !wantSample, smartAug, allowBucket, resolution, bucketAlign, augRng, stream);
                float sampleLoss = vae.ForwardAndBackward(
                    x, bh, bw, klScale, gradScale, augRng, out float[] recon,
                    patchDisc: advWeight > 0f ? patchDisc : null, advWeight: advWeight);
                accumLoss += sampleLoss * gradScale;

                if (discPairs is not null)
                    discPairs.Add((x, recon, bh, bw));

                if (wantSample && sampleTargets!.Count < 4)
                {
                    sampleTargets.Add(x);
                    sampleRecons!.Add(recon);
                }
                if (mb == batchSize - 1)
                {
                    lastX = x;
                    lastRecon = recon;
                    lastH = bh;
                    lastW = bw;
                }
            }

            NativeAutogradMath.ClipGradNorm(vae.Parameters, 1.0f);
            NativeAutogradMath.AdamWStep(vae.Parameters, step, lr, beta1: 0.9f, beta2: 0.99f, weightDecay: 1e-4f);
            vae.ZeroGrad();

            double dLoss = 0.0;
            if (patchDisc is not null && discPairs is { Count: > 0 })
            {
                patchDisc.ZeroGrad();
                foreach (var (rx, fx, bh, bw) in discPairs)
                    dLoss += patchDisc.HingeDiscriminatorStepBackward(rx, fx, bh, bw, gradScale) * gradScale;
                NativeAutogradMath.ClipGradNorm(patchDisc.Parameters, 1.0f);
                NativeAutogradMath.AdamWStep(patchDisc.Parameters, step, lr * 0.5f, beta1: 0.5f, beta2: 0.99f, weightDecay: 1e-4f);
                patchDisc.ZeroGrad();
            }

            stepsThisRun++;

            string samplePath = "";
            if (wantSample && sampleTargets is not null && sampleRecons is not null && sampleTargets.Count > 0)
            {
                string sp = Path.Combine(outDir, "samples", $"vae_step_{step:D6}.png");
                samplePath = NativeAutogradMath.SaveSampleGridPng(sampleRecons, sampleTargets, resolution, resolution, sp);
            }

            ColorScopeTelemetry? color = (lastRecon is not null && lastX is not null)
                ? NativeAutogradMath.ComputeColorTelemetry(lastRecon, lastX, lastH, lastW)
                : null;

            double sps = Math.Round(stepsThisRun / Math.Max(1e-3, sw.Elapsed.TotalSeconds), 2);
            var stepEv = new TrainingTelemetryEvent
            {
                EventType = "step",
                Phase = "vae",
                Stage = 0,
                Step = step,
                TotalSteps = maxSteps,
                Loss = Math.Round(accumLoss, 5),
                LearningRate = lr,
                StepsPerSec = sps,
                SampleImagePath = samplePath,
                Color = color
            };
            EmitTelemetry(stepEv, outDir, telemetry);
            string colorTag = color is { ColorAccuracyPct: >= 0 } ? $" | color={color.ColorAccuracyPct:0.0}%" : "";
            string discTag = discTrainActive ? $" | d_loss={dLoss:0.000}" : "";
            log?.Report($"[VAE] step {step}/{maxSteps} | loss={stepEv.Loss:0.00000}{discTag}{colorTag} | lr={lr:0.##E-0} | {sps:0.00} step/s");

            if (saveEvery > 0 && step % saveEvery == 0 && step < maxSteps)
            {
                string saved = SaveVaeCheckpoint(vae, outDir, profile.ModelName, step);
                log?.Report($"[VAE] Saved periodic checkpoint (step {step:N0}/{maxSteps:N0}) -> {Path.GetFileName(saved)}");
            }

            if (ShouldStop(outDir))
            {
                string saved = SaveVaeCheckpoint(vae, outDir, profile.ModelName, step);
                ClearStopSentinel(outDir);
                log?.Report($"[VAE] Graceful stop: saved resumable checkpoint at step {step:N0}/{maxSteps:N0} -> {saved}");
                EmitTelemetry(new TrainingTelemetryEvent
                {
                    EventType = "stopped", Phase = "vae", Stage = 0, Step = step, TotalSteps = maxSteps, CheckpointPath = saved
                }, outDir, telemetry);
                return (0, true);
            }
        }

        // Empirical latent scaling_factor calibration (8 samples)
        double stdSum = 0.0;
        int stdCount = 0;
        for (int i = 0; i < 8; i++)
        {
            var (x, bh, bw) = NextVaeSample(options.SyntheticSmokeTest, false, false, false, resolution, bucketAlign, augRng, stream);
            var (mu, _, _, _) = vae.EncodeMoments(x, bh, bw);
            double mean = 0.0;
            for (int j = 0; j < mu.Length; j++) mean += mu[j];
            mean /= Math.Max(1, mu.Length);
            double variance = 0.0;
            for (int j = 0; j < mu.Length; j++) { double df = mu[j] - mean; variance += df * df; }
            stdSum += Math.Sqrt(variance / Math.Max(1, mu.Length));
            stdCount++;
        }
        vae.ScalingFactor = (float)Math.Round(1.0 / Math.Max(0.05, stdSum / Math.Max(1, stdCount)), 6);

        string finalVae = Path.Combine(outDir, $"{profile.ModelName}_vae.safetensors");
        NativeAutogradMath.SaveSafeTensorsAtomic(finalVae, vae.Parameters, vae.BuildMetadata(profile.ModelName, maxSteps), useEma: false, asBf16: false);
        log?.Report($"[VAE] Complete (scaling_factor={vae.ScalingFactor:0.######}) -> {finalVae}");
        EmitTelemetry(new TrainingTelemetryEvent
        {
            EventType = "done", Phase = "vae", Stage = 0, Step = maxSteps, TotalSteps = maxSteps, CheckpointPath = Path.GetFullPath(finalVae)
        }, outDir, telemetry);
        return (0, false);
    }

    // ==================== PHASE 2: JOINT CLEAN-ROOM TEXT ENCODER + HAVEN DiT ====================

    private static (int ExitCode, bool StoppedCleanly) RunPhaseDit(
        TrainingRunOptions options,
        ScratchDitProfile profile,
        string outDir,
        string shardsDir,
        string rawDir,
        bool injectCalibration,
        bool smartAug,
        bool useAspectBucket,
        bool useLatentCache,
        string computeTag,
        IProgress<string>? log,
        IProgress<TrainingTelemetryEvent>? telemetry,
        CancellationToken ct)
    {
        int stage = Math.Max(1, options.Stage);
        ProgressiveStageSpec? spec = profile.Stages.Count > 0
            ? profile.Stages[Math.Clamp(stage - 1, 0, profile.Stages.Count - 1)]
            : null;

        int resolution = options.ResolutionOverride > 0 ? options.ResolutionOverride : (spec?.Resolution ?? 128);
        int maxSteps = options.MaxStepsOverride > 0 ? options.MaxStepsOverride : (spec?.Steps ?? 5000);
        int effBatch = options.BatchSizeOverride > 0
            ? options.BatchSizeOverride
            : Math.Max(1, (spec?.MicroBatchSize ?? 4) * (spec?.GradAccum ?? 2));
        float baseLr = (float)(spec?.LearningRate ?? 3e-4);
        int vaeDown = profile.EffectiveVaeDownsample;
        int latSide = Math.Max(profile.PatchSize, resolution / Math.Max(1, vaeDown));
        int valEvery = Math.Max(0, profile.ValidationEverySteps);
        int saveEvery = profile.CheckpointEverySteps > 0 ? Math.Min(profile.CheckpointEverySteps, 250) : 0;

        var dit = new NativeHavenDiT(
            profile.LatentChannels, profile.PatchSize, profile.HiddenDim, profile.Depth, profile.NumHeads,
            profile.SwiGluHiddenDim, profile.TextConditionDim, profile.MaxTextTokens);

        int startStep = 0;
        bool resumingSameStage = false;
        string latestDit = Path.Combine(outDir, "checkpoints", $"{profile.ModelName}_s{stage}_latest_ema.safetensors");
        string? ditResumePath = null;
        if (!options.SyntheticSmokeTest && File.Exists(latestDit))
            ditResumePath = latestDit;
        else if (stage > 1)
        {
            string prevStage = Path.Combine(outDir, $"{profile.ModelName}_stage{stage - 1}_ema.safetensors");
            if (File.Exists(prevStage)) ditResumePath = prevStage;
        }

        if (ditResumePath is not null)
        {
            var meta = NativeAutogradMath.LoadSafeTensorsIntoParams(ditResumePath, dit.Parameters, loadIntoEma: true);
            if (meta.TryGetValue("haven_dit.stage", out string? stgStr) && int.TryParse(stgStr, out int sVal) && sVal == stage)
            {
                if (meta.TryGetValue("haven_dit.step", out string? stpStr) && int.TryParse(stpStr, out int pStep))
                    startStep = pStep;
                resumingSameStage = true;
            }
            log?.Report($"[Native C# DiT S{stage}] Loaded weights from {Path.GetFileName(ditResumePath)} (start_step={startStep:N0}/{maxSteps:N0}).");
        }

        NativeCleanRoomVae? vae = null;
        NativeCleanRoomTextEncoder? textEnc = null;
        CleanRoomTokenizer? tokenizer = null;
        NativeLatentCacheReader? latentCache = null;
        var valPrompts = new List<string>();
        using var loader = options.SyntheticSmokeTest ? null : new NativeStreamingSampleLoader(shardsDir, rawDir, log, ct);

        try
        {
            if (!options.SyntheticSmokeTest)
            {
                string vaePath = Path.Combine(outDir, $"{profile.ModelName}_vae.safetensors");
                if (!File.Exists(vaePath))
                    throw new FileNotFoundException($"Clean-Room VAE not found at {vaePath}. Run Phase 1 VAE first!");
                var vaeRep = CheckpointInspector.Inspect(vaePath);
                float sf = 1.0f;
                int vBase = profile.VaeBaseChannels, vDown = profile.EffectiveVaeDownsample, vLat = profile.LatentChannels;
                if (vaeRep.Metadata.TryGetValue("haven_vae.config_json", out string? vj))
                {
                    using var vdoc = JsonDocument.Parse(vj);
                    var vr = vdoc.RootElement;
                    if (vr.TryGetProperty("latent_channels", out var lc)) vLat = lc.GetInt32();
                    if (vr.TryGetProperty("base_channels", out var bc)) vBase = bc.GetInt32();
                    if (vr.TryGetProperty("downsample_factor", out var df)) vDown = df.GetInt32();
                    if (vr.TryGetProperty("scaling_factor", out var sfe)) sf = (float)sfe.GetDouble();
                }
                vae = new NativeCleanRoomVae(vLat, vBase, vDown, sf);
                NativeAutogradMath.LoadSafeTensorsIntoParams(vaePath, vae.Parameters);
                vaeDown = vDown;
                latSide = Math.Max(profile.PatchSize, resolution / Math.Max(1, vDown));

                if (useLatentCache)
                {
                    string cacheDir = NativeLatentCache.GetCacheDirectory(outDir, resolution, useAspectBucket);
                    if (NativeLatentCache.TryLoadValidManifest(cacheDir, vaePath, resolution, useAspectBucket, out var cacheManifest) && cacheManifest is not null && cacheManifest.LatentChannels == vLat)
                    {
                        latentCache = new NativeLatentCacheReader(cacheDir, cacheManifest);
                        log?.Report($"[Native C# DiT S{stage}] Mounted FP16 .dflat latent cache ({latentCache.SampleCount:N0} samples, flips={(cacheManifest.HasFlipTwins ? "ON" : "OFF")}) — skipping image decode + VAE encode every step!");
                    }
                }

                if (latentCache is null && (loader is null || !loader.HasData))
                    throw new InvalidOperationException("No training images found in shards or raw images directory, and no valid .dflat latent cache is available.");

                string tokPath = Path.Combine(outDir, "tokenizer.json");
                if (File.Exists(tokPath))
                {
                    tokenizer = CleanRoomTokenizer.Load(tokPath);
                }
                else
                {
                    tokenizer = CleanRoomTokenizer.TrainFromDataset(shardsDir, rawDir, profile.CleanRoomVocabSize, log, ct, includeVisualFundamentals: injectCalibration);
                    tokenizer.Save(tokPath);
                }

                textEnc = new NativeCleanRoomTextEncoder(tokenizer.Vocab.Count, profile.CleanRoomTextDim, profile.CleanRoomTextDepth, profile.CleanRoomTextHeads, profile.MaxTextTokens);
                if (ditResumePath is not null)
                {
                    string rTxt = ditResumePath.Replace("_ema.safetensors", "_text_ema.safetensors", StringComparison.OrdinalIgnoreCase);
                    if (File.Exists(rTxt))
                        NativeAutogradMath.LoadSafeTensorsIntoParams(rTxt, textEnc.Parameters, loadIntoEma: true);
                }

                if (!string.IsNullOrWhiteSpace(options.ValidationPrompt))
                    valPrompts.Add(options.ValidationPrompt.Trim());
                else if (loader is not null && loader.HasData)
                    valPrompts.AddRange(loader.SampleCaptions(4));
                while (valPrompts.Count < 4) valPrompts.Add(valPrompts.Count > 0 ? valPrompts[0] : "training sample");
            }

            int bucketAlign = Math.Max(8, vaeDown * Math.Max(1, profile.PatchSize));
            var allTrainable = new List<NativeParam>(dit.Parameters.Count + (textEnc?.Parameters.Count ?? 0));
            allTrainable.AddRange(dit.Parameters);
            if (textEnc is not null) allTrainable.AddRange(textEnc.Parameters);

            if (resumingSameStage)
            {
                string optBin = Path.Combine(outDir, "checkpoints", $"{profile.ModelName}_s{stage}_latest_opt.bin");
                NativeAutogradMath.TryLoadNativeOptimizerState(optBin, allTrainable);
            }

            using IEnumerator<(byte[] Bytes, string Caption)>? stream = (latentCache is null && loader is not null && loader.HasData)
                ? loader.EnumerateShuffledForever(42 + startStep).GetEnumerator()
                : null;
            using IEnumerator<(float[] ZScaled, int LatH, int LatW, string Caption)>? latentStream = latentCache?.EnumerateShuffledForever(42 + startStep, smartAug).GetEnumerator();
            var rng = new Random(42 + startStep + 4242);

            EmitTelemetry(new TrainingTelemetryEvent
            {
                EventType = "start", Phase = "dit", Stage = stage, Step = startStep, TotalSteps = maxSteps, Parameters = dit.ParameterCount
            }, outDir, telemetry);

            log?.Report($"[Kernel] Device: {computeTag} | DiT {dit.ParameterCount / 1e6:0.0}M params ({profile.LatentChannels}-ch) | res={resolution}px ({latSide}x{latSide} lat) | batch=1x{effBatch} | latent_cache={(latentCache is not null ? "ON(.dflat)" : "LIVE_VAE")} | aspect_buckets={(useAspectBucket ? "ON" : "OFF")} | shifted_rf=ON | priors={(injectCalibration ? "ON(3%)" : "OFF")} | smart_aug={(smartAug ? "ON" : "OFF")}.");

            int warmup = Math.Min(500, Math.Max(10, maxSteps / 20));
            var sw = Stopwatch.StartNew();
            int stepsThisRun = 0;

            for (int step = startStep + 1; step <= maxSteps; step++)
            {
                ct.ThrowIfCancellationRequested();

                float lr = NativeAutogradMath.CosineLr(step - 1, maxSteps, baseLr, warmup);
                foreach (var p in allTrainable) p.ZeroGrad();
                double accumLoss = 0.0;
                float gradScale = 1f / effBatch;

                for (int mb = 0; mb < effBatch; mb++)
                {
                    ct.ThrowIfCancellationRequested();
                    float[] x0, txtEmb;
                    bool[] txtMask;
                    int curLatH = latSide, curLatW = latSide;
                    NativeCleanRoomTextEncoder.ForwardCache? txtCache = null;

                    if (options.SyntheticSmokeTest)
                    {
                        x0 = NativeAutogradMath.InitNormal(profile.LatentChannels * latSide * latSide, 1f, rng);
                        txtEmb = NativeAutogradMath.InitNormal(profile.MaxTextTokens * profile.TextConditionDim, 1f, rng);
                        txtMask = new bool[profile.MaxTextTokens];
                        Array.Fill(txtMask, true);
                    }
                    else
                    {
                        string cap;
                        if (injectCalibration && rng.NextDouble() < 0.03)
                        {
                            var cal = NativeAutogradMath.GenerateCalibrationSample(resolution, rng, forDit: true);
                            (x0, curLatH, curLatW) = vae!.Encode(cal.ImageChw, resolution, resolution, sample: true, rng);
                            cap = cal.Caption;
                        }
                        else if (latentStream is not null && latentStream.MoveNext())
                        {
                            (x0, curLatH, curLatW, cap) = latentStream.Current;
                        }
                        else
                        {
                            var (px, bh, bw, sampleCap) = NextDitSample(injectCalibration: false, smartAug, useAspectBucket, resolution, bucketAlign, rng, stream!);
                            (x0, curLatH, curLatW) = vae!.Encode(px, bh, bw, sample: true, rng);
                            cap = sampleCap;
                        }

                        var (ids, msk) = tokenizer!.Encode(cap, profile.MaxTextTokens);
                        txtEmb = textEnc!.Forward(ids, msk, out txtCache, useEma: false);
                        txtMask = msk;
                    }

                    bool dropCfg = rng.NextDouble() < profile.CfgDropoutProb;
                    if (dropCfg)
                    {
                        txtEmb = new float[txtEmb.Length];
                        txtMask = new bool[txtMask.Length];
                    }

                    // Logit-normal + SD3/FLUX resolution-shifted Rectified Flow timestep sampling
                    float zNormal = SampleStdNormal(rng) * (float)profile.LogitNormalStd + (float)profile.LogitNormalMean;
                    float tBase = Math.Clamp(1f / (1f + MathF.Exp(-zNormal)), 1e-4f, 1f - 1e-4f);
                    int nTok = Math.Max(1, (curLatH / profile.PatchSize) * (curLatW / profile.PatchSize));
                    float t = NativeAutogradMath.ApplyResolutionTimestepShift(tBase, nTok);
                    float[] eps = NativeAutogradMath.InitNormal(x0.Length, 1f, rng);
                    float[] xT = new float[x0.Length];
                    float[] vTarget = new float[x0.Length];
                    for (int i = 0; i < x0.Length; i++)
                    {
                        xT[i] = (1f - t) * x0[i] + t * eps[i];
                        vTarget[i] = eps[i] - x0[i];
                    }

                    float loss = dit.ForwardAndBackward(xT, curLatH, curLatW, t, txtEmb, txtMask, vTarget, gradScale, out float[] dTextEmb, out _);
                    accumLoss += loss * gradScale;

                    if (!dropCfg && textEnc is not null && txtCache is not null)
                        textEnc.Backward(txtCache, dTextEmb);
                }

                NativeAutogradMath.ClipGradNorm(allTrainable, (float)profile.GradClipNorm);
                NativeAutogradMath.AdamWStep(allTrainable, step, lr, beta1: 0.9f, beta2: 0.95f, weightDecay: (float)profile.WeightDecay);
                foreach (var p in allTrainable) p.ZeroGrad();

                dit.UpdateEma((float)profile.EmaDecay);
                textEnc?.UpdateEma((float)profile.EmaDecay);
                stepsThisRun++;

                string samplePath = "";
                ColorScopeTelemetry? ditColor = null;
                bool wantSample = valEvery > 0 && (step % valEvery == 0 || step == maxSteps) && vae is not null && textEnc is not null && tokenizer is not null;
                if (wantSample)
                {
                    var decodedList = new List<float[]>(2);
                    int nSamples = Math.Min(2, valPrompts.Count);
                    for (int i = 0; i < nSamples; i++)
                    {
                        var (vi, vm) = tokenizer!.Encode(valPrompts[i], profile.MaxTextTokens);
                        float[] ve = textEnc!.Forward(vi, vm, out _, useEma: true);
                        float[] lat = dit.SampleRectifiedFlow(latSide, latSide, ve, vm, steps: 16, cfgScale: 4.5f, seed: 42 + i);
                        decodedList.Add(vae!.Decode(lat, latSide, latSide));
                    }
                    ditColor = NativeAutogradMath.ComputeColorTelemetry(decodedList[0], null, resolution, resolution);
                    samplePath = NativeAutogradMath.SaveSampleGridPng(decodedList, null, resolution, resolution,
                        Path.Combine(outDir, "samples", $"dit_s{stage}_step_{step:D6}.png"));
                }

                double sps = Math.Round(stepsThisRun / Math.Max(1e-3, sw.Elapsed.TotalSeconds), 2);
                var stepEv = new TrainingTelemetryEvent
                {
                    EventType = "step", Phase = "dit", Stage = stage, Step = step, TotalSteps = maxSteps,
                    Loss = Math.Round(accumLoss, 5), LearningRate = lr, StepsPerSec = sps,
                    SampleImagePath = samplePath, Color = ditColor
                };
                EmitTelemetry(stepEv, outDir, telemetry);
                log?.Report($"[DIT S{stage}] step {step}/{maxSteps} | loss={stepEv.Loss:0.00000} | lr={lr:0.##E-0} | {sps:0.00} step/s");

                if (saveEvery > 0 && step % saveEvery == 0 && step < maxSteps)
                {
                    SaveDitCheckpoint(dit, textEnc, allTrainable, outDir, profile.ModelName, stage, step, savePeriodicStepFile: true);
                    log?.Report($"[DiT S{stage}] Saved periodic checkpoint (step {step:N0}/{maxSteps:N0}).");
                }

                if (ShouldStop(outDir))
                {
                    string saved = SaveDitCheckpoint(dit, textEnc, allTrainable, outDir, profile.ModelName, stage, step, savePeriodicStepFile: false);
                    ClearStopSentinel(outDir);
                    log?.Report($"[DiT S{stage}] Graceful stop: saved resumable checkpoint at step {step:N0}/{maxSteps:N0} -> {saved}");
                    EmitTelemetry(new TrainingTelemetryEvent
                    {
                        EventType = "stopped", Phase = "dit", Stage = stage, Step = step, TotalSteps = maxSteps, CheckpointPath = saved
                    }, outDir, telemetry);
                    return (0, true);
                }
            }

            string finalDit = Path.Combine(outDir, $"{profile.ModelName}_stage{stage}_ema.safetensors");
            NativeAutogradMath.SaveSafeTensorsAtomic(finalDit, dit.Parameters, dit.BuildMetadata(profile.ModelName, maxSteps, stage), useEma: true, asBf16: true);
            if (textEnc is not null)
            {
                string finalText = Path.Combine(outDir, $"{profile.ModelName}_stage{stage}_text_ema.safetensors");
                NativeAutogradMath.SaveSafeTensorsAtomic(finalText, textEnc.Parameters, textEnc.BuildMetadata(profile.ModelName), useEma: true, asBf16: false);
            }

            log?.Report($"[DiT S{stage}] Complete -> {finalDit}");
            EmitTelemetry(new TrainingTelemetryEvent
            {
                EventType = "done", Phase = "dit", Stage = stage, Step = maxSteps, TotalSteps = maxSteps, CheckpointPath = Path.GetFullPath(finalDit)
            }, outDir, telemetry);
            return (0, false);
        }
        finally
        {
            latentCache?.Dispose();
        }
    }

    // ==================== HELPERS (SAMPLING, CHECKPOINT RETENTION, METRICS.JSONL) ====================

    private static (float[] ImageChw, int H, int W) NextVaeSample(
        bool synthetic, bool allowCalibration, bool smartAug, bool aspectBucket, int res, int align, Random rng, IEnumerator<(byte[] Bytes, string Caption)>? stream)
    {
        if (synthetic)
        {
            if (allowCalibration) return (NativeAutogradMath.GenerateCalibrationSample(res, rng, forDit: false).ImageChw, res, res);
            float[] n = NativeAutogradMath.InitNormal(3 * res * res, 0.5f, rng);
            for (int i = 0; i < n.Length; i++) n[i] = Math.Clamp(n[i], -1f, 1f);
            return (n, res, res);
        }
        if (allowCalibration && rng.NextDouble() < 0.05)
            return (NativeAutogradMath.GenerateCalibrationSample(res, rng, forDit: false).ImageChw, res, res);

        for (int tries = 0; tries < 64 && stream is not null && stream.MoveNext(); tries++)
        {
            try
            {
                var img = NativeImageDecoder.DecodeBytes(stream.Current.Bytes);
                if (aspectBucket)
                {
                    var (bw, bh) = NativeImageDecoder.SnapToAspectBucket(img.Width, img.Height, res, align);
                    return (NativeImageDecoder.SmartTransformToTrainingTensor(img, bw, bh, rng, smartAug).TensorChw, bh, bw);
                }
                return (NativeImageDecoder.SmartTransformToTrainingTensor(img, res, rng, smartAug).TensorChw, res, res);
            }
            catch { }
        }
        return (NativeAutogradMath.GenerateCalibrationSample(res, rng, forDit: false).ImageChw, res, res);
    }

    private static (float[] ImageChw, int H, int W, string Caption) NextDitSample(
        bool injectCalibration, bool smartAug, bool aspectBucket, int res, int align, Random rng, IEnumerator<(byte[] Bytes, string Caption)> stream)
    {
        if (injectCalibration && rng.NextDouble() < 0.03)
        {
            var cal = NativeAutogradMath.GenerateCalibrationSample(res, rng, forDit: true);
            return (cal.ImageChw, res, res, cal.Caption);
        }

        for (int tries = 0; tries < 64 && stream.MoveNext(); tries++)
        {
            try
            {
                var img = NativeImageDecoder.DecodeBytes(stream.Current.Bytes);
                int bw = res, bh = res;
                if (aspectBucket) (bw, bh) = NativeImageDecoder.SnapToAspectBucket(img.Width, img.Height, res, align);
                var (tImg, flipped) = NativeImageDecoder.SmartTransformToTrainingTensor(img, bw, bh, rng, smartAug);
                string cap = NativeAutogradMath.AugmentCaption(stream.Current.Caption, flipped, rng, smartAug);
                return (tImg, bh, bw, cap);
            }
            catch { }
        }
        var fb = NativeAutogradMath.GenerateCalibrationSample(res, rng, forDit: true);
        return (fb.ImageChw, res, res, fb.Caption);
    }

    private static float SampleStdNormal(Random rng)
    {
        double u1 = Math.Max(1e-12, 1.0 - rng.NextDouble());
        double u2 = 1.0 - rng.NextDouble();
        return (float)(Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2));
    }

    private static string SaveVaeCheckpoint(NativeCleanRoomVae vae, string outDir, string modelName, int step)
    {
        string ckptDir = Path.Combine(outDir, "checkpoints");
        Directory.CreateDirectory(ckptDir);
        string stepPath = Path.Combine(ckptDir, $"{modelName}_vae_step{step:D7}.safetensors");
        string latestPath = Path.Combine(outDir, $"{modelName}_vae_latest.safetensors");
        var meta = vae.BuildMetadata(modelName, step);
        NativeAutogradMath.SaveSafeTensorsAtomic(stepPath, vae.Parameters, meta, useEma: false, asBf16: false);
        NativeAutogradMath.SaveSafeTensorsAtomic(latestPath, vae.Parameters, meta, useEma: false, asBf16: false);
        NativeAutogradMath.SaveNativeOptimizerState(Path.Combine(ckptDir, $"{modelName}_vae_latest_opt.bin"), step, vae.Parameters);
        PruneStepCheckpoints(ckptDir, $"{modelName}_vae_step*.safetensors", keepRecent: 4, milestoneEvery: 1000);
        return Path.GetFullPath(latestPath);
    }

    private static string SaveDitCheckpoint(
        NativeHavenDiT dit, NativeCleanRoomTextEncoder? textEnc, List<NativeParam> allTrainable,
        string outDir, string modelName, int stage, int step, bool savePeriodicStepFile)
    {
        string ckptDir = Path.Combine(outDir, "checkpoints");
        Directory.CreateDirectory(ckptDir);
        string latestDit = Path.Combine(ckptDir, $"{modelName}_s{stage}_latest_ema.safetensors");
        var dMeta = dit.BuildMetadata(modelName, step, stage);
        NativeAutogradMath.SaveSafeTensorsAtomic(latestDit, dit.Parameters, dMeta, useEma: true, asBf16: true);
        if (savePeriodicStepFile)
        {
            string stepDit = Path.Combine(ckptDir, $"{modelName}_s{stage}_step{step:D7}_ema.safetensors");
            NativeAutogradMath.SaveSafeTensorsAtomic(stepDit, dit.Parameters, dMeta, useEma: true, asBf16: true);
        }
        if (textEnc is not null)
        {
            var tMeta = textEnc.BuildMetadata(modelName);
            NativeAutogradMath.SaveSafeTensorsAtomic(Path.Combine(ckptDir, $"{modelName}_s{stage}_latest_text_ema.safetensors"), textEnc.Parameters, tMeta, useEma: true, asBf16: false);
            if (savePeriodicStepFile)
            {
                string stepTxt = Path.Combine(ckptDir, $"{modelName}_s{stage}_step{step:D7}_text_ema.safetensors");
                NativeAutogradMath.SaveSafeTensorsAtomic(stepTxt, textEnc.Parameters, tMeta, useEma: true, asBf16: false);
            }
        }
        NativeAutogradMath.SaveNativeOptimizerState(Path.Combine(ckptDir, $"{modelName}_s{stage}_latest_opt.bin"), step, allTrainable);
        if (savePeriodicStepFile)
        {
            PruneStepCheckpoints(ckptDir, $"{modelName}_s{stage}_step*_ema.safetensors", keepRecent: 4, milestoneEvery: 1000, excludeSuffix: "_text_ema.safetensors");
            PruneStepCheckpoints(ckptDir, $"{modelName}_s{stage}_step*_text_ema.safetensors", keepRecent: 4, milestoneEvery: 1000);
        }
        return Path.GetFullPath(latestDit);
    }

    private static void PruneStepCheckpoints(string ckptDir, string pattern, int keepRecent, int milestoneEvery, string? excludeSuffix = null)
    {
        try
        {
            if (!Directory.Exists(ckptDir)) return;
            var cands = new List<(int Step, string Path)>();
            foreach (string f in Directory.EnumerateFiles(ckptDir, pattern))
            {
                string fileName = Path.GetFileName(f);
                if (excludeSuffix is not null && fileName.EndsWith(excludeSuffix, StringComparison.OrdinalIgnoreCase)) continue;
                var m = StepNumberRegex().Match(fileName);
                if (!m.Success || !int.TryParse(m.Groups[1].Value, out int st)) continue;
                if (milestoneEvery > 0 && st % milestoneEvery == 0) continue;
                cands.Add((st, f));
            }
            cands.Sort((a, b) => a.Step.CompareTo(b.Step));
            for (int i = 0; i < cands.Count - keepRecent; i++)
            {
                try { File.Delete(cands[i].Path); } catch { }
            }
        }
        catch { }
    }

    private static bool ShouldStop(string outDir) => File.Exists(Path.Combine(outDir, ".stop_requested"));

    private static void ClearStopSentinel(string outDir)
    {
        try { string p = Path.Combine(outDir, ".stop_requested"); if (File.Exists(p)) File.Delete(p); } catch { }
    }

    private static void EmitTelemetry(TrainingTelemetryEvent ev, string outDir, IProgress<TrainingTelemetryEvent>? telemetry)
    {
        telemetry?.Report(ev);
        if (ev.EventType != "step") return;
        try
        {
            var payload = new Dictionary<string, object?>
            {
                ["event"] = ev.EventType,
                ["phase"] = ev.Phase,
                ["stage"] = ev.Stage,
                ["step"] = ev.Step,
                ["total_steps"] = ev.TotalSteps,
                ["loss"] = ev.Loss,
                ["lr"] = ev.LearningRate,
                ["steps_per_sec"] = ev.StepsPerSec,
                ["sample_image"] = ev.SampleImagePath
            };
            if (ev.Color is not null)
            {
                payload["color"] = new Dictionary<string, object>
                {
                    ["hue_t"] = ev.Color.HueTarget,
                    ["hue_r"] = ev.Color.HueRecon,
                    ["spec_r_t"] = ev.Color.SpecRTarget,
                    ["spec_g_t"] = ev.Color.SpecGTarget,
                    ["spec_b_t"] = ev.Color.SpecBTarget,
                    ["spec_r_r"] = ev.Color.SpecRRecon,
                    ["spec_g_r"] = ev.Color.SpecGRecon,
                    ["spec_b_r"] = ev.Color.SpecBRecon,
                    ["wb_cb"] = ev.Color.WhiteBalanceCb,
                    ["wb_cr"] = ev.Color.WhiteBalanceCr,
                    ["rgb_delta"] = ev.Color.RgbDelta,
                    ["color_acc"] = ev.Color.ColorAccuracyPct
                };
            }
            Directory.CreateDirectory(outDir);
            File.AppendAllText(Path.Combine(outDir, "metrics.jsonl"), JsonSerializer.Serialize(payload) + "\n", Utf8NoBom);
        }
        catch { }
    }
}
