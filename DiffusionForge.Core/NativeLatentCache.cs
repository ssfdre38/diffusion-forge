// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-DiffusionForge-Commercial

using System.Diagnostics;
using System.Globalization;
using System.Text;
using System.Text.Json;

namespace DiffusionForge.Core;

/// <summary>Manifest written alongside .dflat FP16 variational latent cache shards (shared by Native C# and PyTorch).</summary>
public sealed record CleanRoomLatentCacheManifest
{
    public int Version { get; init; } = 1;
    public string VaeFile { get; init; } = "";
    public long VaeBytes { get; init; }
    public string VaeMtimeUtc { get; init; } = "";
    public int Resolution { get; init; }
    public int LatentChannels { get; init; }
    public int DownsampleFactor { get; init; }
    public float ScalingFactor { get; init; } = 1.0f;
    public bool AspectBucketing { get; init; }
    public bool HasFlipTwins { get; init; }
    public int TotalSamples { get; init; }
    public List<string> Shards { get; init; } = new();
    public Dictionary<string, int> BucketCounts { get; init; } = new(StringComparer.Ordinal);
}

/// <summary>Summary returned by NativeLatentCache.BuildAsync.</summary>
public sealed record CleanRoomPrecacheSummary
{
    public required string CacheDirectory { get; init; }
    public required string ManifestPath { get; init; }
    public int TotalSamples { get; init; }
    public int ShardCount { get; init; }
    public long TotalBytes { get; init; }
    public bool HasFlipTwins { get; init; }
    public bool AspectBucketing { get; init; }
    public long ElapsedMs { get; init; }
}

/// <summary>
/// 100% Zero-Python cross-engine Clean-Room variational latent cache (.dflat FP16 shards).
/// Pre-encodes the entire dataset ONCE through the frozen Clean-Room VAE (normal + H-flipped twins across
/// area-preserving aspect buckets), cutting Phase 2 DiT training overhead dramatically on CPU and GPU while
/// preserving full variational sampling (z = mu + exp(0.5*logvar)*eps) and Smart Augmentations.
/// Readable identically by both NativeScratchTrainer (C#) and train_kernel.py (PyTorch).
/// </summary>
public static class NativeLatentCache
{
    public const uint Magic = 0x544C4644u; // "DFLT"
    public const uint FormatVersion = 1u;
    private static readonly UTF8Encoding Utf8NoBom = new(encoderShouldEmitUTF8Identifier: false);
    private static readonly JsonSerializerOptions JsonOpts = new() { WriteIndented = true, PropertyNameCaseInsensitive = true };

    public static string GetCacheDirectory(string outDir, int resolution, bool aspectBucketing) =>
        Path.Combine(outDir, $"latents_cleanroom_{resolution}{(aspectBucketing ? "_ar" : "")}");

    /// <summary>Checks whether a valid, up-to-date .dflat latent cache already exists for this VAE and resolution.</summary>
    public static bool TryLoadValidManifest(
        string cacheDir, string vaePath, int resolution, bool aspectBucketing, out CleanRoomLatentCacheManifest? manifest)
    {
        manifest = null;
        try
        {
            string mPath = Path.Combine(cacheDir, "manifest.json");
            if (!File.Exists(mPath) || !File.Exists(vaePath)) return false;
            var m = JsonSerializer.Deserialize<CleanRoomLatentCacheManifest>(File.ReadAllText(mPath), JsonOpts);
            if (m is null || m.Version != FormatVersion || m.TotalSamples <= 0 || m.Shards.Count == 0) return false;

            var fi = new FileInfo(vaePath);
            if (m.VaeBytes != fi.Length || m.Resolution != resolution || m.AspectBucketing != aspectBucketing) return false;
            if (!DateTime.TryParse(m.VaeMtimeUtc, CultureInfo.InvariantCulture, DateTimeStyles.RoundtripKind, out var parsedMtime) ||
                Math.Abs((parsedMtime.ToUniversalTime() - fi.LastWriteTimeUtc).TotalSeconds) > 2.0)
                return false;

            foreach (string s in m.Shards)
                if (!File.Exists(Path.Combine(cacheDir, s))) return false;

            manifest = m;
            return true;
        }
        catch
        {
            return false;
        }
    }

    /// <summary>Pre-encodes all dataset images once through the trained CleanRoomVAE into compact FP16 .dflat shards.</summary>
    public static CleanRoomPrecacheSummary Build(
        string vaePath,
        string shardsDir,
        string rawDir,
        string cacheDir,
        int resolution,
        int patchSize,
        bool aspectBucketing,
        bool includeFlipTwins,
        int samplesPerShard = 2048,
        IProgress<string>? log = null,
        IProgress<TrainingTelemetryEvent>? telemetry = null,
        CancellationToken ct = default)
    {
        var sw = Stopwatch.StartNew();
        if (!File.Exists(vaePath))
            throw new FileNotFoundException($"Clean-Room VAE not found at {vaePath}. Run Phase 1 VAE first!");

        var vaeRep = CheckpointInspector.Inspect(vaePath);
        int latCh = 4, baseCh = 64, downFactor = 4;
        float scalingFactor = 1.0f;
        if (vaeRep.Metadata.TryGetValue("haven_vae.config_json", out string? vj))
        {
            using var vdoc = JsonDocument.Parse(vj);
            var vr = vdoc.RootElement;
            if (vr.TryGetProperty("latent_channels", out var lc)) latCh = lc.GetInt32();
            if (vr.TryGetProperty("base_channels", out var bc)) baseCh = bc.GetInt32();
            if (vr.TryGetProperty("downsample_factor", out var df)) downFactor = df.GetInt32();
            if (vr.TryGetProperty("scaling_factor", out var sf)) scalingFactor = (float)sf.GetDouble();
        }

        var vae = new NativeCleanRoomVae(latCh, baseCh, downFactor, scalingFactor);
        NativeAutogradMath.LoadSafeTensorsIntoParams(vaePath, vae.Parameters);

        using var loader = new NativeStreamingSampleLoader(shardsDir, rawDir, log, ct);
        if (!loader.HasData)
            throw new InvalidOperationException("No training images found in shards or raw images directory for Clean-Room precaching.");

        Directory.CreateDirectory(cacheDir);
        int align = Math.Max(8, downFactor * Math.Max(1, patchSize));
        int totalTarget = loader.SampleCount;

        telemetry?.Report(new TrainingTelemetryEvent
        {
            EventType = "start", Phase = "precache", Stage = 0, Step = 0, TotalSteps = totalTarget, Parameters = vae.ParameterCount
        });
        log?.Report($"[Precache Native C#] Encoding {totalTarget:N0} images -> FP16 .dflat ({latCh}-ch, res={resolution}px, aspect_bucket={aspectBucketing}, flip_twins={includeFlipTwins})...");

        var bucketCounts = new Dictionary<string, int>(StringComparer.Ordinal);
        var shardNames = new List<string>();
        long totalBytes = 0;
        int encoded = 0;
        int shardIdx = 0;
        var rng = new Random(42);

        var shardRecords = new List<(ushort LatH, ushort LatW, byte[] CapBytes, byte[] MuF16, byte[] LvF16, byte[]? MuFlipF16, byte[]? LvFlipF16)>(samplesPerShard);

        void FlushShard()
        {
            if (shardRecords.Count == 0) return;
            string sName = $"shard_{shardIdx:D6}.dflat";
            string sPath = Path.Combine(cacheDir, sName);
            string tmpPath = sPath + $".tmp.{Guid.NewGuid():N}";
            try
            {
                using (var bw = new BinaryWriter(new FileStream(tmpPath, FileMode.Create, FileAccess.Write, FileShare.None, 1024 * 1024)))
                {
                    bw.Write(Magic);
                    bw.Write(FormatVersion);
                    bw.Write(shardRecords.Count);
                    bw.Write(latCh);
                    bw.Write(includeFlipTwins ? 1 : 0);
                    bw.Write(0); // reserved
                    foreach (var rec in shardRecords)
                    {
                        bw.Write(rec.LatH);
                        bw.Write(rec.LatW);
                        bw.Write((ushort)Math.Min(ushort.MaxValue, rec.CapBytes.Length));
                        bw.Write((ushort)(rec.MuFlipF16 is not null ? 1 : 0));
                        bw.Write(rec.CapBytes, 0, Math.Min(ushort.MaxValue, rec.CapBytes.Length));
                        bw.Write(rec.MuF16);
                        bw.Write(rec.LvF16);
                        if (rec.MuFlipF16 is not null && rec.LvFlipF16 is not null)
                        {
                            bw.Write(rec.MuFlipF16);
                            bw.Write(rec.LvFlipF16);
                        }
                    }
                }
                File.Move(tmpPath, sPath, overwrite: true);
            }
            catch
            {
                try { if (File.Exists(tmpPath)) File.Delete(tmpPath); } catch { }
                throw;
            }
            totalBytes += new FileInfo(sPath).Length;
            shardNames.Add(sName);
            shardRecords.Clear();
            shardIdx++;
        }

        foreach (var (bytes, caption) in loader.EnumerateOnce())
        {
            ct.ThrowIfCancellationRequested();
            try
            {
                var img = NativeImageDecoder.DecodeBytes(bytes);
                var (bw, bh) = aspectBucketing
                    ? NativeImageDecoder.SnapToAspectBucket(img.Width, img.Height, resolution, align)
                    : (resolution, resolution);

                var (chwNorm, _) = NativeImageDecoder.SmartTransformToTrainingTensor(img, bw, bh, rng, smartAug: false, forceFlip: false);
                var (mu, lv, lh, lw) = vae.EncodeMoments(chwNorm, bh, bw);
                byte[] muF16 = ScalarMath.EncodeFromFloat32(mu, "F16");
                byte[] lvF16 = ScalarMath.EncodeFromFloat32(lv, "F16");

                byte[]? muFlipF16 = null, lvFlipF16 = null;
                if (includeFlipTwins)
                {
                    var (chwFlip, _) = NativeImageDecoder.SmartTransformToTrainingTensor(img, bw, bh, rng, smartAug: false, forceFlip: true);
                    var (muF, lvF, _, _) = vae.EncodeMoments(chwFlip, bh, bw);
                    muFlipF16 = ScalarMath.EncodeFromFloat32(muF, "F16");
                    lvFlipF16 = ScalarMath.EncodeFromFloat32(lvF, "F16");
                }

                byte[] capBytes = Utf8NoBom.GetBytes(caption ?? "");
                shardRecords.Add(((ushort)lh, (ushort)lw, capBytes, muF16, lvF16, muFlipF16, lvFlipF16));
                string bKey = $"{bw}x{bh}";
                bucketCounts[bKey] = bucketCounts.TryGetValue(bKey, out int cnt) ? cnt + 1 : 1;
                encoded++;

                if (shardRecords.Count >= samplesPerShard)
                    FlushShard();

                if (encoded == 1 || encoded % 25 == 0 || encoded == totalTarget)
                {
                    double ips = Math.Round(encoded / Math.Max(1e-3, sw.Elapsed.TotalSeconds), 2);
                    telemetry?.Report(new TrainingTelemetryEvent
                    {
                        EventType = "step", Phase = "precache", Stage = 0, Step = encoded, TotalSteps = totalTarget, StepsPerSec = ips
                    });
                    log?.Report($"[Precache] {encoded:N0}/{totalTarget:N0} latents cached ({ips:0.0} img/s)...");
                }
            }
            catch { }
        }

        FlushShard();
        sw.Stop();

        var vaeFi = new FileInfo(vaePath);
        var manifest = new CleanRoomLatentCacheManifest
        {
            Version = (int)FormatVersion,
            VaeFile = Path.GetFileName(vaePath),
            VaeBytes = vaeFi.Length,
            VaeMtimeUtc = vaeFi.LastWriteTimeUtc.ToString("O"),
            Resolution = resolution,
            LatentChannels = latCh,
            DownsampleFactor = downFactor,
            ScalingFactor = scalingFactor,
            AspectBucketing = aspectBucketing,
            HasFlipTwins = includeFlipTwins,
            TotalSamples = encoded,
            Shards = shardNames,
            BucketCounts = bucketCounts
        };

        string manifestPath = Path.Combine(cacheDir, "manifest.json");
        string tmpMan = manifestPath + $".tmp.{Guid.NewGuid():N}";
        File.WriteAllText(tmpMan, JsonSerializer.Serialize(manifest, JsonOpts), Utf8NoBom);
        File.Move(tmpMan, manifestPath, overwrite: true);

        log?.Report($"[Precache Native C#] Complete: {encoded:N0} latents in {shardNames.Count} shard(s) ({CheckpointInspector.FormatBytes(totalBytes)}) in {sw.Elapsed.TotalSeconds:0.1}s.");
        telemetry?.Report(new TrainingTelemetryEvent
        {
            EventType = "done", Phase = "precache", Stage = 0, Step = encoded, TotalSteps = totalTarget, CheckpointPath = Path.GetFullPath(manifestPath)
        });

        return new CleanRoomPrecacheSummary
        {
            CacheDirectory = Path.GetFullPath(cacheDir),
            ManifestPath = Path.GetFullPath(manifestPath),
            TotalSamples = encoded,
            ShardCount = shardNames.Count,
            TotalBytes = totalBytes,
            HasFlipTwins = includeFlipTwins,
            AspectBucketing = aspectBucketing,
            ElapsedMs = sw.ElapsedMilliseconds
        };
    }
}

/// <summary>Zero-copy constant-RAM random-access reader for Clean-Room .dflat FP16 variational latent shards.</summary>
internal sealed class NativeLatentCacheReader : IDisposable
{
    private readonly record struct IndexRec(int ShardIdx, long Offset, int LatH, int LatW, int CapLen, bool HasFlip);

    private readonly List<string> _shardPaths = new();
    private readonly List<IndexRec> _index = new();
    private readonly Dictionary<int, FileStream> _open = new();
    private readonly LinkedList<int> _lru = new();
    private const int MaxOpen = 16;

    public int LatentChannels { get; }
    public float ScalingFactor { get; }
    public int SampleCount => _index.Count;

    public NativeLatentCacheReader(string cacheDir, CleanRoomLatentCacheManifest manifest)
    {
        LatentChannels = manifest.LatentChannels;
        ScalingFactor = manifest.ScalingFactor;

        for (int s = 0; s < manifest.Shards.Count; s++)
        {
            string sp = Path.Combine(cacheDir, manifest.Shards[s]);
            _shardPaths.Add(sp);
            using var fs = new FileStream(sp, FileMode.Open, FileAccess.Read, FileShare.ReadWrite, 4096, FileOptions.RandomAccess);
            using var br = new BinaryReader(fs, Encoding.UTF8, leaveOpen: true);
            uint magic = br.ReadUInt32();
            uint ver = br.ReadUInt32();
            if (magic != NativeLatentCache.Magic || ver != NativeLatentCache.FormatVersion) continue;
            int count = br.ReadInt32();
            int ch = br.ReadInt32();
            _ = br.ReadInt32(); // hasFlip
            _ = br.ReadInt32(); // reserved

            for (int i = 0; i < count; i++)
            {
                long recStart = fs.Position;
                int lh = br.ReadUInt16();
                int lw = br.ReadUInt16();
                int capLen = br.ReadUInt16();
                bool hasFlip = (br.ReadUInt16() & 1) != 0;
                long tensorBytes = (long)ch * lh * lw * 2;
                long payloadBytes = capLen + tensorBytes * (hasFlip ? 4 : 2);
                _index.Add(new IndexRec(s, recStart, lh, lw, capLen, hasFlip));
                fs.Seek(payloadBytes, SeekOrigin.Current);
            }
        }
    }

    public IEnumerable<(float[] ZScaled, int LatH, int LatW, string Caption)> EnumerateShuffledForever(int seed, bool smartAug)
    {
        var rng = new Random(seed);
        int n = _index.Count;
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
                var rec = _index[order[k]];
                var sampled = ReadAndSample(rec, rng, smartAug);
                if (sampled.HasValue) yield return sampled.Value;
            }
        }
    }

    private (float[] ZScaled, int LatH, int LatW, string Caption)? ReadAndSample(IndexRec rec, Random rng, bool smartAug)
    {
        try
        {
            if (!_open.TryGetValue(rec.ShardIdx, out var fs))
            {
                while (_open.Count >= MaxOpen && _lru.First is not null)
                {
                    int ev = _lru.First.Value;
                    _lru.RemoveFirst();
                    if (_open.Remove(ev, out var old)) old.Dispose();
                }
                fs = new FileStream(_shardPaths[rec.ShardIdx], FileMode.Open, FileAccess.Read, FileShare.ReadWrite, 4096, FileOptions.RandomAccess);
                _open[rec.ShardIdx] = fs;
                _lru.AddLast(rec.ShardIdx);
            }
            else
            {
                _lru.Remove(rec.ShardIdx);
                _lru.AddLast(rec.ShardIdx);
            }

            int elemCount = LatentChannels * rec.LatH * rec.LatW;
            int tensorBytes = elemCount * 2;
            fs.Position = rec.Offset + 8; // skip header fields
            byte[] capRaw = new byte[rec.CapLen];
            if (rec.CapLen > 0) fs.ReadExactly(capRaw);
            string cap = Encoding.UTF8.GetString(capRaw);

            bool useFlip = smartAug && rec.HasFlip && rng.NextDouble() < 0.5;
            if (useFlip) fs.Seek(tensorBytes * 2L, SeekOrigin.Current);

            byte[] muRaw = new byte[tensorBytes];
            byte[] lvRaw = new byte[tensorBytes];
            fs.ReadExactly(muRaw);
            fs.ReadExactly(lvRaw);

            float[] mu = ScalarMath.DecodeToFloat32(muRaw, "F16");
            float[] lv = ScalarMath.DecodeToFloat32(lvRaw, "F16");
            float[] eps = NativeAutogradMath.InitNormal(elemCount, 1f, rng);
            float[] z = new float[elemCount];
            for (int i = 0; i < elemCount; i++)
                z[i] = (mu[i] + MathF.Exp(0.5f * Math.Clamp(lv[i], -20f, 10f)) * eps[i]) * ScalingFactor;

            string augCap = NativeAutogradMath.AugmentCaption(cap, useFlip, rng, smartAug);
            return (z, rec.LatH, rec.LatW, augCap);
        }
        catch
        {
            return null;
        }
    }

    public void Dispose()
    {
        foreach (var fs in _open.Values) fs.Dispose();
        _open.Clear();
        _lru.Clear();
    }
}
