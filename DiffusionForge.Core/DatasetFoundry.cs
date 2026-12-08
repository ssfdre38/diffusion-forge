// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-DiffusionForge-Commercial

using System.Buffers.Binary;
using System.Collections.Concurrent;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;

namespace DiffusionForge.Core;

/// <summary>Binary media format detected during foundry dataset curation.</summary>
public enum FoundryMediaFormat
{
    Unknown,
    Png,
    Jpeg,
    WebP,
    Bmp,
    Gif,
    Mp4,
    WebM
}

/// <summary>Reason(s) an image was filtered during foundry curation.</summary>
[Flags]
public enum FoundryRejectReason
{
    None = 0,
    UnsupportedOrAnimated = 1 << 0,
    CorruptOrTruncated = 1 << 1,
    LowResolution = 1 << 2,
    ExtremeAspectRatio = 1 << 3,
    DuplicateSha256 = 1 << 4
}

/// <summary>Fast span-based binary image header & truncation audit result.</summary>
public readonly record struct ImageProbeResult(
    FoundryMediaFormat Format,
    bool IsStaticImage,
    int Width,
    int Height,
    string? ErrorReason = null);

/// <summary>Controls how DatasetFoundry audits, deduplicates, buckets, and packs WebDataset .tar shards.</summary>
public sealed record DatasetFoundryOptions
{
    public required string InputDirectory { get; init; }
    public required string OutputShardsDirectory { get; init; }
    public int TargetResolution { get; init; } = 512;
    public int MinShortSide { get; init; } = 256;
    public double MaxAspectRatio { get; init; } = 2.5;
    public int BucketStep { get; init; } = 64;
    public int SamplesPerShard { get; init; } = 1000;
    public bool DeduplicateSha256 { get; init; } = true;
    public bool RequireCaption { get; init; } = false;
    public string DefaultFallbackCaption { get; init; } = "";
}

/// <summary>Metadata for a single packed WebDataset shard file.</summary>
public sealed record ShardFileInfo(
    string FileName,
    int SampleCount,
    long SizeBytes,
    string PrimaryBucket);

/// <summary>Complete summary returned by DatasetFoundry.CurateAndShardAsync.</summary>
public sealed record DatasetFoundrySummary
{
    public required string InputDirectory { get; init; }
    public required string OutputShardsDirectory { get; init; }
    public required string ManifestPath { get; init; }
    public int TotalFilesScanned { get; init; }
    public int KeptSamples { get; init; }
    public int CaptionedSamples { get; init; }
    public int RejectedCorrupt { get; init; }
    public int RejectedAnimatedOrUnsupported { get; init; }
    public int RejectedLowRes { get; init; }
    public int RejectedExtremeAspect { get; init; }
    public int RejectedDuplicates { get; init; }
    public int RejectedMissingCaption { get; init; }
    public long TotalPackedBytes { get; init; }
    public IReadOnlyDictionary<string, int> BucketHistogram { get; init; } = new Dictionary<string, int>();
    public IReadOnlyList<ShardFileInfo> Shards { get; init; } = Array.Empty<ShardFileInfo>();
}

/// <summary>
/// Zero-dependency POSIX ustar .tar writer for WebDataset-compatible streaming image shards
/// (readable natively by Python tarfile, WebDataset, and Cloud TPU GCS streaming pipelines).
/// </summary>
public sealed class PosixTarWriter : IDisposable
{
    private readonly Stream _stream;
    private readonly bool _leaveOpen;
    private bool _closed;

    public PosixTarWriter(Stream stream, bool leaveOpen = false)
    {
        _stream = stream ?? throw new ArgumentNullException(nameof(stream));
        _leaveOpen = leaveOpen;
    }

    public void WriteEntry(string entryName, ReadOnlySpan<byte> payload)
    {
        if (_closed) throw new ObjectDisposedException(nameof(PosixTarWriter));
        string cleanName = entryName.Replace('\\', '/').TrimStart('/');
        if (Encoding.UTF8.GetByteCount(cleanName) > 99)
        {
            cleanName = cleanName[^99..];
        }

        byte[] header = new byte[512];
        WriteAscii(header, 0, 100, cleanName);
        WriteOctal(header, 100, 8, 0644);          // mode
        WriteOctal(header, 108, 8, 0);             // uid
        WriteOctal(header, 116, 8, 0);             // gid
        WriteOctal(header, 124, 12, payload.Length); // size
        WriteOctal(header, 136, 12, DateTimeOffset.UtcNow.ToUnixTimeSeconds()); // mtime
        for (int i = 148; i < 156; i++) header[i] = (byte)' '; // checksum placeholder
        header[156] = (byte)'0';                   // regular file
        WriteAscii(header, 257, 6, "ustar");       // magic
        header[263] = (byte)'0';
        header[264] = (byte)'0';

        uint checksum = 0;
        for (int i = 0; i < 512; i++) checksum += header[i];
        WriteOctal(header, 148, 7, checksum);
        header[155] = (byte)' ';

        _stream.Write(header, 0, 512);
        if (!payload.IsEmpty)
        {
            _stream.Write(payload);
            int rem = payload.Length % 512;
            if (rem != 0)
            {
                Span<byte> pad = stackalloc byte[512 - rem];
                pad.Clear();
                _stream.Write(pad);
            }
        }
    }

    public void Finish()
    {
        if (_closed) return;
        _closed = true;
        // Standard POSIX tar EOF marker: two 512-byte zero blocks
        byte[] eof = new byte[1024];
        _stream.Write(eof, 0, eof.Length);
        _stream.Flush();
    }

    public void Dispose()
    {
        Finish();
        if (!_leaveOpen) _stream.Dispose();
    }

    private static void WriteAscii(byte[] buf, int offset, int maxLen, string text)
    {
        byte[] bytes = Encoding.UTF8.GetBytes(text);
        int n = Math.Min(bytes.Length, maxLen - 1);
        Array.Copy(bytes, 0, buf, offset, n);
    }

    private static void WriteOctal(byte[] buf, int offset, int fieldLen, long value)
    {
        string oct = Convert.ToString(Math.Max(0, value), 8).PadLeft(fieldLen - 1, '0');
        if (oct.Length >= fieldLen) oct = oct[^(fieldLen - 1)..];
        byte[] bytes = Encoding.ASCII.GetBytes(oct);
        Array.Copy(bytes, 0, buf, offset, bytes.Length);
        buf[offset + fieldLen - 1] = 0;
    }

    /// <summary>Reads all entries from a POSIX ustar .tar archive (for unit tests and shard inspection).</summary>
    public static List<(string Name, byte[] Data)> ReadAllEntries(string tarPath)
    {
        var entries = new List<(string Name, byte[] Data)>();
        using var fs = new FileStream(tarPath, FileMode.Open, FileAccess.Read, FileShare.ReadWrite);
        byte[] hdr = new byte[512];
        while (fs.Read(hdr, 0, 512) == 512)
        {
            bool allZero = true;
            for (int i = 0; i < 512; i++)
            {
                if (hdr[i] != 0) { allZero = false; break; }
            }
            if (allZero) break;

            int nameEnd = Array.IndexOf(hdr, (byte)0, 0, 100);
            if (nameEnd < 0) nameEnd = 100;
            string name = Encoding.UTF8.GetString(hdr, 0, nameEnd);

            string sizeStr = Encoding.ASCII.GetString(hdr, 124, 12).Trim('\0', ' ');
            long size = string.IsNullOrEmpty(sizeStr) ? 0 : Convert.ToInt64(sizeStr, 8);

            byte[] data = new byte[size];
            if (size > 0) fs.ReadExactly(data);
            entries.Add((name, data));

            long rem = size % 512;
            if (rem != 0) fs.Seek(512 - rem, SeekOrigin.Current);
        }
        return entries;
    }

    /// <summary>
    /// Streams ONLY .txt caption entries from a POSIX ustar .tar shard by seeking directly past
    /// image payloads in O(1) without allocating or reading gigabytes of image bytes.
    /// </summary>
    public static IEnumerable<string> EnumerateTextEntries(string tarPath, CancellationToken ct = default)
    {
        using var fs = new FileStream(tarPath, FileMode.Open, FileAccess.Read, FileShare.ReadWrite, bufferSize: 4096, FileOptions.RandomAccess);
        long fileLen = fs.Length;
        byte[] hdr = new byte[512];

        while (fs.Position + 512 <= fileLen)
        {
            ct.ThrowIfCancellationRequested();
            if (fs.Read(hdr, 0, 512) != 512) break;

            bool allZero = true;
            for (int i = 0; i < 512; i++)
            {
                if (hdr[i] != 0) { allZero = false; break; }
            }
            if (allZero) break;

            int nameEnd = Array.IndexOf(hdr, (byte)0, 0, 100);
            if (nameEnd < 0) nameEnd = 100;
            string name = Encoding.UTF8.GetString(hdr, 0, nameEnd);

            string sizeStr = Encoding.ASCII.GetString(hdr, 124, 12).Trim('\0', ' ');
            long size = string.IsNullOrEmpty(sizeStr) ? 0 : Convert.ToInt64(sizeStr, 8);
            if (size < 0 || fs.Position + size > fileLen) break;

            long paddedSize = (size + 511) & ~511L;

            if (name.EndsWith(".txt", StringComparison.OrdinalIgnoreCase) && size > 0 && size <= 4 * 1024 * 1024)
            {
                byte[] data = new byte[size];
                fs.ReadExactly(data);
                long rem = paddedSize - size;
                if (rem > 0 && fs.Position + rem <= fileLen) fs.Seek(rem, SeekOrigin.Current);
                string text = Encoding.UTF8.GetString(data).Trim();
                if (!string.IsNullOrEmpty(text)) yield return text;
            }
            else if (paddedSize > 0)
            {
                long nextPos = Math.Min(fileLen, fs.Position + paddedSize);
                fs.Seek(nextPos, SeekOrigin.Begin);
            }
        }
    }
}

/// <summary>
/// Scale-ready foundation-model dataset curator and WebDataset .tar shard builder:
/// audits raw folders in parallel (PNG/JPEG/WebP/BMP header + truncation + EXIF orientation),
/// deduplicates by SHA-256, groups into aspect-ratio buckets, and streams samples into POSIX .tar shards.
/// </summary>
public static class DatasetFoundry
{
    private static readonly UTF8Encoding Utf8NoBom = new(encoderShouldEmitUTF8Identifier: false);
    private static readonly HashSet<string> CandidateExtensions = new(StringComparer.OrdinalIgnoreCase)
    {
        ".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".mp4", ".webm"
    };

    private sealed record CuratedCandidate(
        string FullPath,
        string RelativePath,
        string Extension,
        FoundryMediaFormat Format,
        int Width,
        int Height,
        string Bucket,
        string Sha256,
        string Caption);

    /// <summary>Fast span-based binary image header & EOF truncation probe (zero GDI+/WIC/libpng dependencies).</summary>
    public static ImageProbeResult ProbeImageFile(string path)
    {
        try
        {
            using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite);
            long fileLen = fs.Length;
            if (fileLen < 12)
            {
                return new ImageProbeResult(FoundryMediaFormat.Unknown, false, 0, 0, "File too small (<12 bytes)");
            }

            Span<byte> head = stackalloc byte[64];
            int read = fs.Read(head);
            ReadOnlySpan<byte> h = head[..read];

            // PNG signature: 89 50 4E 47 0D 0A 1A 0A
            if (read >= 24 && h[0] == 0x89 && h[1] == 0x50 && h[2] == 0x4E && h[3] == 0x47 &&
                h[4] == 0x0D && h[5] == 0x0A && h[6] == 0x1A && h[7] == 0x0A)
            {
                int w = (int)BinaryPrimitives.ReadUInt32BigEndian(h.Slice(16, 4));
                int height = (int)BinaryPrimitives.ReadUInt32BigEndian(h.Slice(20, 4));
                if (w <= 0 || height <= 0)
                    return new ImageProbeResult(FoundryMediaFormat.Png, false, 0, 0, "Invalid PNG IHDR dimensions");

                // Verify PNG ends with IEND chunk (reject truncated downloads) and check acTL (APNG)
                bool hasIend = VerifyPngTailIend(fs, fileLen);
                if (!hasIend)
                    return new ImageProbeResult(FoundryMediaFormat.Png, false, w, height, "Truncated PNG (missing IEND)");

                bool isApng = ScanPngForActl(fs);
                if (isApng)
                    return new ImageProbeResult(FoundryMediaFormat.Png, false, w, height, "Animated PNG (acTL)");

                return new ImageProbeResult(FoundryMediaFormat.Png, true, w, height);
            }

            // JPEG signature: FF D8
            if (read >= 4 && h[0] == 0xFF && h[1] == 0xD8)
            {
                if (!VerifyJpegTailEoi(fs, fileLen))
                    return new ImageProbeResult(FoundryMediaFormat.Jpeg, false, 0, 0, "Truncated JPEG (missing EOI FFD9)");

                var (ok, w, height, err) = ParseJpegDimensions(fs);
                if (!ok)
                    return new ImageProbeResult(FoundryMediaFormat.Jpeg, false, 0, 0, err ?? "Invalid JPEG SOF");

                return new ImageProbeResult(FoundryMediaFormat.Jpeg, true, w, height);
            }

            // WebP signature: RIFF....WEBP
            if (read >= 30 && h[0] == 'R' && h[1] == 'I' && h[2] == 'F' && h[3] == 'F' &&
                h[8] == 'W' && h[9] == 'E' && h[10] == 'B' && h[11] == 'P')
            {
                return ParseWebP(h);
            }

            // BMP signature: BM
            if (read >= 26 && h[0] == 'B' && h[1] == 'M')
            {
                int w = BinaryPrimitives.ReadInt32LittleEndian(h.Slice(18, 4));
                int height = Math.Abs(BinaryPrimitives.ReadInt32LittleEndian(h.Slice(22, 4)));
                if (w <= 0 || height <= 0)
                    return new ImageProbeResult(FoundryMediaFormat.Bmp, false, 0, 0, "Invalid BMP dimensions");
                return new ImageProbeResult(FoundryMediaFormat.Bmp, true, w, height);
            }

            // GIF87a / GIF89a (animated/legacy)
            if (read >= 6 && h[0] == 'G' && h[1] == 'I' && h[2] == 'F')
                return new ImageProbeResult(FoundryMediaFormat.Gif, false, 0, 0, "GIF excluded from static image shards");

            // MP4 / WebM
            if (read >= 12 && h[4] == 'f' && h[5] == 't' && h[6] == 'y' && h[7] == 'p')
                return new ImageProbeResult(FoundryMediaFormat.Mp4, false, 0, 0, "MP4 video excluded from static image shards");
            if (read >= 4 && h[0] == 0x1A && h[1] == 0x45 && h[2] == 0xDF && h[3] == 0xA3)
                return new ImageProbeResult(FoundryMediaFormat.WebM, false, 0, 0, "WebM video excluded from static image shards");

            return new ImageProbeResult(FoundryMediaFormat.Unknown, false, 0, 0, "Unrecognized media header");
        }
        catch (Exception ex)
        {
            return new ImageProbeResult(FoundryMediaFormat.Unknown, false, 0, 0, ex.Message);
        }
    }

    /// <summary>Computes a 64px-quantized aspect-ratio bucket label (e.g. "512x512" or "640x384") preserving area ≈ targetRes^2.</summary>
    public static string ComputeAspectBucket(int width, int height, int targetRes = 512, int step = 64)
    {
        step = Math.Max(16, step);
        double targetArea = (double)targetRes * targetRes;
        double ratio = (double)width / Math.Max(1, height);
        int bw = (int)Math.Round(Math.Sqrt(targetArea * ratio) / step) * step;
        int bh = (int)Math.Round(Math.Sqrt(targetArea / ratio) / step) * step;
        int maxDim = Math.Max(step, targetRes * 2);
        int minDim = Math.Min(maxDim, Math.Max(step * 2, targetRes / 2));
        bw = Math.Clamp(bw, minDim, maxDim);
        bh = Math.Clamp(bh, minDim, maxDim);
        return $"{bw}x{bh}";
    }

    /// <summary>
    /// Audits, deduplicates, buckets, and packs a raw image tree into streaming WebDataset POSIX .tar shards
    /// plus a master dataset_manifest.json ready for local or Cloud TPU GCS streaming.
    /// </summary>
    public static async Task<DatasetFoundrySummary> CurateAndShardAsync(
        DatasetFoundryOptions options,
        IProgress<string>? progress = null,
        CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(options);
        string inDir = await Task.Run(() => FoundryPaths.ExpandPath(options.InputDirectory), ct).ConfigureAwait(false);
        string outDir = await Task.Run(() => FoundryPaths.ExpandPath(options.OutputShardsDirectory), ct).ConfigureAwait(false);

        bool inExists = await Task.Run(() => Directory.Exists(inDir), ct).ConfigureAwait(false);
        if (!inExists)
            throw new DirectoryNotFoundException($"Input dataset directory not found: {inDir}");

        Directory.CreateDirectory(outDir);
        progress?.Report($"[Foundry] Discovering candidate images in {inDir}...");

        string[] files = await Task.Run(() => FoundryPaths.SafeEnumerateFiles(inDir)
            .Where(f => CandidateExtensions.Contains(Path.GetExtension(f)))
            .OrderBy(f => f, StringComparer.OrdinalIgnoreCase)
            .ToArray(), ct).ConfigureAwait(false);

        progress?.Report($"[Foundry] Scanning {files.Length:N0} candidate files in {inDir}...");

        int rejCorrupt = 0, rejAnim = 0, rejLowRes = 0, rejAspect = 0, rejNoCap = 0, audited = 0;
        var rawAccepted = new ConcurrentBag<CuratedCandidate>();

        await Parallel.ForEachAsync(files, new ParallelOptions
        {
            MaxDegreeOfParallelism = Math.Max(2, Environment.ProcessorCount),
            CancellationToken = ct
        }, async (file, token) =>
        {
            try
            {
                var probe = ProbeImageFile(file);
                if (!probe.IsStaticImage)
                {
                    if (probe.ErrorReason is not null &&
                        (probe.ErrorReason.Contains("Truncated", StringComparison.OrdinalIgnoreCase) ||
                         probe.ErrorReason.Contains("Invalid", StringComparison.OrdinalIgnoreCase)))
                    {
                        Interlocked.Increment(ref rejCorrupt);
                    }
                    else
                    {
                        Interlocked.Increment(ref rejAnim);
                    }
                    return;
                }

                int shortSide = Math.Min(probe.Width, probe.Height);
                int longSide = Math.Max(probe.Width, probe.Height);
                if (shortSide < options.MinShortSide)
                {
                    Interlocked.Increment(ref rejLowRes);
                    return;
                }

                double aspect = (double)longSide / Math.Max(1, shortSide);
                if (aspect > options.MaxAspectRatio)
                {
                    Interlocked.Increment(ref rejAspect);
                    return;
                }

                string capPath = Path.ChangeExtension(file, ".txt");
                string caption = File.Exists(capPath)
                    ? (await File.ReadAllTextAsync(capPath, token).ConfigureAwait(false)).Trim()
                    : options.DefaultFallbackCaption;

                if (options.RequireCaption && string.IsNullOrWhiteSpace(caption))
                {
                    Interlocked.Increment(ref rejNoCap);
                    return;
                }

                string sha = options.DeduplicateSha256
                    ? await ComputeSha256HexAsync(file, token).ConfigureAwait(false)
                    : string.Empty;
                string bucket = ComputeAspectBucket(probe.Width, probe.Height, options.TargetResolution, options.BucketStep);
                string rel = Path.GetRelativePath(inDir, file).Replace('\\', '/');

                rawAccepted.Add(new CuratedCandidate(
                    file, rel, Path.GetExtension(file).TrimStart('.').ToLowerInvariant(),
                    probe.Format, probe.Width, probe.Height, bucket, sha, caption));
            }
            finally
            {
                int done = Interlocked.Increment(ref audited);
                if (done % 500 == 0 || done == files.Length)
                {
                    progress?.Report($"[Foundry] Audited {done:N0}/{files.Length:N0} files (accepted={rawAccepted.Count:N0})...");
                }
            }
        }).ConfigureAwait(false);

        // Deterministic ordering + SHA-256 deduplication keeping highest-resolution copy
        var sorted = rawAccepted
            .OrderByDescending(c => (long)c.Width * c.Height)
            .ThenBy(c => c.RelativePath, StringComparer.Ordinal)
            .ToList();

        var kept = new List<CuratedCandidate>(sorted.Count);
        var seenHashes = new HashSet<string>(StringComparer.Ordinal);
        int rejDupes = 0;

        foreach (var cand in sorted)
        {
            if (options.DeduplicateSha256 && !seenHashes.Add(cand.Sha256))
            {
                rejDupes++;
                continue;
            }
            kept.Add(cand);
        }

        // Deterministic seeded shuffle across all subfolders/buckets so every shard is a balanced mix
        // (prevents domain/style clustering and shard-boundary loss cliffs during training).
        var orderedForShards = new List<CuratedCandidate>(kept);
        var shuffleRng = new Random(42);
        for (int i = orderedForShards.Count - 1; i > 0; i--)
        {
            int j = shuffleRng.Next(i + 1);
            (orderedForShards[i], orderedForShards[j]) = (orderedForShards[j], orderedForShards[i]);
        }

        var bucketHist = new Dictionary<string, int>(StringComparer.Ordinal);
        int captionedCount = 0;
        foreach (var c in orderedForShards)
        {
            bucketHist[c.Bucket] = bucketHist.TryGetValue(c.Bucket, out int n) ? n + 1 : 1;
            if (!string.IsNullOrWhiteSpace(c.Caption)) captionedCount++;
        }

        int perShard = Math.Max(1, options.SamplesPerShard);
        var shards = new List<ShardFileInfo>();
        long totalPackedBytes = 0;
        int shardIdx = 0;

        for (int offset = 0; offset < orderedForShards.Count; offset += perShard)
        {
            ct.ThrowIfCancellationRequested();
            int count = Math.Min(perShard, orderedForShards.Count - offset);
            string shardName = $"shard-{shardIdx:D6}.tar";
            string shardPath = Path.Combine(outDir, shardName);
            string tmpPath = $"{shardPath}.tmp.{Guid.NewGuid():N}";
            string primaryBucket = orderedForShards[offset].Bucket;

            try
            {
                using (var fs = new FileStream(tmpPath, FileMode.Create, FileAccess.Write, FileShare.None, 1024 * 1024))
                using (var tar = new PosixTarWriter(fs))
                {
                    for (int j = 0; j < count; j++)
                    {
                        ct.ThrowIfCancellationRequested();
                        var item = orderedForShards[offset + j];
                        string key = $"{shardIdx:D6}_{j:D6}";

                        byte[] imgBytes = await File.ReadAllBytesAsync(item.FullPath, ct).ConfigureAwait(false);
                        tar.WriteEntry($"{key}.{item.Extension}", imgBytes);
                        tar.WriteEntry($"{key}.txt", Utf8NoBom.GetBytes(item.Caption));

                        string metaJson = JsonSerializer.Serialize(new
                        {
                            key,
                            width = item.Width,
                            height = item.Height,
                            bucket = item.Bucket,
                            format = item.Format.ToString().ToLowerInvariant(),
                            sha256 = item.Sha256,
                            caption = item.Caption,
                            source = item.RelativePath
                        });
                        tar.WriteEntry($"{key}.json", Utf8NoBom.GetBytes(metaJson));
                    }
                }
                File.Move(tmpPath, shardPath, overwrite: true);
            }
            catch
            {
                try { if (File.Exists(tmpPath)) File.Delete(tmpPath); } catch { }
                throw;
            }

            long shardLen = new FileInfo(shardPath).Length;
            totalPackedBytes += shardLen;
            shards.Add(new ShardFileInfo(shardName, count, shardLen, primaryBucket));
            shardIdx++;
            progress?.Report($"[Foundry] Packed {shardName} ({count:N0} samples, {CheckpointInspector.FormatBytes(shardLen)})");
        }

        // Clean up any stale higher-numbered shards or orphaned .tar.tmp.* files from previous runs.
        int cleanedStale = 0;
        foreach (string existing in Directory.EnumerateFiles(outDir, "shard-*.tar*"))
        {
            string name = Path.GetFileName(existing);
            if (name.Contains(".tar.tmp.", StringComparison.OrdinalIgnoreCase))
            {
                try { File.Delete(existing); cleanedStale++; } catch { }
                continue;
            }
            if (name.StartsWith("shard-", StringComparison.OrdinalIgnoreCase) &&
                name.EndsWith(".tar", StringComparison.OrdinalIgnoreCase) &&
                int.TryParse(name.AsSpan(6, name.Length - 10), System.Globalization.CultureInfo.InvariantCulture, out int oldIdx) &&
                oldIdx >= shardIdx)
            {
                try { File.Delete(existing); cleanedStale++; } catch { }
            }
        }
        if (cleanedStale > 0)
        {
            progress?.Report($"[Foundry] Removed {cleanedStale:N0} stale shard/temp file(s) from previous run.");
        }

        string manifestPath = Path.Combine(outDir, "dataset_manifest.json");
        var summary = new DatasetFoundrySummary
        {
            InputDirectory = inDir,
            OutputShardsDirectory = outDir,
            ManifestPath = manifestPath,
            TotalFilesScanned = files.Length,
            KeptSamples = orderedForShards.Count,
            CaptionedSamples = captionedCount,
            RejectedCorrupt = rejCorrupt,
            RejectedAnimatedOrUnsupported = rejAnim,
            RejectedLowRes = rejLowRes,
            RejectedExtremeAspect = rejAspect,
            RejectedDuplicates = rejDupes,
            RejectedMissingCaption = rejNoCap,
            TotalPackedBytes = totalPackedBytes,
            BucketHistogram = bucketHist,
            Shards = shards
        };

        string manifestJson = JsonSerializer.Serialize(summary, new JsonSerializerOptions { WriteIndented = true });
        await File.WriteAllTextAsync(manifestPath, manifestJson, Utf8NoBom, ct).ConfigureAwait(false);
        return summary;
    }

    /// <summary>
    /// Zero-VLM fallback captioner: generates clean descriptive .txt sidecars from subfolder + filename tokens
    /// so users can train a brand-new image model immediately from labeled folders without running a vision server.
    /// </summary>
    public static async Task<(int Written, int SkippedExisting)> GenerateFallbackCaptionsAsync(
        string directory,
        bool overwriteExisting = false,
        CancellationToken ct = default)
    {
        string dir = await Task.Run(() => FoundryPaths.ExpandPath(directory), ct).ConfigureAwait(false);
        if (!await Task.Run(() => Directory.Exists(dir), ct).ConfigureAwait(false))
            throw new DirectoryNotFoundException($"Directory not found: {dir}");

        string[] images = await Task.Run(() => FoundryPaths.SafeEnumerateFiles(dir)
            .Where(f => Path.GetExtension(f).ToLowerInvariant() is ".png" or ".jpg" or ".jpeg" or ".webp" or ".bmp")
            .OrderBy(f => f, StringComparer.OrdinalIgnoreCase)
            .ToArray(), ct).ConfigureAwait(false);

        int written = 0, skipped = 0;
        foreach (string img in images)
        {
            ct.ThrowIfCancellationRequested();
            string txt = Path.ChangeExtension(img, ".txt");
            if (!overwriteExisting && File.Exists(txt) && new FileInfo(txt).Length > 0)
            {
                skipped++;
                continue;
            }

            string relDir = Path.GetRelativePath(dir, Path.GetDirectoryName(img) ?? dir);
            var parts = new List<string>();
            if (!string.IsNullOrWhiteSpace(relDir) && relDir != ".")
            {
                string cleanFolder = CleanCaptionTokens(relDir.Replace('\\', ' ').Replace('/', ' '));
                if (!string.IsNullOrWhiteSpace(cleanFolder)) parts.Add(cleanFolder);
            }
            string cleanStem = CleanCaptionTokens(Path.GetFileNameWithoutExtension(img));
            if (!string.IsNullOrWhiteSpace(cleanStem)) parts.Add(cleanStem);

            string caption = parts.Count > 0 ? string.Join(", ", parts) : "training image";
            await File.WriteAllTextAsync(txt, caption, Utf8NoBom, ct).ConfigureAwait(false);
            written++;
        }

        return (written, skipped);
    }

    private static string CleanCaptionTokens(string raw)
    {
        var tokens = raw
            .Replace('_', ' ')
            .Replace('-', ' ')
            .Split(' ', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
            .Where(t => !t.All(char.IsDigit)) // strip pure numeric counters like 0001
            .ToArray();
        return string.Join(' ', tokens).ToLowerInvariant();
    }

    private static async Task<string> ComputeSha256HexAsync(string path, CancellationToken ct)
    {
        using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite, 128 * 1024, useAsync: true);
        byte[] hash = await SHA256.HashDataAsync(fs, ct).ConfigureAwait(false);
        return Convert.ToHexStringLower(hash);
    }

    private static bool VerifyPngTailIend(FileStream fs, long fileLen)
    {
        if (fileLen < 20) return false;
        int tailLen = (int)Math.Min(64, fileLen);
        Span<byte> tail = stackalloc byte[tailLen];
        fs.Position = fileLen - tailLen;
        fs.ReadExactly(tail);
        ReadOnlySpan<byte> iend = [0x00, 0x00, 0x00, 0x00, (byte)'I', (byte)'E', (byte)'N', (byte)'D', 0xAE, 0x42, 0x60, 0x82];
        return tail.IndexOf(iend) >= 0;
    }

    private static bool ScanPngForActl(FileStream fs)
    {
        fs.Position = 8;
        Span<byte> hdr = stackalloc byte[8];
        for (int chunks = 0; chunks < 32 && fs.Position + 8 <= fs.Length; chunks++)
        {
            if (fs.Read(hdr) != 8) break;
            uint len = BinaryPrimitives.ReadUInt32BigEndian(hdr[..4]);
            if (hdr[4] == 'a' && hdr[5] == 'c' && hdr[6] == 'T' && hdr[7] == 'L') return true;
            if (hdr[4] == 'I' && hdr[5] == 'D' && hdr[6] == 'A' && hdr[7] == 'T') return false;
            if (hdr[4] == 'I' && hdr[5] == 'E' && hdr[6] == 'N' && hdr[7] == 'D') return false;
            long next = fs.Position + len + 4;
            if (next < fs.Position || next > fs.Length) break;
            fs.Position = next;
        }
        return false;
    }

    private static bool VerifyJpegTailEoi(FileStream fs, long fileLen)
    {
        if (fileLen < 4) return false;
        int tailLen = (int)Math.Min(64, fileLen);
        Span<byte> tail = stackalloc byte[tailLen];
        fs.Position = fileLen - tailLen;
        fs.ReadExactly(tail);
        for (int i = tailLen - 2; i >= 0; i--)
        {
            if (tail[i] == 0xFF && tail[i + 1] == 0xD9) return true;
        }
        return false;
    }

    private static (bool Ok, int Width, int Height, string? Error) ParseJpegDimensions(FileStream fs)
    {
        fs.Position = 2;
        bool swapDims = false;
        Span<byte> buf = stackalloc byte[8];
        while (fs.Position + 4 <= fs.Length)
        {
            int b = fs.ReadByte();
            if (b < 0) break;
            if (b != 0xFF) continue;

            int marker;
            do { marker = fs.ReadByte(); } while (marker == 0xFF);
            if (marker < 0 || marker == 0xD9 || marker == 0xDA) break; // EOI or SOS
            if (marker is >= 0xD0 and <= 0xD8 or 0x01) continue; // standalone markers

            if (fs.Read(buf[..2]) != 2) break;
            int segLen = BinaryPrimitives.ReadUInt16BigEndian(buf[..2]);
            if (segLen < 2 || fs.Position + segLen - 2 > fs.Length) break;

            // APP1 EXIF Orientation check (tags 5..8 rotate 90/270 deg)
            if (marker == 0xE1 && segLen >= 16 && segLen <= 65535)
            {
                long segStart = fs.Position;
                byte[] exif = new byte[segLen - 2];
                fs.ReadExactly(exif);
                int orient = TryReadExifOrientation(exif);
                if (orient is >= 5 and <= 8) swapDims = true;
                fs.Position = segStart + segLen - 2;
                continue;
            }

            bool isSof = (marker >= 0xC0 && marker <= 0xCF) && marker != 0xC4 && marker != 0xC8 && marker != 0xCC;
            if (isSof && segLen >= 7)
            {
                if (fs.Read(buf[..5]) != 5) break;
                int h = BinaryPrimitives.ReadUInt16BigEndian(buf.Slice(1, 2));
                int w = BinaryPrimitives.ReadUInt16BigEndian(buf.Slice(3, 2));
                if (w <= 0 || h <= 0) return (false, 0, 0, "Zero JPEG SOF dimensions");
                return swapDims ? (true, h, w, null) : (true, w, h, null);
            }

            fs.Position += segLen - 2;
        }
        return (false, 0, 0, "No JPEG SOF frame header found");
    }

    private static int TryReadExifOrientation(ReadOnlySpan<byte> data)
    {
        if (data.Length < 14 || data[0] != 'E' || data[1] != 'x' || data[2] != 'i' || data[3] != 'f')
            return 1;
        int tiff = 6;
        if (tiff + 8 > data.Length) return 1;
        bool le = data[tiff] == 'I' && data[tiff + 1] == 'I';
        bool be = data[tiff] == 'M' && data[tiff + 1] == 'M';
        if (!le && !be) return 1;

        uint ifdOff = le
            ? BinaryPrimitives.ReadUInt32LittleEndian(data.Slice(tiff + 4, 4))
            : BinaryPrimitives.ReadUInt32BigEndian(data.Slice(tiff + 4, 4));
        int pos = tiff + (int)ifdOff;
        if (pos < tiff || pos + 2 > data.Length) return 1;

        ushort entries = le
            ? BinaryPrimitives.ReadUInt16LittleEndian(data.Slice(pos, 2))
            : BinaryPrimitives.ReadUInt16BigEndian(data.Slice(pos, 2));
        pos += 2;
        for (int i = 0; i < entries && pos + 12 <= data.Length; i++, pos += 12)
        {
            ushort tag = le
                ? BinaryPrimitives.ReadUInt16LittleEndian(data.Slice(pos, 2))
                : BinaryPrimitives.ReadUInt16BigEndian(data.Slice(pos, 2));
            if (tag == 0x0112)
            {
                return le
                    ? BinaryPrimitives.ReadUInt16LittleEndian(data.Slice(pos + 8, 2))
                    : BinaryPrimitives.ReadUInt16BigEndian(data.Slice(pos + 8, 2));
            }
        }
        return 1;
    }

    private static ImageProbeResult ParseWebP(ReadOnlySpan<byte> h)
    {
        string chunk = Encoding.ASCII.GetString(h.Slice(12, 4));
        if (chunk == "VP8X" && h.Length >= 30)
        {
            bool animated = (h[20] & 0x02) != 0;
            int w = 1 + (h[24] | (h[25] << 8) | (h[26] << 16));
            int height = 1 + (h[27] | (h[28] << 8) | (h[29] << 16));
            return animated
                ? new ImageProbeResult(FoundryMediaFormat.WebP, false, w, height, "Animated WebP excluded")
                : new ImageProbeResult(FoundryMediaFormat.WebP, true, w, height);
        }
        if (chunk == "VP8 " && h.Length >= 30 && h[23] == 0x9D && h[24] == 0x01 && h[25] == 0x2A)
        {
            int w = BinaryPrimitives.ReadUInt16LittleEndian(h.Slice(26, 2)) & 0x3FFF;
            int height = BinaryPrimitives.ReadUInt16LittleEndian(h.Slice(28, 2)) & 0x3FFF;
            return new ImageProbeResult(FoundryMediaFormat.WebP, true, w, height);
        }
        if (chunk == "VP8L" && h.Length >= 25 && h[20] == 0x2F)
        {
            uint bits = BinaryPrimitives.ReadUInt32LittleEndian(h.Slice(21, 4));
            int w = (int)(bits & 0x3FFF) + 1;
            int height = (int)((bits >> 14) & 0x3FFF) + 1;
            return new ImageProbeResult(FoundryMediaFormat.WebP, true, w, height);
        }
        return new ImageProbeResult(FoundryMediaFormat.WebP, false, 0, 0, $"Unsupported WebP chunk '{chunk}'");
    }
}
