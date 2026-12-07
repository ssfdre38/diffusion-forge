// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-DiffusionForge-Commercial

using System.Buffers.Binary;
using System.IO.Compression;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace DiffusionForge.Core;

/// <summary>
/// 100% Native C# Clean-Room deterministic word + punctuation + character-fallback tokenizer.
/// Trains directly from raw dataset captions or WebDataset .tar shards with zero Python dependencies,
/// writing byte-for-byte compatible tokenizer.json consumed by both NativeImageGenerator and train_kernel.py.
/// </summary>
public sealed partial class CleanRoomTokenizer
{
    public const int PadId = 0;
    public const int UnkId = 1;
    public const int BosId = 2;
    public const int EosId = 3;

    private static readonly UTF8Encoding Utf8NoBom = new(encoderShouldEmitUTF8Identifier: false);
    private const string AsciiFallbackChars = "abcdefghijklmnopqrstuvwxyz0123456789 ,.-_:;!?/()";

    /// <summary>Foundational color, lighting, texture, and spatial prompt tokens anchored when built-in calibration priors are enabled.</summary>
    public static readonly string[] VisualFundamentalTokens =
    [
        "red", "crimson", "orange", "yellow", "golden", "green", "emerald", "cyan", "teal", "blue", "cobalt", "navy",
        "violet", "purple", "pink", "rose", "magenta", "white", "ivory", "cream", "gray", "silver", "black", "charcoal",
        "peach", "skin", "tone", "tones", "warm", "cool", "bright", "dark", "soft", "vivid", "pastel", "neutral",
        "gradient", "rainbow", "spectrum", "color", "wheel", "light", "lighting", "shadow", "highlight", "specular",
        "left", "right", "top", "bottom", "center", "centered", "side", "large", "small", "two", "circle", "square",
        "sphere", "stripes", "checkerboard", "pattern", "smooth", "sharp", "edges", "contrast", "background", "studio"
    ];

    [GeneratedRegex(@"[A-Za-z0-9_']+|[.,!?;:\-/()]")]
    private static partial Regex TokenRegex();

    public IReadOnlyDictionary<string, int> Vocab => _vocab;
    private readonly Dictionary<string, int> _vocab;

    public CleanRoomTokenizer(Dictionary<string, int> vocab)
    {
        _vocab = vocab ?? throw new ArgumentNullException(nameof(vocab));
    }

    /// <summary>Trains a clean-room vocabulary directly from an enumerable of caption strings.</summary>
    public static CleanRoomTokenizer TrainFromCaptions(IEnumerable<string> captions, int vocabSize = 4096, bool includeVisualFundamentals = false)
    {
        var counts = new Dictionary<string, int>(StringComparer.Ordinal);
        foreach (string cap in captions)
        {
            if (string.IsNullOrWhiteSpace(cap)) continue;
            string lower = cap.ToLowerInvariant();
            foreach (Match m in TokenRegex().Matches(lower))
            {
                string tok = m.Value;
                counts[tok] = counts.TryGetValue(tok, out int n) ? n + 1 : 1;
            }
        }

        var vocab = new Dictionary<string, int>(StringComparer.Ordinal)
        {
            ["<pad>"] = PadId,
            ["<unk>"] = UnkId,
            ["<bos>"] = BosId,
            ["<eos>"] = EosId
        };

        foreach (char ch in AsciiFallbackChars)
        {
            string key = $"@@{ch}";
            if (!vocab.ContainsKey(key) && vocab.Count < vocabSize)
            {
                vocab[key] = vocab.Count;
            }
        }

        if (includeVisualFundamentals)
        {
            foreach (string tok in VisualFundamentalTokens)
            {
                if (!vocab.ContainsKey(tok) && vocab.Count < vocabSize)
                {
                    vocab[tok] = vocab.Count;
                }
            }
        }

        foreach (var kv in counts.OrderByDescending(k => k.Value).ThenBy(k => k.Key, StringComparer.Ordinal))
        {
            if (vocab.Count >= vocabSize) break;
            if (!vocab.ContainsKey(kv.Key))
            {
                vocab[kv.Key] = vocab.Count;
            }
        }

        return new CleanRoomTokenizer(vocab);
    }

    /// <summary>
    /// Trains a clean-room vocabulary directly from packed WebDataset .tar shards (seeking past image bytes in O(1)
    /// so 25GB+ shard sets scan in milliseconds with minimal RAM) or raw .txt sidecars.
    /// </summary>
    public static CleanRoomTokenizer TrainFromDataset(
        string? shardsDir,
        string? rawDir,
        int vocabSize = 4096,
        IProgress<string>? progress = null,
        CancellationToken ct = default,
        bool includeVisualFundamentals = false)
    {
        var captions = new List<string>();
        if (!string.IsNullOrWhiteSpace(shardsDir))
        {
            string expandedShards = FoundryPaths.ExpandPath(shardsDir);
            if (Directory.Exists(expandedShards))
            {
                string[] tarFiles = Directory.EnumerateFiles(expandedShards, "*.tar")
                    .OrderBy(p => p, StringComparer.OrdinalIgnoreCase)
                    .ToArray();

                if (tarFiles.Length > 0)
                {
                    progress?.Report($"[Tokenizer] Seeking .txt captions across {tarFiles.Length:N0} .tar shards (zero-copy image skip)...");
                    for (int i = 0; i < tarFiles.Length; i++)
                    {
                        ct.ThrowIfCancellationRequested();
                        foreach (string cap in PosixTarWriter.EnumerateTextEntries(tarFiles[i], ct))
                        {
                            captions.Add(cap);
                        }
                        if (tarFiles.Length >= 10 && ((i + 1) % 10 == 0 || i + 1 == tarFiles.Length))
                        {
                            progress?.Report($"[Tokenizer] Scanned {i + 1:N0}/{tarFiles.Length:N0} shards ({captions.Count:N0} captions)...");
                        }
                    }
                }
            }
        }

        if (captions.Count == 0 && !string.IsNullOrWhiteSpace(rawDir))
        {
            string expandedRaw = FoundryPaths.ExpandPath(rawDir);
            if (Directory.Exists(expandedRaw))
            {
                foreach (string img in FoundryPaths.SafeEnumerateFiles(expandedRaw)
                             .Where(f => Path.GetExtension(f).ToLowerInvariant() is ".png" or ".jpg" or ".jpeg" or ".webp" or ".bmp")
                             .OrderBy(f => f, StringComparer.OrdinalIgnoreCase))
                {
                    ct.ThrowIfCancellationRequested();
                    string txt = Path.ChangeExtension(img, ".txt");
                    if (File.Exists(txt))
                    {
                        captions.Add(File.ReadAllText(txt).Trim());
                    }
                    else
                    {
                        captions.Add(Path.GetFileNameWithoutExtension(img).Replace('_', ' ').Replace('-', ' '));
                    }
                }

                if (captions.Count == 0)
                {
                    foreach (string txt in FoundryPaths.SafeEnumerateFiles(expandedRaw, "*.txt")
                                 .OrderBy(f => f, StringComparer.OrdinalIgnoreCase))
                    {
                        ct.ThrowIfCancellationRequested();
                        string c = File.ReadAllText(txt).Trim();
                        if (!string.IsNullOrEmpty(c)) captions.Add(c);
                    }
                }
            }
        }

        return TrainFromCaptions(captions, vocabSize, includeVisualFundamentals);
    }

    public void Save(string path)
    {
        string full = Path.GetFullPath(path);
        string? dir = Path.GetDirectoryName(full);
        if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
        string json = JsonSerializer.Serialize(new { vocab = _vocab }, new JsonSerializerOptions { WriteIndented = true });
        string tmp = $"{full}.tmp.{Guid.NewGuid():N}";
        File.WriteAllText(tmp, json, Utf8NoBom);
        File.Move(tmp, full, overwrite: true);
    }

    public static CleanRoomTokenizer Load(string path) => FromJson(File.ReadAllText(path));

    public static CleanRoomTokenizer FromJson(string json)
    {
        using var doc = JsonDocument.Parse(json);
        var vocab = new Dictionary<string, int>(StringComparer.Ordinal);
        if (doc.RootElement.TryGetProperty("vocab", out var vEl) && vEl.ValueKind == JsonValueKind.Object)
        {
            foreach (var prop in vEl.EnumerateObject())
            {
                vocab[prop.Name] = prop.Value.GetInt32();
            }
        }
        return new CleanRoomTokenizer(vocab);
    }

    /// <summary>Encodes a prompt into fixed-length token IDs and boolean attention mask matching Python CleanRoomTokenizer.</summary>
    public (int[] TokenIds, bool[] AttentionMask) Encode(string text, int maxLength)
    {
        int len = Math.Max(2, maxLength);
        var toks = new List<int>(len) { BosId };
        string lower = (text ?? string.Empty).ToLowerInvariant();

        foreach (Match m in TokenRegex().Matches(lower))
        {
            string w = m.Value;
            if (_vocab.TryGetValue(w, out int id))
            {
                toks.Add(id);
            }
            else
            {
                int limit = Math.Min(w.Length, 8);
                for (int i = 0; i < limit; i++)
                {
                    toks.Add(_vocab.TryGetValue($"@@{w[i]}", out int cid) ? cid : UnkId);
                    if (toks.Count >= len - 1) break;
                }
            }
            if (toks.Count >= len - 1) break;
        }

        if (toks.Count >= len) toks.RemoveRange(len - 1, toks.Count - (len - 1));
        toks.Add(EosId);

        int[] ids = new int[len];
        bool[] mask = new bool[len];
        for (int i = 0; i < toks.Count; i++)
        {
            ids[i] = toks[i];
            mask[i] = true;
        }
        return (ids, mask);
    }
}

/// <summary>
/// Zero-dependency pure-.NET 10 BCL 24-bit RGB PNG encoder (uses ZLibStream + IEEE CRC-32).
/// Enables 100% cross-platform native C# image generation with zero Pillow or System.Drawing dependencies.
/// </summary>
public static class NativePngWriter
{
    private static readonly uint[] CrcTable = BuildCrcTable();

    public static byte[] EncodeRgbPngBytes(int width, int height, ReadOnlySpan<byte> rgbBytes)
    {
        if (width <= 0 || height <= 0) throw new ArgumentOutOfRangeException(nameof(width));
        int expected = checked(width * height * 3);
        if (rgbBytes.Length != expected)
            throw new ArgumentException($"Expected {expected} RGB bytes for {width}x{height}, got {rgbBytes.Length}.");

        // Prepare PNG scanlines (filter byte 0 = None per row)
        int stride = width * 3;
        byte[] rawScanlines = new byte[height * (stride + 1)];
        for (int y = 0; y < height; y++)
        {
            int dstRow = y * (stride + 1);
            rawScanlines[dstRow] = 0;
            rgbBytes.Slice(y * stride, stride).CopyTo(rawScanlines.AsSpan(dstRow + 1, stride));
        }

        byte[] idatPayload;
        using (var ms = new MemoryStream())
        {
            using (var zs = new ZLibStream(ms, CompressionLevel.Optimal, leaveOpen: true))
            {
                zs.Write(rawScanlines, 0, rawScanlines.Length);
            }
            idatPayload = ms.ToArray();
        }

        byte[] ihdr = new byte[13];
        BinaryPrimitives.WriteUInt32BigEndian(ihdr.AsSpan(0, 4), (uint)width);
        BinaryPrimitives.WriteUInt32BigEndian(ihdr.AsSpan(4, 4), (uint)height);
        ihdr[8] = 8; // 8-bit depth
        ihdr[9] = 2; // Color type 2 = Truecolor RGB
        ihdr[10] = 0;
        ihdr[11] = 0;
        ihdr[12] = 0;

        using var outMs = new MemoryStream(idatPayload.Length + 128);
        outMs.Write([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]);
        WriteChunk(outMs, "IHDR", ihdr);
        WriteChunk(outMs, "IDAT", idatPayload);
        WriteChunk(outMs, "IEND", ReadOnlySpan<byte>.Empty);
        return outMs.ToArray();
    }

    public static void WriteRgbPng(string outputPath, int width, int height, ReadOnlySpan<byte> rgbBytes)
    {
        byte[] pngBytes = EncodeRgbPngBytes(width, height, rgbBytes);
        string full = Path.GetFullPath(outputPath);
        string? dir = Path.GetDirectoryName(full);
        if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);

        string tmp = $"{full}.tmp.{Guid.NewGuid():N}";
        try
        {
            File.WriteAllBytes(tmp, pngBytes);
            File.Move(tmp, full, overwrite: true);
        }
        catch
        {
            try { if (File.Exists(tmp)) File.Delete(tmp); } catch { }
            throw;
        }
    }

    private static void WriteChunk(Stream s, string type, ReadOnlySpan<byte> data)
    {
        Span<byte> lenBuf = stackalloc byte[4];
        BinaryPrimitives.WriteUInt32BigEndian(lenBuf, (uint)data.Length);
        s.Write(lenBuf);

        byte[] typeBytes = Encoding.ASCII.GetBytes(type);
        s.Write(typeBytes);
        if (!data.IsEmpty) s.Write(data);

        uint crc = 0xFFFFFFFFu;
        crc = UpdateCrc(crc, typeBytes);
        crc = UpdateCrc(crc, data);
        crc ^= 0xFFFFFFFFu;

        Span<byte> crcBuf = stackalloc byte[4];
        BinaryPrimitives.WriteUInt32BigEndian(crcBuf, crc);
        s.Write(crcBuf);
    }

    private static uint UpdateCrc(uint crc, ReadOnlySpan<byte> data)
    {
        for (int i = 0; i < data.Length; i++)
        {
            crc = CrcTable[(crc ^ data[i]) & 0xFF] ^ (crc >> 8);
        }
        return crc;
    }

    private static uint[] BuildCrcTable()
    {
        uint[] table = new uint[256];
        for (uint n = 0; n < 256; n++)
        {
            uint c = n;
            for (int k = 0; k < 8; k++)
            {
                c = (c & 1) != 0 ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            }
            table[n] = c;
        }
        return table;
    }
}
