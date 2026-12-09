// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-DiffusionForge-Commercial

using System.Buffers.Binary;
using System.Diagnostics;
using System.IO.Compression;
using System.Runtime.InteropServices;

namespace DiffusionForge.Core;

/// <summary>Decoded 24-bit RGB image buffer (row-major H x W x 3, values 0..255).</summary>
public readonly record struct DecodedRgbImage(int Width, int Height, byte[] Rgb)
{
    public bool IsValid => Width > 0 && Height > 0 && Rgb is not null && Rgb.Length >= Width * Height * 3;
}

/// <summary>
/// 100% Zero-NuGet cross-platform image decoder and high-quality bicubic resizer for Diffusion Forge.
/// Decodes PNG and BMP in pure managed .NET 10 (all OSes), JPEG/GIF/TIFF/PNG via built-in Windows GDI+ / WIC
/// P/Invoke on Windows, and falls back to ffmpeg on Linux/WebP when needed.
/// </summary>
public static class NativeImageDecoder
{
    private static readonly object GdiLock = new();
    private static IntPtr _gdiToken;
    private static bool _gdiInitialized;

    /// <summary>Decodes PNG, JPEG, BMP, GIF, TIFF, or WebP from disk into a tight RGB byte array.</summary>
    public static DecodedRgbImage DecodeFile(string path, byte alphaBgR = 0, byte alphaBgG = 0, byte alphaBgB = 0)
    {
        byte[] bytes = File.ReadAllBytes(path);
        return DecodeBytes(bytes, alphaBgR, alphaBgG, alphaBgB);
    }

    /// <summary>Decodes PNG, JPEG, BMP, GIF, TIFF, or WebP bytes into a tight RGB byte array.</summary>
    public static DecodedRgbImage DecodeBytes(byte[] data, byte alphaBgR = 0, byte alphaBgG = 0, byte alphaBgB = 0)
    {
        if (data is null || data.Length < 12)
            throw new InvalidDataException("Image payload is empty or too short.");

        // 1. Pure managed PNG (fastest & 100% cross-platform, handles palette/tRNS/RGBA/16-bit cleanly!)
        if (data.Length >= 8 && data[0] == 0x89 && data[1] == 0x50 && data[2] == 0x4E && data[3] == 0x47)
        {
            try
            {
                return DecodePngManaged(data, alphaBgR, alphaBgG, alphaBgB);
            }
            catch
            {
                // Fall through to OS decoder for exotic PNG edge cases (e.g. Adam7 interlaced)
            }
        }

        // 2. Pure managed BMP (24-bit / 32-bit uncompressed)
        if (data[0] == (byte)'B' && data[1] == (byte)'M')
        {
            try
            {
                return DecodeBmpManaged(data, alphaBgR, alphaBgG, alphaBgB);
            }
            catch { }
        }

        // 3. Windows native GDI+ (handles JPEG, PNG, GIF, TIFF, BMP natively with zero NuGet!)
        if (OperatingSystem.IsWindows())
        {
            bool isWebp = data.Length >= 12 && data[0] == (byte)'R' && data[1] == (byte)'I' && data[2] == (byte)'F' && data[3] == (byte)'F'
                          && data[8] == (byte)'W' && data[9] == (byte)'E' && data[10] == (byte)'B' && data[11] == (byte)'P';
            if (!isWebp)
            {
                try
                {
                    return DecodeViaGdiPlus(data, alphaBgR, alphaBgG, alphaBgB);
                }
                catch { }
            }
        }

        // 4. Cross-platform fallback via ffmpeg (handles WebP on all OSes + JPEG on Linux)
        if (TryDecodeViaFfmpeg(data, alphaBgR, alphaBgG, alphaBgB, out var ffImg))
            return ffImg;

        throw new NotSupportedException("Unable to decode image format (supported natively: PNG, BMP, Windows JPEG/GIF/TIFF, plus WebP/all via ffmpeg).");
    }

    /// <summary>
    /// Preprocesses any RGB image for SmilingWolf WD14 v3 ONNX: pads onto a white square,
    /// bicubic-resizes to targetSize x targetSize (448x448), and writes NHWC BGR float32 [0..255].
    /// </summary>
    public static float[] PreprocessForWd14(DecodedRgbImage src, int targetSize = 448)
    {
        int side = Math.Max(src.Width, src.Height);
        byte[] square;
        if (src.Width == src.Height)
        {
            square = src.Rgb;
        }
        else
        {
            square = new byte[side * side * 3];
            Array.Fill(square, (byte)255);
            int ox = (side - src.Width) / 2;
            int oy = (side - src.Height) / 2;
            for (int y = 0; y < src.Height; y++)
            {
                Buffer.BlockCopy(src.Rgb, y * src.Width * 3, square, ((oy + y) * side + ox) * 3, src.Width * 3);
            }
        }

        byte[] resized = side == targetSize
            ? square
            : ResizeBicubicRgb(square, side, side, targetSize, targetSize);

        float[] bgr = new float[targetSize * targetSize * 3];
        int pixels = targetSize * targetSize;
        for (int i = 0; i < pixels; i++)
        {
            int o = i * 3;
            bgr[o + 0] = resized[o + 2]; // B
            bgr[o + 1] = resized[o + 1]; // G
            bgr[o + 2] = resized[o + 0]; // R
        }
        return bgr;
    }

    /// <summary>
    /// Computes area-preserving multi-aspect-ratio (Width, Height) buckets around targetRes,
    /// each divisible by align (VaeDownsample * PatchSize, typically 16), so portrait/landscape photos
    /// keep 100% of heads, feet, and full compositions intact without square-crop slicing.
    /// </summary>
    public static (int Width, int Height)[] GetAspectBuckets(int targetRes, int align = 16)
    {
        align = Math.Max(8, align);
        int sq = Math.Max(align, (targetRes / align) * align);
        if (sq <= align * 2) return [(sq, sq)];

        double targetArea = (double)sq * sq;
        double[] ratios = [1.0, 0.78, 0.62, 1.28, 1.60]; // 1:1, portrait ~7:9, tall ~5:8, landscape ~9:7, wide ~8:5
        var set = new HashSet<(int, int)>();
        var result = new List<(int, int)>();
        foreach (double ar in ratios)
        {
            int bw = Math.Max(align * 2, (int)Math.Round(Math.Sqrt(targetArea * ar) / align) * align);
            int bh = Math.Max(align * 2, (int)Math.Round(Math.Sqrt(targetArea / ar) / align) * align);
            if (set.Add((bw, bh))) result.Add((bw, bh));
        }
        return result.ToArray();
    }

    /// <summary>Snaps an image's native (srcW, srcH) to the closest area-preserving aspect bucket.</summary>
    public static (int Width, int Height) SnapToAspectBucket(int srcW, int srcH, int targetRes, int align = 16)
    {
        var buckets = GetAspectBuckets(targetRes, align);
        double srcAr = (double)Math.Max(1, srcW) / Math.Max(1, srcH);
        var best = buckets[0];
        double bestErr = double.MaxValue;
        foreach (var b in buckets)
        {
            double err = Math.Abs(Math.Log(srcAr) - Math.Log((double)b.Width / b.Height));
            if (err < bestErr) { bestErr = err; best = b; }
        }
        return best;
    }

    /// <summary>
    /// Aspect-preserving smart pan/crop + optional 50% horizontal flip -> CHW float32 tensor in [-1, 1]
    /// supporting arbitrary rectangular (targetW, targetH) aspect buckets!
    /// </summary>
    public static (float[] TensorChw, bool Flipped) SmartTransformToTrainingTensor(
        DecodedRgbImage src,
        int targetW,
        int targetH,
        Random rng,
        bool smartAug = true,
        bool forceFlip = false)
    {
        double scaleJitter = smartAug ? (1.0 + rng.NextDouble() * 0.10) : 1.0;
        double scale = Math.Max((double)targetW / Math.Max(1, src.Width), (double)targetH / Math.Max(1, src.Height)) * scaleJitter;
        int nw = Math.Max(targetW, (int)Math.Round(src.Width * scale));
        int nh = Math.Max(targetH, (int)Math.Round(src.Height * scale));

        int x0 = smartAug ? rng.Next(0, Math.Max(0, nw - targetW) + 1) : Math.Max(0, (nw - targetW) / 2);
        int y0 = smartAug ? rng.Next(0, Math.Max(0, nh - targetH) + 1) : Math.Max(0, (nh - targetH) / 2);
        bool flip = forceFlip || (smartAug && rng.NextDouble() < 0.5);

        float[] chw = new float[3 * targetH * targetW];
        int hw = targetH * targetW;
        float sx = (float)src.Width / nw;
        float sy = (float)src.Height / nh;
        byte[] rgb = src.Rgb;
        int sw = src.Width, sh = src.Height;

        for (int dy = 0; dy < targetH; dy++)
        {
            float fy = (y0 + dy + 0.5f) * sy - 0.5f;
            int iy = (int)MathF.Floor(fy);
            float ty = fy - iy;
            float wy0 = CubicWeight(ty + 1f);
            float wy1 = CubicWeight(ty);
            float wy2 = CubicWeight(1f - ty);
            float wy3 = CubicWeight(2f - ty);
            int yA = Math.Clamp(iy - 1, 0, sh - 1) * sw;
            int yB = Math.Clamp(iy, 0, sh - 1) * sw;
            int yC = Math.Clamp(iy + 1, 0, sh - 1) * sw;
            int yD = Math.Clamp(iy + 2, 0, sh - 1) * sw;

            for (int dx = 0; dx < targetW; dx++)
            {
                int sampleDx = flip ? (targetW - 1 - dx) : dx;
                float fx = (x0 + sampleDx + 0.5f) * sx - 0.5f;
                int ix = (int)MathF.Floor(fx);
                float tx = fx - ix;
                float wx0 = CubicWeight(tx + 1f);
                float wx1 = CubicWeight(tx);
                float wx2 = CubicWeight(1f - tx);
                float wx3 = CubicWeight(2f - tx);
                int xA = Math.Clamp(ix - 1, 0, sw - 1);
                int xB = Math.Clamp(ix, 0, sw - 1);
                int xC = Math.Clamp(ix + 1, 0, sw - 1);
                int xD = Math.Clamp(ix + 2, 0, sw - 1);

                float r = 0f, g = 0f, b = 0f;
                AccumRow(rgb, yA, xA, xB, xC, xD, wx0, wx1, wx2, wx3, wy0, ref r, ref g, ref b);
                AccumRow(rgb, yB, xA, xB, xC, xD, wx0, wx1, wx2, wx3, wy1, ref r, ref g, ref b);
                AccumRow(rgb, yC, xA, xB, xC, xD, wx0, wx1, wx2, wx3, wy2, ref r, ref g, ref b);
                AccumRow(rgb, yD, xA, xB, xC, xD, wx0, wx1, wx2, wx3, wy3, ref r, ref g, ref b);

                int p = dy * targetW + dx;
                chw[p] = Math.Clamp(r * (2f / 255f) - 1f, -1f, 1f);
                chw[hw + p] = Math.Clamp(g * (2f / 255f) - 1f, -1f, 1f);
                chw[2 * hw + p] = Math.Clamp(b * (2f / 255f) - 1f, -1f, 1f);
            }
        }

        return (chw, flip);
    }

    public static (float[] TensorChw, bool Flipped) SmartTransformToTrainingTensor(
        DecodedRgbImage src,
        int res,
        Random rng,
        bool smartAug = true) =>
        SmartTransformToTrainingTensor(src, res, res, rng, smartAug, forceFlip: false);

    public static byte[] ResizeBicubicRgb(byte[] src, int sw, int sh, int dw, int dh)
    {
        byte[] dst = new byte[dw * dh * 3];
        float sx = (float)sw / dw;
        float sy = (float)sh / dh;
        for (int dy = 0; dy < dh; dy++)
        {
            float fy = (dy + 0.5f) * sy - 0.5f;
            int iy = (int)MathF.Floor(fy);
            float ty = fy - iy;
            float wy0 = CubicWeight(ty + 1f);
            float wy1 = CubicWeight(ty);
            float wy2 = CubicWeight(1f - ty);
            float wy3 = CubicWeight(2f - ty);
            int yA = Math.Clamp(iy - 1, 0, sh - 1) * sw;
            int yB = Math.Clamp(iy, 0, sh - 1) * sw;
            int yC = Math.Clamp(iy + 1, 0, sh - 1) * sw;
            int yD = Math.Clamp(iy + 2, 0, sh - 1) * sw;

            for (int dx = 0; dx < dw; dx++)
            {
                float fx = (dx + 0.5f) * sx - 0.5f;
                int ix = (int)MathF.Floor(fx);
                float tx = fx - ix;
                float wx0 = CubicWeight(tx + 1f);
                float wx1 = CubicWeight(tx);
                float wx2 = CubicWeight(1f - tx);
                float wx3 = CubicWeight(2f - tx);
                int xA = Math.Clamp(ix - 1, 0, sw - 1);
                int xB = Math.Clamp(ix, 0, sw - 1);
                int xC = Math.Clamp(ix + 1, 0, sw - 1);
                int xD = Math.Clamp(ix + 2, 0, sw - 1);

                float r = 0f, g = 0f, b = 0f;
                AccumRow(src, yA, xA, xB, xC, xD, wx0, wx1, wx2, wx3, wy0, ref r, ref g, ref b);
                AccumRow(src, yB, xA, xB, xC, xD, wx0, wx1, wx2, wx3, wy1, ref r, ref g, ref b);
                AccumRow(src, yC, xA, xB, xC, xD, wx0, wx1, wx2, wx3, wy2, ref r, ref g, ref b);
                AccumRow(src, yD, xA, xB, xC, xD, wx0, wx1, wx2, wx3, wy3, ref r, ref g, ref b);

                int o = (dy * dw + dx) * 3;
                dst[o + 0] = (byte)Math.Clamp((int)MathF.Round(r), 0, 255);
                dst[o + 1] = (byte)Math.Clamp((int)MathF.Round(g), 0, 255);
                dst[o + 2] = (byte)Math.Clamp((int)MathF.Round(b), 0, 255);
            }
        }
        return dst;
    }

    private static float CubicWeight(float x)
    {
        x = MathF.Abs(x);
        const float a = -0.5f; // Catmull-Rom (matches Pillow BICUBIC)
        if (x <= 1f) return ((a + 2f) * x - (a + 3f)) * x * x + 1f;
        if (x < 2f) return ((a * x - 5f * a) * x + 8f * a) * x - 4f * a;
        return 0f;
    }

    private static void AccumRow(
        byte[] rgb, int rowBase, int x0, int x1, int x2, int x3,
        float w0, float w1, float w2, float w3, float wy,
        ref float r, ref float g, ref float b)
    {
        int i0 = (rowBase + x0) * 3;
        int i1 = (rowBase + x1) * 3;
        int i2 = (rowBase + x2) * 3;
        int i3 = (rowBase + x3) * 3;
        r += wy * (rgb[i0] * w0 + rgb[i1] * w1 + rgb[i2] * w2 + rgb[i3] * w3);
        g += wy * (rgb[i0 + 1] * w0 + rgb[i1 + 1] * w1 + rgb[i2 + 1] * w2 + rgb[i3 + 1] * w3);
        b += wy * (rgb[i0 + 2] * w0 + rgb[i1 + 2] * w1 + rgb[i2 + 2] * w2 + rgb[i3 + 2] * w3);
    }

    // ==================== PURE MANAGED PNG DECODER ====================

    private static DecodedRgbImage DecodePngManaged(byte[] data, byte bgR, byte bgG, byte bgB)
    {
        int pos = 8;
        int width = 0, height = 0;
        byte bitDepth = 0, colorType = 0, interlace = 0;
        byte[]? palette = null;
        byte[]? trns = null;
        using var idat = new MemoryStream();

        while (pos + 12 <= data.Length)
        {
            int len = BinaryPrimitives.ReadInt32BigEndian(data.AsSpan(pos, 4));
            if (len < 0 || pos + 12 + len > data.Length) break;
            uint chunkType = BinaryPrimitives.ReadUInt32BigEndian(data.AsSpan(pos + 4, 4));
            int payloadOff = pos + 8;

            if (chunkType == 0x49484452) // IHDR
            {
                width = BinaryPrimitives.ReadInt32BigEndian(data.AsSpan(payloadOff, 4));
                height = BinaryPrimitives.ReadInt32BigEndian(data.AsSpan(payloadOff + 4, 4));
                bitDepth = data[payloadOff + 8];
                colorType = data[payloadOff + 9];
                interlace = data[payloadOff + 12];
            }
            else if (chunkType == 0x504C5445) // PLTE
            {
                palette = data.AsSpan(payloadOff, len).ToArray();
            }
            else if (chunkType == 0x74524E53) // tRNS
            {
                trns = data.AsSpan(payloadOff, len).ToArray();
            }
            else if (chunkType == 0x49444154) // IDAT
            {
                idat.Write(data, payloadOff, len);
            }
            else if (chunkType == 0x49454E44) // IEND
            {
                break;
            }
            pos += 12 + len;
        }

        if (width <= 0 || height <= 0 || interlace != 0 || (bitDepth != 8 && bitDepth != 16))
            throw new NotSupportedException("Unsupported PNG header (interlaced or sub-byte bit depth).");

        int channels = colorType switch
        {
            0 => 1, // Gray
            2 => 3, // RGB
            3 => 1, // Indexed palette
            4 => 2, // Gray + Alpha
            6 => 4, // RGBA
            _ => throw new NotSupportedException($"Unsupported PNG colorType {colorType}.")
        };

        int bpp = channels * (bitDepth / 8);
        int stride = width * bpp;

        idat.Position = 0;
        byte[] raw = new byte[height * (stride + 1)];
        using (var zs = new ZLibStream(idat, CompressionMode.Decompress, leaveOpen: true))
        {
            int filled = 0;
            while (filled < raw.Length)
            {
                int n = zs.Read(raw, filled, raw.Length - filled);
                if (n <= 0) break;
                filled += n;
            }
            if (filled < raw.Length)
                throw new InvalidDataException("Truncated PNG IDAT stream.");
        }

        byte[] prev = new byte[stride];
        byte[] curr = new byte[stride];
        byte[] rgb = new byte[width * height * 3];

        for (int y = 0; y < height; y++)
        {
            int rowOff = y * (stride + 1);
            byte filter = raw[rowOff];
            Buffer.BlockCopy(raw, rowOff + 1, curr, 0, stride);

            switch (filter)
            {
                case 0: break;
                case 1: // Sub
                    for (int i = bpp; i < stride; i++) curr[i] = (byte)(curr[i] + curr[i - bpp]);
                    break;
                case 2: // Up
                    for (int i = 0; i < stride; i++) curr[i] = (byte)(curr[i] + prev[i]);
                    break;
                case 3: // Average
                    for (int i = 0; i < stride; i++)
                    {
                        int a = i >= bpp ? curr[i - bpp] : 0;
                        int b = prev[i];
                        curr[i] = (byte)(curr[i] + ((a + b) >> 1));
                    }
                    break;
                case 4: // Paeth
                    for (int i = 0; i < stride; i++)
                    {
                        int a = i >= bpp ? curr[i - bpp] : 0;
                        int b = prev[i];
                        int c = i >= bpp ? prev[i - bpp] : 0;
                        curr[i] = (byte)(curr[i] + PaethPredictor(a, b, c));
                    }
                    break;
                default:
                    throw new InvalidDataException($"Invalid PNG filter {filter}.");
            }

            int dstRow = y * width * 3;
            int step = bitDepth == 16 ? 2 : 1;
            for (int x = 0; x < width; x++)
            {
                int s = x * bpp;
                int d = dstRow + x * 3;
                byte r, g, b, a = 255;
                if (colorType == 2)
                {
                    r = curr[s]; g = curr[s + step]; b = curr[s + 2 * step];
                }
                else if (colorType == 6)
                {
                    r = curr[s]; g = curr[s + step]; b = curr[s + 2 * step]; a = curr[s + 3 * step];
                }
                else if (colorType == 0)
                {
                    r = g = b = curr[s];
                }
                else if (colorType == 4)
                {
                    r = g = b = curr[s]; a = curr[s + step];
                }
                else // Palette (colorType == 3)
                {
                    int pi = curr[s];
                    if (palette is null || pi * 3 + 2 >= palette.Length) { r = g = b = 0; }
                    else { r = palette[pi * 3]; g = palette[pi * 3 + 1]; b = palette[pi * 3 + 2]; }
                    if (trns is not null && pi < trns.Length) a = trns[pi];
                }

                if (a == 255)
                {
                    rgb[d] = r; rgb[d + 1] = g; rgb[d + 2] = b;
                }
                else if (a == 0)
                {
                    rgb[d] = bgR; rgb[d + 1] = bgG; rgb[d + 2] = bgB;
                }
                else
                {
                    int inv = 255 - a;
                    rgb[d] = (byte)((r * a + bgR * inv + 127) / 255);
                    rgb[d + 1] = (byte)((g * a + bgG * inv + 127) / 255);
                    rgb[d + 2] = (byte)((b * a + bgB * inv + 127) / 255);
                }
            }

            (prev, curr) = (curr, prev);
        }

        return new DecodedRgbImage(width, height, rgb);
    }

    private static int PaethPredictor(int a, int b, int c)
    {
        int p = a + b - c;
        int pa = Math.Abs(p - a);
        int pb = Math.Abs(p - b);
        int pc = Math.Abs(p - c);
        if (pa <= pb && pa <= pc) return a;
        return pb <= pc ? b : c;
    }

    // ==================== PURE MANAGED BMP DECODER ====================

    private static DecodedRgbImage DecodeBmpManaged(byte[] data, byte bgR, byte bgG, byte bgB)
    {
        if (data.Length < 54) throw new InvalidDataException("Truncated BMP.");
        int pixelOffset = BinaryPrimitives.ReadInt32LittleEndian(data.AsSpan(10, 4));
        int width = BinaryPrimitives.ReadInt32LittleEndian(data.AsSpan(18, 4));
        int rawHeight = BinaryPrimitives.ReadInt32LittleEndian(data.AsSpan(22, 4));
        short bpp = BinaryPrimitives.ReadInt16LittleEndian(data.AsSpan(28, 2));
        int compression = BinaryPrimitives.ReadInt32LittleEndian(data.AsSpan(30, 4));
        if (compression != 0 || (bpp != 24 && bpp != 32) || width <= 0 || rawHeight == 0)
            throw new NotSupportedException("Unsupported BMP format.");

        bool topDown = rawHeight < 0;
        int height = Math.Abs(rawHeight);
        int bytesPerPx = bpp / 8;
        int rowStride = ((width * bytesPerPx + 3) / 4) * 4;
        if (pixelOffset + rowStride * height > data.Length) throw new InvalidDataException("Truncated BMP pixels.");

        byte[] rgb = new byte[width * height * 3];
        for (int y = 0; y < height; y++)
        {
            int srcY = topDown ? y : (height - 1 - y);
            int srcRow = pixelOffset + srcY * rowStride;
            int dstRow = y * width * 3;
            for (int x = 0; x < width; x++)
            {
                int s = srcRow + x * bytesPerPx;
                int d = dstRow + x * 3;
                byte b = data[s], g = data[s + 1], r = data[s + 2];
                byte a = bytesPerPx == 4 ? data[s + 3] : (byte)255;
                if (a == 255)
                {
                    rgb[d] = r; rgb[d + 1] = g; rgb[d + 2] = b;
                }
                else
                {
                    int inv = 255 - a;
                    rgb[d] = (byte)((r * a + bgR * inv + 127) / 255);
                    rgb[d + 1] = (byte)((g * a + bgG * inv + 127) / 255);
                    rgb[d + 2] = (byte)((b * a + bgB * inv + 127) / 255);
                }
            }
        }
        return new DecodedRgbImage(width, height, rgb);
    }

    // ==================== WINDOWS NATIVE GDI+ P/INVOKE (JPEG / GIF / TIFF / PNG) ====================

    [StructLayout(LayoutKind.Sequential)]
    private struct GdiplusStartupInput
    {
        public uint GdiplusVersion;
        public IntPtr DebugEventCallback;
        public int SuppressBackgroundThread;
        public int SuppressExternalCodecs;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct GdiRect { public int X, Y, Width, Height; }

    [StructLayout(LayoutKind.Sequential)]
    private struct BitmapDataNative
    {
        public uint Width;
        public uint Height;
        public int Stride;
        public int PixelFormat;
        public IntPtr Scan0;
        public IntPtr Reserved;
    }

    private const int PixelFormat32bppArgb = 0x26200A;
    private const uint ImageLockModeRead = 1;

    [DllImport("gdiplus.dll")]
    private static extern int GdiplusStartup(out IntPtr token, ref GdiplusStartupInput input, IntPtr output);

    [DllImport("gdiplus.dll")]
    private static extern int GdipCreateBitmapFromStream(IntPtr stream, out IntPtr bitmap);

    [DllImport("gdiplus.dll")]
    private static extern int GdipGetImageWidth(IntPtr image, out uint width);

    [DllImport("gdiplus.dll")]
    private static extern int GdipGetImageHeight(IntPtr image, out uint height);

    [DllImport("gdiplus.dll")]
    private static extern int GdipBitmapLockBits(IntPtr bitmap, ref GdiRect rect, uint flags, int format, out BitmapDataNative lockedData);

    [DllImport("gdiplus.dll")]
    private static extern int GdipBitmapUnlockBits(IntPtr bitmap, ref BitmapDataNative lockedData);

    [DllImport("gdiplus.dll")]
    private static extern int GdipDisposeImage(IntPtr image);

    [DllImport("kernel32.dll")]
    private static extern IntPtr GlobalAlloc(uint uFlags, UIntPtr dwBytes);

    [DllImport("kernel32.dll")]
    private static extern IntPtr GlobalLock(IntPtr hMem);

    [DllImport("kernel32.dll")]
    private static extern bool GlobalUnlock(IntPtr hMem);

    [DllImport("kernel32.dll")]
    private static extern IntPtr GlobalFree(IntPtr hMem);

    [DllImport("ole32.dll")]
    private static extern int CreateStreamOnHGlobal(IntPtr hGlobal, [MarshalAs(UnmanagedType.Bool)] bool fDeleteOnRelease, out IntPtr ppstm);

    private static void EnsureGdiPlus()
    {
        if (_gdiInitialized) return;
        lock (GdiLock)
        {
            if (_gdiInitialized) return;
            var input = new GdiplusStartupInput { GdiplusVersion = 1 };
            int st = GdiplusStartup(out _gdiToken, ref input, IntPtr.Zero);
            if (st != 0) throw new InvalidOperationException($"GdiplusStartup failed (status={st}).");
            _gdiInitialized = true;
        }
    }

    private static unsafe DecodedRgbImage DecodeViaGdiPlus(byte[] data, byte bgR, byte bgG, byte bgB)
    {
        EnsureGdiPlus();
        IntPtr hGlobal = GlobalAlloc(0x0002 /* GMEM_MOVEABLE */, (UIntPtr)data.Length);
        if (hGlobal == IntPtr.Zero) throw new OutOfMemoryException("GlobalAlloc failed.");

        IntPtr lockedMem = GlobalLock(hGlobal);
        if (lockedMem == IntPtr.Zero) { GlobalFree(hGlobal); throw new InvalidOperationException("GlobalLock failed."); }
        try
        {
            Marshal.Copy(data, 0, lockedMem, data.Length);
        }
        finally
        {
            GlobalUnlock(hGlobal);
        }

        int hr = CreateStreamOnHGlobal(hGlobal, fDeleteOnRelease: true, out IntPtr pStream);
        if (hr != 0 || pStream == IntPtr.Zero)
        {
            GlobalFree(hGlobal);
            throw new InvalidOperationException($"CreateStreamOnHGlobal failed (hr=0x{hr:X8}).");
        }

        IntPtr bmp = IntPtr.Zero;
        try
        {
            int st = GdipCreateBitmapFromStream(pStream, out bmp);
            if (st != 0 || bmp == IntPtr.Zero)
                throw new InvalidDataException($"GdipCreateBitmapFromStream failed (status={st}).");

            GdipGetImageWidth(bmp, out uint w);
            GdipGetImageHeight(bmp, out uint h);
            if (w == 0 || h == 0 || w > 32768 || h > 32768)
                throw new InvalidDataException($"Invalid image dimensions {w}x{h}.");

            var rect = new GdiRect { X = 0, Y = 0, Width = (int)w, Height = (int)h };
            st = GdipBitmapLockBits(bmp, ref rect, ImageLockModeRead, PixelFormat32bppArgb, out var bd);
            if (st != 0) throw new InvalidOperationException($"GdipBitmapLockBits failed (status={st}).");
            try
            {
                byte[] rgb = new byte[w * h * 3];
                byte* scan0 = (byte*)bd.Scan0;
                for (int y = 0; y < (int)h; y++)
                {
                    byte* row = scan0 + y * bd.Stride;
                    int dstRow = y * (int)w * 3;
                    for (int x = 0; x < (int)w; x++)
                    {
                        byte b = row[x * 4 + 0];
                        byte g = row[x * 4 + 1];
                        byte r = row[x * 4 + 2];
                        byte a = row[x * 4 + 3];
                        int d = dstRow + x * 3;
                        if (a == 255)
                        {
                            rgb[d] = r; rgb[d + 1] = g; rgb[d + 2] = b;
                        }
                        else if (a == 0)
                        {
                            rgb[d] = bgR; rgb[d + 1] = bgG; rgb[d + 2] = bgB;
                        }
                        else
                        {
                            int inv = 255 - a;
                            rgb[d] = (byte)((r * a + bgR * inv + 127) / 255);
                            rgb[d + 1] = (byte)((g * a + bgG * inv + 127) / 255);
                            rgb[d + 2] = (byte)((b * a + bgB * inv + 127) / 255);
                        }
                    }
                }
                return new DecodedRgbImage((int)w, (int)h, rgb);
            }
            finally
            {
                GdipBitmapUnlockBits(bmp, ref bd);
            }
        }
        finally
        {
            if (bmp != IntPtr.Zero) GdipDisposeImage(bmp);
            Marshal.Release(pStream);
        }
    }

    // ==================== CROSS-PLATFORM FFMPEG FALLBACK (WebP / Linux JPEG) ====================

    private static bool TryDecodeViaFfmpeg(byte[] data, byte bgR, byte bgG, byte bgB, out DecodedRgbImage image)
    {
        image = default;
        try
        {
            string tmpIn = Path.Combine(Path.GetTempPath(), $"df_dec_{Guid.NewGuid():N}.img");
            string tmpOut = Path.Combine(Path.GetTempPath(), $"df_dec_{Guid.NewGuid():N}.png");
            try
            {
                File.WriteAllBytes(tmpIn, data);
                var psi = new ProcessStartInfo("ffmpeg")
                {
                    RedirectStandardOutput = true,
                    RedirectStandardError = true,
                    UseShellExecute = false,
                    CreateNoWindow = true
                };
                psi.ArgumentList.Add("-y");
                psi.ArgumentList.Add("-v");
                psi.ArgumentList.Add("error");
                psi.ArgumentList.Add("-i");
                psi.ArgumentList.Add(tmpIn);
                psi.ArgumentList.Add("-frames:v");
                psi.ArgumentList.Add("1");
                psi.ArgumentList.Add(tmpOut);
                using var proc = Process.Start(psi);
                if (proc is null) return false;
                if (!proc.WaitForExit(10_000) || proc.ExitCode != 0 || !File.Exists(tmpOut)) return false;
                image = DecodePngManaged(File.ReadAllBytes(tmpOut), bgR, bgG, bgB);
                return image.IsValid;
            }
            finally
            {
                try { if (File.Exists(tmpIn)) File.Delete(tmpIn); } catch { }
                try { if (File.Exists(tmpOut)) File.Delete(tmpOut); } catch { }
            }
        }
        catch
        {
            return false;
        }
    }
}
