using System.Buffers.Binary;

namespace DiffusionForge.Core;

/// <summary>
/// Zero-dependency IEEE-754 floating-point conversions (F32, F16, BF16) plus GGML Q8_0
/// block quantization/dequantization and SLERP vector blending for diffusion tensor forging.
/// </summary>
public static class ScalarMath
{
    public const int Q8BlockSize = 32;
    public const int Q8BlockBytes = 34; // 2-byte F16 scale + 32 sbyte quants

    /// <summary>Returns the element byte size for unpacked scalar SafeTensors dtypes.</summary>
    public static int GetScalarByteSize(string dtype) => dtype.ToUpperInvariant() switch
    {
        "F64" => 8,
        "F32" or "I32" or "U32" => 4,
        "F16" or "BF16" or "I16" or "U16" => 2,
        "F8_E4M3" or "F8_E5M2" or "I8" or "U8" or "BOOL" => 1,
        _ => throw new NotSupportedException($"Unsupported SafeTensors dtype '{dtype}'.")
    };

    /// <summary>Converts raw bytes in F32, F16, or BF16 to managed float[] cleanly.</summary>
    public static float[] DecodeToFloat32(ReadOnlySpan<byte> rawBytes, string dtype)
    {
        string dt = dtype.ToUpperInvariant();
        if (dt == "F32")
        {
            int count = rawBytes.Length / 4;
            float[] dst = new float[count];
            for (int i = 0; i < count; i++)
            {
                dst[i] = BinaryPrimitives.ReadSingleLittleEndian(rawBytes.Slice(i * 4, 4));
            }
            return dst;
        }
        if (dt == "F16")
        {
            int count = rawBytes.Length / 2;
            float[] dst = new float[count];
            for (int i = 0; i < count; i++)
            {
                dst[i] = (float)BinaryPrimitives.ReadHalfLittleEndian(rawBytes.Slice(i * 2, 2));
            }
            return dst;
        }
        if (dt == "BF16")
        {
            int count = rawBytes.Length / 2;
            float[] dst = new float[count];
            for (int i = 0; i < count; i++)
            {
                ushort bits = BinaryPrimitives.ReadUInt16LittleEndian(rawBytes.Slice(i * 2, 2));
                uint u32 = (uint)bits << 16;
                dst[i] = BitConverter.UInt32BitsToSingle(u32);
            }
            return dst;
        }

        throw new NotSupportedException($"Cannot decode dtype '{dtype}' to Float32 math buffer.");
    }

    /// <summary>Encodes float[] into raw F32, F16, or BF16 little-endian bytes.</summary>
    public static byte[] EncodeFromFloat32(ReadOnlySpan<float> src, string targetDtype)
    {
        string dt = targetDtype.ToUpperInvariant();
        if (dt == "F32")
        {
            byte[] dst = new byte[src.Length * 4];
            for (int i = 0; i < src.Length; i++)
            {
                BinaryPrimitives.WriteSingleLittleEndian(dst.AsSpan(i * 4, 4), src[i]);
            }
            return dst;
        }
        if (dt == "F16")
        {
            byte[] dst = new byte[src.Length * 2];
            for (int i = 0; i < src.Length; i++)
            {
                BinaryPrimitives.WriteHalfLittleEndian(dst.AsSpan(i * 2, 2), (Half)src[i]);
            }
            return dst;
        }
        if (dt == "BF16")
        {
            byte[] dst = new byte[src.Length * 2];
            for (int i = 0; i < src.Length; i++)
            {
                // Round-to-nearest-even from IEEE-754 F32 to BF16
                uint bits = BitConverter.SingleToUInt32Bits(src[i]);
                uint roundingBias = 0x7FFFu + ((bits >> 16) & 1u);
                ushort bf = (ushort)((bits + roundingBias) >> 16);
                BinaryPrimitives.WriteUInt16LittleEndian(dst.AsSpan(i * 2, 2), bf);
            }
            return dst;
        }

        throw new NotSupportedException($"Cannot encode target dtype '{targetDtype}'.");
    }

    /// <summary>Quantizes float[] into GGML Q8_0 32-element blocks ([Half d | sbyte[32] qs]).</summary>
    public static byte[] QuantizeQ8_0(ReadOnlySpan<float> src)
    {
        int nBlocks = (src.Length + Q8BlockSize - 1) / Q8BlockSize;
        byte[] dst = new byte[nBlocks * Q8BlockBytes];

        for (int b = 0; b < nBlocks; b++)
        {
            int start = b * Q8BlockSize;
            int len = Math.Min(Q8BlockSize, src.Length - start);

            float amax = 0f;
            for (int j = 0; j < len; j++)
            {
                float av = MathF.Abs(src[start + j]);
                if (av > amax) amax = av;
            }

            float d = amax / 127.0f;
            float invD = d > 0f ? 1.0f / d : 0f;

            Span<byte> block = dst.AsSpan(b * Q8BlockBytes, Q8BlockBytes);
            BinaryPrimitives.WriteHalfLittleEndian(block.Slice(0, 2), (Half)d);

            for (int j = 0; j < Q8BlockSize; j++)
            {
                if (j < len && d > 0f)
                {
                    int q = Math.Clamp((int)MathF.Round(src[start + j] * invD), -127, 127);
                    block[2 + j] = unchecked((byte)(sbyte)q);
                }
                else
                {
                    block[2 + j] = 0;
                }
            }
        }

        return dst;
    }

    /// <summary>Dequantizes GGML Q8_0 byte blocks back into float[] for verification or merging.</summary>
    public static float[] DequantizeQ8_0(ReadOnlySpan<byte> rawBlocks, int elementCount)
    {
        float[] dst = new float[elementCount];
        int nBlocks = (elementCount + Q8BlockSize - 1) / Q8BlockSize;
        for (int b = 0; b < nBlocks; b++)
        {
            ReadOnlySpan<byte> block = rawBlocks.Slice(b * Q8BlockBytes, Q8BlockBytes);
            float d = (float)BinaryPrimitives.ReadHalfLittleEndian(block.Slice(0, 2));
            int start = b * Q8BlockSize;
            int len = Math.Min(Q8BlockSize, elementCount - start);
            for (int j = 0; j < len; j++)
            {
                sbyte q = unchecked((sbyte)block[2 + j]);
                dst[start + j] = d * q;
            }
        }
        return dst;
    }

    /// <summary>Blends two equal-length float vectors using Linear or Spherical Linear Interpolation (SLERP).</summary>
    public static float[] BlendVectors(ReadOnlySpan<float> a, ReadOnlySpan<float> b, double alpha, MergeMethod method)
    {
        if (a.Length != b.Length)
        {
            throw new InvalidOperationException($"Vector length mismatch ({a.Length} vs {b.Length}).");
        }

        float t = Math.Clamp((float)alpha, 0f, 1f);
        float[] result = new float[a.Length];

        if (t <= 0.000001f)
        {
            a.CopyTo(result);
            return result;
        }
        if (t >= 0.999999f)
        {
            b.CopyTo(result);
            return result;
        }

        if (method == MergeMethod.LinearWeightedSum || a.Length < 4)
        {
            float omt = 1.0f - t;
            for (int i = 0; i < a.Length; i++)
            {
                result[i] = omt * a[i] + t * b[i];
            }
            return result;
        }

        // SLERP preserving norm magnitude interpolation for smooth weight blending
        double dot = 0.0, normASq = 0.0, normBSq = 0.0;
        for (int i = 0; i < a.Length; i++)
        {
            double va = a[i];
            double vb = b[i];
            dot += va * vb;
            normASq += va * va;
            normBSq += vb * vb;
        }

        double normA = Math.Sqrt(normASq);
        double normB = Math.Sqrt(normBSq);
        if (normA < 1e-8 || normB < 1e-8)
        {
            float omt = 1.0f - t;
            for (int i = 0; i < a.Length; i++) result[i] = omt * a[i] + t * b[i];
            return result;
        }

        double cosOmega = Math.Clamp(dot / (normA * normB), -1.0, 1.0);
        if (Math.Abs(cosOmega) > 0.9995)
        {
            float omt = 1.0f - t;
            for (int i = 0; i < a.Length; i++) result[i] = omt * a[i] + t * b[i];
            return result;
        }

        double omega = Math.Acos(cosOmega);
        double sinOmega = Math.Sin(omega);
        double targetNorm = (1.0 - t) * normA + t * normB;
        double scaleA = Math.Sin((1.0 - t) * omega) / sinOmega * (targetNorm / normA);
        double scaleB = Math.Sin(t * omega) / sinOmega * (targetNorm / normB);

        for (int i = 0; i < a.Length; i++)
        {
            result[i] = (float)(scaleA * a[i] + scaleB * b[i]);
        }

        return result;
    }
}
