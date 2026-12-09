// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-DiffusionForge-Commercial

using System.Buffers;
using System.Buffers.Binary;
using System.Numerics;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace DiffusionForge.Core;

/// <summary>Trainable FP32 parameter tensor with gradient, AdamW moments, and optional EMA shadow copy.</summary>
public sealed class NativeParam
{
    public string Name { get; }
    public long[] Shape { get; }
    public float[] Data { get; }
    public float[] Grad { get; }
    public float[] M { get; }
    public float[] V { get; }
    public float[]? Ema { get; set; }
    public bool DecayWeight { get; }

    public NativeParam(string name, long[] shape, float[] data, bool decayWeight = true, bool allocateOptimizerState = true)
    {
        Name = name;
        Shape = shape;
        Data = data;
        Grad = allocateOptimizerState ? new float[data.Length] : [];
        M = allocateOptimizerState ? new float[data.Length] : [];
        V = allocateOptimizerState ? new float[data.Length] : [];
        DecayWeight = decayWeight;
    }

    public NativeParam AsEmaReadOnlyView() =>
        Ema is not null ? new NativeParam(Name, Shape, Ema, DecayWeight, allocateOptimizerState: false) : this;

    public void ZeroGrad() => Array.Clear(Grad, 0, Grad.Length);

    public void InitEma()
    {
        Ema = new float[Data.Length];
        Buffer.BlockCopy(Data, 0, Ema, 0, Data.Length * sizeof(float));
    }

    public void UpdateEma(float decay)
    {
        if (Ema is null) return;
        float inv = 1f - decay;
        int len = Data.Length;
        int i = 0;
        int vc = Vector<float>.Count;
        if (len >= vc)
        {
            var vd = new Vector<float>(decay);
            var vi = new Vector<float>(inv);
            for (; i <= len - vc; i += vc)
            {
                var e = new Vector<float>(Ema, i);
                var d = new Vector<float>(Data, i);
                (e * vd + d * vi).CopyTo(Ema, i);
            }
        }
        for (; i < len; i++) Ema[i] = Ema[i] * decay + Data[i] * inv;
    }
}

/// <summary>
/// 100% Zero-NuGet .NET 10 AVX2/FMA SIMD autograd math, neural layer forward/backward kernels,
/// multi-scale structural + BT.601 chroma losses, procedural calibration generators, color scopes,
/// AdamW optimizer, and SafeTensors persistence for pure-C# Clean-Room diffusion training.
/// </summary>
public static unsafe partial class NativeAutogradMath
{
    // ==================== AVX2 / FMA MULTI-THREADED SGEMM ====================

    /// <summary>C[M,N] += A[M,K] @ B[K,N] (row-major). Dispatches to Native GPU (cuBLAS/Vulkan) when available, else AVX2/FMA 4x16 register-blocked CPU.</summary>
    public static void SgemmNN(float[] a, float[] b, float[] c, int m, int n, int k, bool zeroC = true)
    {
        if (m == 0 || n == 0 || k == 0) { if (zeroC) Array.Clear(c, 0, m * n); return; }
        if (NativeGpuCompute.TrySgemm(0, a, b, c, m, n, k, zeroC)) return;
        if (zeroC) Array.Clear(c, 0, m * n);

        bool useAvx = Avx2.IsSupported && Fma.IsSupported;
        int tileM = m >= 32 ? 4 : 1;

        void ComputeRowBlock(int r0, int rEnd)
        {
            fixed (float* pA = a)
            fixed (float* pB = b)
            fixed (float* pC = c)
            {
                if (useAvx)
                {
                    const int kTile = 64; // Keeps 8 YMM accumulators in registers with zero inner-loop stores while keeping B hot in L2/L3
                    int r = r0;
                    for (; r + 3 < rEnd; r += 4)
                    {
                        float* a0 = pA + (r + 0) * k;
                        float* a1 = pA + (r + 1) * k;
                        float* a2 = pA + (r + 2) * k;
                        float* a3 = pA + (r + 3) * k;
                        float* c0 = pC + (r + 0) * n;
                        float* c1 = pC + (r + 1) * n;
                        float* c2 = pC + (r + 2) * n;
                        float* c3 = pC + (r + 3) * n;

                        for (int p0 = 0; p0 < k; p0 += kTile)
                        {
                            int pEnd = Math.Min(k, p0 + kTile);
                            int j = 0;
                            for (; j + 16 <= n; j += 16)
                            {
                                var acc00 = Avx.LoadVector256(c0 + j);
                                var acc01 = Avx.LoadVector256(c0 + j + 8);
                                var acc10 = Avx.LoadVector256(c1 + j);
                                var acc11 = Avx.LoadVector256(c1 + j + 8);
                                var acc20 = Avx.LoadVector256(c2 + j);
                                var acc21 = Avx.LoadVector256(c2 + j + 8);
                                var acc30 = Avx.LoadVector256(c3 + j);
                                var acc31 = Avx.LoadVector256(c3 + j + 8);

                                float* bPtr = pB + p0 * n + j;
                                for (int p = p0; p < pEnd; p++, bPtr += n)
                                {
                                    var b0 = Avx.LoadVector256(bPtr);
                                    var b1 = Avx.LoadVector256(bPtr + 8);

                                    var va0 = Vector256.Create(a0[p]);
                                    acc00 = Fma.MultiplyAdd(va0, b0, acc00);
                                    acc01 = Fma.MultiplyAdd(va0, b1, acc01);

                                    var va1 = Vector256.Create(a1[p]);
                                    acc10 = Fma.MultiplyAdd(va1, b0, acc10);
                                    acc11 = Fma.MultiplyAdd(va1, b1, acc11);

                                    var va2 = Vector256.Create(a2[p]);
                                    acc20 = Fma.MultiplyAdd(va2, b0, acc20);
                                    acc21 = Fma.MultiplyAdd(va2, b1, acc21);

                                    var va3 = Vector256.Create(a3[p]);
                                    acc30 = Fma.MultiplyAdd(va3, b0, acc30);
                                    acc31 = Fma.MultiplyAdd(va3, b1, acc31);
                                }

                                Avx.Store(c0 + j, acc00); Avx.Store(c0 + j + 8, acc01);
                                Avx.Store(c1 + j, acc10); Avx.Store(c1 + j + 8, acc11);
                                Avx.Store(c2 + j, acc20); Avx.Store(c2 + j + 8, acc21);
                                Avx.Store(c3 + j, acc30); Avx.Store(c3 + j + 8, acc31);
                            }
                            for (; j + 8 <= n; j += 8)
                            {
                                var acc0 = Avx.LoadVector256(c0 + j);
                                var acc1 = Avx.LoadVector256(c1 + j);
                                var acc2 = Avx.LoadVector256(c2 + j);
                                var acc3 = Avx.LoadVector256(c3 + j);
                                float* bPtr = pB + p0 * n + j;
                                for (int p = p0; p < pEnd; p++, bPtr += n)
                                {
                                    var bv = Avx.LoadVector256(bPtr);
                                    acc0 = Fma.MultiplyAdd(Vector256.Create(a0[p]), bv, acc0);
                                    acc1 = Fma.MultiplyAdd(Vector256.Create(a1[p]), bv, acc1);
                                    acc2 = Fma.MultiplyAdd(Vector256.Create(a2[p]), bv, acc2);
                                    acc3 = Fma.MultiplyAdd(Vector256.Create(a3[p]), bv, acc3);
                                }
                                Avx.Store(c0 + j, acc0); Avx.Store(c1 + j, acc1);
                                Avx.Store(c2 + j, acc2); Avx.Store(c3 + j, acc3);
                            }
                            for (; j < n; j++)
                            {
                                float s0 = c0[j], s1 = c1[j], s2 = c2[j], s3 = c3[j];
                                float* bPtr = pB + p0 * n + j;
                                for (int p = p0; p < pEnd; p++, bPtr += n)
                                {
                                    float bv = *bPtr;
                                    s0 += a0[p] * bv; s1 += a1[p] * bv; s2 += a2[p] * bv; s3 += a3[p] * bv;
                                }
                                c0[j] = s0; c1[j] = s1; c2[j] = s2; c3[j] = s3;
                            }
                        }
                    }

                    for (; r < rEnd; r++)
                    {
                        float* aRow = pA + r * k;
                        float* cRow = pC + r * n;
                        int j = 0;
                        for (; j + 8 <= n; j += 8)
                        {
                            var acc = Avx.LoadVector256(cRow + j);
                            float* bPtr = pB + j;
                            for (int p = 0; p < k; p++, bPtr += n)
                                acc = Fma.MultiplyAdd(Vector256.Create(aRow[p]), Avx.LoadVector256(bPtr), acc);
                            Avx.Store(cRow + j, acc);
                        }
                        for (; j < n; j++)
                        {
                            float s = cRow[j];
                            float* bPtr = pB + j;
                            for (int p = 0; p < k; p++, bPtr += n) s += aRow[p] * (*bPtr);
                            cRow[j] = s;
                        }
                    }
                }
                else
                {
                    int vc = Vector<float>.Count;
                    for (int r = r0; r < rEnd; r++)
                    {
                        float* aRow = pA + r * k;
                        float* cRow = pC + r * n;
                        for (int p = 0; p < k; p++)
                        {
                            float av = aRow[p];
                            if (av == 0f) continue;
                            float* bRow = pB + p * n;
                            var va = new Vector<float>(av);
                            int j = 0;
                            for (; j <= n - vc; j += vc)
                            {
                                var cv = new Vector<float>(new ReadOnlySpan<float>(cRow + j, vc));
                                var bv = new Vector<float>(new ReadOnlySpan<float>(bRow + j, vc));
                                (cv + va * bv).CopyTo(new Span<float>(cRow + j, vc));
                            }
                            for (; j < n; j++) cRow[j] += av * bRow[j];
                        }
                    }
                }
            }
        }

        long ops = (long)m * n * k;
        if (ops < 131072 || m < 4)
        {
            ComputeRowBlock(0, m);
        }
        else
        {
            int workers = Math.Min(m / Math.Max(1, tileM), Math.Max(1, Environment.ProcessorCount));
            int rowsPerChunk = Math.Max(tileM, ((m + workers - 1) / workers + tileM - 1) / tileM * tileM);
            int numChunks = (m + rowsPerChunk - 1) / rowsPerChunk;
            Parallel.For(0, numChunks, chunk =>
            {
                int r0 = chunk * rowsPerChunk;
                int rEnd = Math.Min(m, r0 + rowsPerChunk);
                ComputeRowBlock(r0, rEnd);
            });
        }
    }

    /// <summary>C[M,N] += A[M,K] @ B[N,K]^T (row-major). Dispatches to Native GPU when available, else AVX2 dot products.</summary>
    public static void SgemmNT(float[] a, float[] b, float[] c, int m, int n, int k, bool zeroC = true)
    {
        if (m == 0 || n == 0 || k == 0) { if (zeroC) Array.Clear(c, 0, m * n); return; }
        if (NativeGpuCompute.TrySgemm(1, a, b, c, m, n, k, zeroC)) return;
        if (zeroC) Array.Clear(c, 0, m * n);

        bool useAvx = Avx2.IsSupported && Fma.IsSupported;

        void ComputeRowBlock(int r0, int rEnd)
        {
            fixed (float* pA = a)
            fixed (float* pB = b)
            fixed (float* pC = c)
            {
                for (int r = r0; r < rEnd; r++)
                {
                    float* aRow = pA + r * k;
                    float* cRow = pC + r * n;
                    if (useAvx)
                    {
                        int j = 0;
                        for (; j + 3 < n; j += 4)
                        {
                            float* b0 = pB + (j + 0) * k;
                            float* b1 = pB + (j + 1) * k;
                            float* b2 = pB + (j + 2) * k;
                            float* b3 = pB + (j + 3) * k;
                            var s0 = Vector256<float>.Zero;
                            var s1 = Vector256<float>.Zero;
                            var s2 = Vector256<float>.Zero;
                            var s3 = Vector256<float>.Zero;
                            int p = 0;
                            for (; p + 8 <= k; p += 8)
                            {
                                var av = Avx.LoadVector256(aRow + p);
                                s0 = Fma.MultiplyAdd(av, Avx.LoadVector256(b0 + p), s0);
                                s1 = Fma.MultiplyAdd(av, Avx.LoadVector256(b1 + p), s1);
                                s2 = Fma.MultiplyAdd(av, Avx.LoadVector256(b2 + p), s2);
                                s3 = Fma.MultiplyAdd(av, Avx.LoadVector256(b3 + p), s3);
                            }
                            float r0s = Vector256.Sum(s0), r1s = Vector256.Sum(s1), r2s = Vector256.Sum(s2), r3s = Vector256.Sum(s3);
                            for (; p < k; p++)
                            {
                                float av = aRow[p];
                                r0s += av * b0[p]; r1s += av * b1[p]; r2s += av * b2[p]; r3s += av * b3[p];
                            }
                            cRow[j + 0] += r0s; cRow[j + 1] += r1s; cRow[j + 2] += r2s; cRow[j + 3] += r3s;
                        }
                        for (; j < n; j++)
                        {
                            float* bRow = pB + j * k;
                            var acc = Vector256<float>.Zero;
                            int p = 0;
                            for (; p + 8 <= k; p += 8) acc = Fma.MultiplyAdd(Avx.LoadVector256(aRow + p), Avx.LoadVector256(bRow + p), acc);
                            float sum = Vector256.Sum(acc);
                            for (; p < k; p++) sum += aRow[p] * bRow[p];
                            cRow[j] += sum;
                        }
                    }
                    else
                    {
                        for (int j = 0; j < n; j++)
                            cRow[j] += DotSpan(a.AsSpan(r * k, k), b.AsSpan(j * k, k));
                    }
                }
            }
        }

        long ops = (long)m * n * k;
        if (ops < 131072 || m < 2)
        {
            ComputeRowBlock(0, m);
        }
        else
        {
            int workers = Math.Min(m, Math.Max(1, Environment.ProcessorCount));
            int chunkSize = Math.Max(1, (m + workers - 1) / workers);
            int numChunks = (m + chunkSize - 1) / chunkSize;
            Parallel.For(0, numChunks, chunk =>
            {
                int r0 = chunk * chunkSize;
                ComputeRowBlock(r0, Math.Min(m, r0 + chunkSize));
            });
        }
    }

    /// <summary>C[M,N] += A[K,M]^T @ B[K,N]. Dispatches to Native GPU when available, else transposed fast SgemmNN.</summary>
    public static void SgemmTN(float[] a, float[] b, float[] c, int m, int n, int k, bool zeroC = true)
    {
        if (m == 0 || n == 0 || k == 0) { if (zeroC) Array.Clear(c, 0, m * n); return; }
        if (NativeGpuCompute.TrySgemm(2, a, b, c, m, n, k, zeroC)) return;
        if (zeroC) Array.Clear(c, 0, m * n);
        float[] aT = ArrayPool<float>.Shared.Rent(m * k);
        try
        {
            Transpose2D(a, aT, k, m);
            SgemmNN(aT, b, c, m, n, k, zeroC: false);
        }
        finally
        {
            ArrayPool<float>.Shared.Return(aT);
        }
    }

    public static void Transpose2D(float[] src, float[] dst, int rows, int cols)
    {
        const int blk = 32;
        if ((long)rows * cols >= 65536)
        {
            int rowBlocks = (rows + blk - 1) / blk;
            Parallel.For(0, rowBlocks, rb =>
            {
                int r0 = rb * blk, r1 = Math.Min(rows, r0 + blk);
                for (int c0 = 0; c0 < cols; c0 += blk)
                {
                    int c1 = Math.Min(cols, c0 + blk);
                    for (int r = r0; r < r1; r++)
                        for (int c = c0; c < c1; c++)
                            dst[c * rows + r] = src[r * cols + c];
                }
            });
        }
        else
        {
            for (int r = 0; r < rows; r++)
                for (int c = 0; c < cols; c++)
                    dst[c * rows + r] = src[r * cols + c];
        }
    }

    public static float DotSpan(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        int len = a.Length, vc = Vector<float>.Count, i = 0;
        var acc = Vector<float>.Zero;
        for (; i <= len - vc; i += vc) acc += new Vector<float>(a.Slice(i, vc)) * new Vector<float>(b.Slice(i, vc));
        float sum = Vector.Sum(acc);
        for (; i < len; i++) sum += a[i] * b[i];
        return sum;
    }

    public static void AddInPlace(float[] dst, float[] src, int len = -1)
    {
        if (len < 0) len = dst.Length;
        int vc = Vector<float>.Count, i = 0;
        for (; i <= len - vc; i += vc) (new Vector<float>(dst, i) + new Vector<float>(src, i)).CopyTo(dst, i);
        for (; i < len; i++) dst[i] += src[i];
    }

    public static void AxpyInPlace(Span<float> dst, ReadOnlySpan<float> src, float scale)
    {
        int len = dst.Length, vc = Vector<float>.Count, i = 0;
        var vs = new Vector<float>(scale);
        for (; i <= len - vc; i += vc)
        {
            var vd = new Vector<float>(dst.Slice(i, vc));
            var vx = new Vector<float>(src.Slice(i, vc));
            (vd + vx * vs).CopyTo(dst.Slice(i, vc));
        }
        for (; i < len; i++) dst[i] += scale * src[i];
    }

    // ==================== CONV2D FORWARD / BACKWARD (STRIDE 1 & 2, KERNEL 1 & 3) ====================

    public static void Im2Col(float[] x, int inCh, int h, int w, int kernel, int stride, int pad, float[] col)
    {
        int oh = (h + 2 * pad - kernel) / stride + 1;
        int ow = (w + 2 * pad - kernel) / stride + 1;
        int ohw = oh * ow;
        int kk = kernel * kernel;
        int colRows = inCh * kk;

        if (kernel == 1 && stride == 1 && pad == 0)
        {
            Buffer.BlockCopy(x, 0, col, 0, inCh * ohw * sizeof(float));
            return;
        }

        Array.Clear(col, 0, colRows * ohw);
        Parallel.For(0, inCh, ic =>
        {
            int xBase = ic * h * w;
            for (int ky = 0; ky < kernel; ky++)
            {
                for (int kx = 0; kx < kernel; kx++)
                {
                    int colRow = (ic * kk + ky * kernel + kx) * ohw;
                    for (int oy = 0; oy < oh; oy++)
                    {
                        int iy = oy * stride + ky - pad;
                        if ((uint)iy >= (uint)h) continue;
                        int xRow = xBase + iy * w;
                        int dstRow = colRow + oy * ow;
                        for (int ox = 0; ox < ow; ox++)
                        {
                            int ix = ox * stride + kx - pad;
                            if ((uint)ix < (uint)w)
                                col[dstRow + ox] = x[xRow + ix];
                        }
                    }
                }
            }
        });
    }

    public static void Col2Im(float[] dCol, int inCh, int h, int w, int kernel, int stride, int pad, float[] dX)
    {
        Array.Clear(dX, 0, inCh * h * w);
        int oh = (h + 2 * pad - kernel) / stride + 1;
        int ow = (w + 2 * pad - kernel) / stride + 1;
        int ohw = oh * ow;
        int kk = kernel * kernel;

        if (kernel == 1 && stride == 1 && pad == 0)
        {
            Buffer.BlockCopy(dCol, 0, dX, 0, inCh * ohw * sizeof(float));
            return;
        }

        Parallel.For(0, inCh, ic =>
        {
            int xBase = ic * h * w;
            for (int ky = 0; ky < kernel; ky++)
            {
                for (int kx = 0; kx < kernel; kx++)
                {
                    int colRow = (ic * kk + ky * kernel + kx) * ohw;
                    for (int oy = 0; oy < oh; oy++)
                    {
                        int iy = oy * stride + ky - pad;
                        if ((uint)iy >= (uint)h) continue;
                        int xRow = xBase + iy * w;
                        int srcRow = colRow + oy * ow;
                        for (int ox = 0; ox < ow; ox++)
                        {
                            int ix = ox * stride + kx - pad;
                            if ((uint)ix < (uint)w)
                                dX[xRow + ix] += dCol[srcRow + ox];
                        }
                    }
                }
            }
        });
    }

    /// <summary>Conv2d forward on single sample [inCh, H, W] -> [outCh, OH, OW]. Returns y and col [inCh*k*k, OH*OW] for backward.</summary>
    public static float[] Conv2dForward(
        float[] x, int inCh, int h, int w,
        NativeParam weight, NativeParam bias,
        int outCh, int kernel, int stride, int pad,
        out int oh, out int ow)
    {
        oh = (h + 2 * pad - kernel) / stride + 1;
        ow = (w + 2 * pad - kernel) / stride + 1;
        int ohw = oh * ow;
        int kDim = inCh * kernel * kernel;
        float[] y = new float[outCh * ohw];

        if (kernel == 1 && stride == 1 && pad == 0)
        {
            SgemmNN(weight.Data, x, y, outCh, ohw, inCh, zeroC: true);
        }
        else
        {
            float[] col = ArrayPool<float>.Shared.Rent(kDim * ohw);
            try
            {
                Im2Col(x, inCh, h, w, kernel, stride, pad, col);
                SgemmNN(weight.Data, col, y, outCh, ohw, kDim, zeroC: true);
            }
            finally
            {
                ArrayPool<float>.Shared.Return(col);
            }
        }

        // Add bias per output channel
        for (int oc = 0; oc < outCh; oc++)
        {
            float b = bias.Data[oc];
            int off = oc * ohw;
            var vb = new Vector<float>(b);
            int vc = Vector<float>.Count, i = 0;
            for (; i <= ohw - vc; i += vc) (new Vector<float>(y, off + i) + vb).CopyTo(y, off + i);
            for (; i < ohw; i++) y[off + i] += b;
        }
        return y;
    }

    /// <summary>Conv2d backward on single sample: accumulates weight.Grad and bias.Grad, returns dX [inCh, H, W].</summary>
    public static float[] Conv2dBackward(
        float[] x, float[] dY, int inCh, int h, int w,
        NativeParam weight, NativeParam bias,
        int outCh, int kernel, int stride, int pad)
    {
        int oh = (h + 2 * pad - kernel) / stride + 1;
        int ow = (w + 2 * pad - kernel) / stride + 1;
        int ohw = oh * ow;
        int kDim = inCh * kernel * kernel;

        // dB[oc] += sum(dY[oc, :])
        for (int oc = 0; oc < outCh; oc++)
        {
            int off = oc * ohw;
            float sum = 0f;
            int vc = Vector<float>.Count, i = 0;
            var acc = Vector<float>.Zero;
            for (; i <= ohw - vc; i += vc) acc += new Vector<float>(dY, off + i);
            sum = Vector.Sum(acc);
            for (; i < ohw; i++) sum += dY[off + i];
            bias.Grad[oc] += sum;
        }

        float[] dX = new float[inCh * h * w];
        if (kernel == 1 && stride == 1 && pad == 0)
        {
            // dW[outCh, inCh] += dY[outCh, hw] @ x[inCh, hw]^T
            SgemmNT(dY, x, weight.Grad, outCh, inCh, ohw, zeroC: false);
            // dX[inCh, hw] = W[outCh, inCh]^T @ dY[outCh, hw]
            SgemmTN(weight.Data, dY, dX, inCh, ohw, outCh, zeroC: true);
            return dX;
        }

        float[] col = ArrayPool<float>.Shared.Rent(kDim * ohw);
        float[] dCol = ArrayPool<float>.Shared.Rent(kDim * ohw);
        try
        {
            Im2Col(x, inCh, h, w, kernel, stride, pad, col);
            // dW[outCh, kDim] += dY[outCh, ohw] @ col[kDim, ohw]^T
            SgemmNT(dY, col, weight.Grad, outCh, kDim, ohw, zeroC: false);
            // dCol[kDim, ohw] = W[outCh, kDim]^T @ dY[outCh, ohw]
            SgemmTN(weight.Data, dY, dCol, kDim, ohw, outCh, zeroC: true);
            Col2Im(dCol, inCh, h, w, kernel, stride, pad, dX);
        }
        finally
        {
            ArrayPool<float>.Shared.Return(col);
            ArrayPool<float>.Shared.Return(dCol);
        }
        return dX;
    }

    // ==================== GROUPNORM / SILU / GELU / UPSAMPLE ====================

    public static int ResolveGroups(int ch)
    {
        int g = 32;
        while (g > 1 && ch % g != 0) g /= 2;
        return g;
    }

    public static float[] GroupNormForward(float[] x, int ch, int h, int w, NativeParam gamma, NativeParam beta, out float[] meanOut, out float[] invStdOut)
    {
        int groups = ResolveGroups(ch);
        int cPerG = ch / groups;
        int hw = h * w;
        int groupElems = cPerG * hw;
        float[] y = new float[x.Length];
        float[] means = new float[groups];
        float[] invStds = new float[groups];

        Parallel.For(0, groups, g =>
        {
            int cStart = g * cPerG;
            double m = 0.0;
            for (int c = 0; c < cPerG; c++)
            {
                int off = (cStart + c) * hw;
                for (int i = 0; i < hw; i++) m += x[off + i];
            }
            m /= groupElems;
            double v = 0.0;
            for (int c = 0; c < cPerG; c++)
            {
                int off = (cStart + c) * hw;
                for (int i = 0; i < hw; i++) { double d = x[off + i] - m; v += d * d; }
            }
            float mf = (float)m;
            float inv = (float)(1.0 / Math.Sqrt(v / groupElems + 1e-6));
            means[g] = mf;
            invStds[g] = inv;

            for (int c = 0; c < cPerG; c++)
            {
                int ci = cStart + c;
                float gam = gamma.Data[ci], bet = beta.Data[ci];
                int off = ci * hw;
                for (int i = 0; i < hw; i++) y[off + i] = ((x[off + i] - mf) * inv) * gam + bet;
            }
        });

        meanOut = means;
        invStdOut = invStds;
        return y;
    }

    public static float[] GroupNormBackward(float[] x, float[] dY, int ch, int h, int w, NativeParam gamma, NativeParam beta, float[] means, float[] invStds)
    {
        int groups = ResolveGroups(ch);
        int cPerG = ch / groups;
        int hw = h * w;
        int groupElems = cPerG * hw;
        float[] dX = new float[x.Length];

        Parallel.For(0, groups, g =>
        {
            int cStart = g * cPerG;
            float mf = means[g];
            float inv = invStds[g];

            double sumDyHat = 0.0;
            double sumDyHatXhat = 0.0;
            for (int c = 0; c < cPerG; c++)
            {
                int ci = cStart + c;
                float gam = gamma.Data[ci];
                int off = ci * hw;
                double dGam = 0.0, dBet = 0.0;
                for (int i = 0; i < hw; i++)
                {
                    float xHat = (x[off + i] - mf) * inv;
                    float dy = dY[off + i];
                    dBet += dy;
                    dGam += dy * xHat;
                    float dyHat = dy * gam;
                    sumDyHat += dyHat;
                    sumDyHatXhat += dyHat * xHat;
                }
                gamma.Grad[ci] += (float)dGam;
                beta.Grad[ci] += (float)dBet;
            }

            float c1 = (float)(sumDyHat / groupElems);
            float c2 = (float)(sumDyHatXhat / groupElems);
            for (int c = 0; c < cPerG; c++)
            {
                int ci = cStart + c;
                float gam = gamma.Data[ci];
                int off = ci * hw;
                for (int i = 0; i < hw; i++)
                {
                    float xHat = (x[off + i] - mf) * inv;
                    dX[off + i] = inv * (dY[off + i] * gam - c1 - xHat * c2);
                }
            }
        });

        return dX;
    }

    public static float[] SiluForward(float[] x)
    {
        float[] y = new float[x.Length];
        for (int i = 0; i < x.Length; i++)
        {
            float v = x[i];
            y[i] = v / (1f + MathF.Exp(-v));
        }
        return y;
    }

    public static float[] SiluBackward(float[] x, float[] dY)
    {
        float[] dX = new float[x.Length];
        for (int i = 0; i < x.Length; i++)
        {
            float v = x[i];
            float sig = 1f / (1f + MathF.Exp(-v));
            dX[i] = dY[i] * sig * (1f + v * (1f - sig));
        }
        return dX;
    }

    public static float[] LeakyReluForward(float[] x, float negSlope = 0.2f)
    {
        float[] y = new float[x.Length];
        for (int i = 0; i < x.Length; i++) y[i] = x[i] >= 0f ? x[i] : x[i] * negSlope;
        return y;
    }

    public static float[] LeakyReluBackward(float[] x, float[] dY, float negSlope = 0.2f)
    {
        float[] dX = new float[x.Length];
        for (int i = 0; i < x.Length; i++) dX[i] = x[i] >= 0f ? dY[i] : dY[i] * negSlope;
        return dX;
    }

    /// <summary>
    /// SD3 / FLUX resolution-dependent Rectified Flow timestep shift:
    /// shifts noise schedules higher at 512px/1024px so high-res training preserves global body/pose coherence.
    /// At &lt;=256 DiT tokens (128px/256px), alpha = 1.0 (exact identity).
    /// </summary>
    public static float ApplyResolutionTimestepShift(float t, int numTokens)
    {
        float alpha = Math.Clamp(MathF.Sqrt(MathF.Max(256f, numTokens) / 256f), 1.0f, 4.0f);
        if (alpha <= 1.001f) return t;
        return (alpha * t) / (1.0f + (alpha - 1.0f) * t);
    }

    public static float[] GeluForward(float[] x)
    {
        const float invSqrt2 = 0.7071067811865475f;
        float[] y = new float[x.Length];
        for (int i = 0; i < x.Length; i++)
        {
            float v = x[i];
            y[i] = 0.5f * v * (1f + ErfApprox(v * invSqrt2));
        }
        return y;
    }

    public static float[] GeluBackward(float[] x, float[] dY)
    {
        const float invSqrt2 = 0.7071067811865475f;
        const float invSqrt2Pi = 0.3989422804014327f;
        float[] dX = new float[x.Length];
        for (int i = 0; i < x.Length; i++)
        {
            float v = x[i];
            float cdf = 0.5f * (1f + ErfApprox(v * invSqrt2));
            float pdf = invSqrt2Pi * MathF.Exp(-0.5f * v * v);
            dX[i] = dY[i] * (cdf + v * pdf);
        }
        return dX;
    }

    private static float ErfApprox(float x)
    {
        float sign = x < 0 ? -1f : 1f;
        x = MathF.Abs(x);
        float t = 1.0f / (1.0f + 0.3275911f * x);
        float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * MathF.Exp(-x * x));
        return sign * y;
    }

    public static float[] UpsampleNearest2xForward(float[] x, int ch, int h, int w)
    {
        int nh = h * 2, nw = w * 2;
        float[] y = new float[ch * nh * nw];
        for (int c = 0; c < ch; c++)
        {
            int srcC = c * h * w, dstC = c * nh * nw;
            for (int oy = 0; oy < nh; oy++)
            {
                int iy = oy >> 1;
                for (int ox = 0; ox < nw; ox++) y[dstC + oy * nw + ox] = x[srcC + iy * w + (ox >> 1)];
            }
        }
        return y;
    }

    public static float[] UpsampleNearest2xBackward(float[] dY, int ch, int h, int w)
    {
        int nh = h * 2, nw = w * 2;
        float[] dX = new float[ch * h * w];
        for (int c = 0; c < ch; c++)
        {
            int srcC = c * nh * nw, dstC = c * h * w;
            for (int iy = 0; iy < h; iy++)
            {
                int oy0 = (iy * 2) * nw, oy1 = (iy * 2 + 1) * nw;
                for (int ix = 0; ix < w; ix++)
                {
                    int ox0 = ix * 2;
                    dX[dstC + iy * w + ix] = dY[srcC + oy0 + ox0] + dY[srcC + oy0 + ox0 + 1] + dY[srcC + oy1 + ox0] + dY[srcC + oy1 + ox0 + 1];
                }
            }
        }
        return dX;
    }

    // ==================== LINEAR / LAYERNORM / RMSNORM / ROPE / ATTENTION ====================

    public static float[] LinearForward(float[] x, int rows, int inDim, NativeParam weight, NativeParam? bias, int outDim)
    {
        float[] y = new float[rows * outDim];
        SgemmNT(x, weight.Data, y, rows, outDim, inDim, zeroC: true);
        if (bias is not null)
        {
            for (int r = 0; r < rows; r++)
                AddInPlace(y.AsSpan(r * outDim, outDim), bias.Data);
        }
        return y;
    }

    private static void AddInPlace(Span<float> dst, ReadOnlySpan<float> src)
    {
        int len = dst.Length, vc = Vector<float>.Count, i = 0;
        for (; i <= len - vc; i += vc)
            (new Vector<float>(dst.Slice(i, vc)) + new Vector<float>(src.Slice(i, vc))).CopyTo(dst.Slice(i, vc));
        for (; i < len; i++) dst[i] += src[i];
    }

    public static float[] LinearBackward(float[] x, float[] dY, int rows, int inDim, NativeParam weight, NativeParam? bias, int outDim)
    {
        if (bias is not null)
        {
            for (int r = 0; r < rows; r++)
                AddInPlace(bias.Grad.AsSpan(0, outDim), dY.AsSpan(r * outDim, outDim));
        }
        // dW[outDim, inDim] += dY[rows, outDim]^T @ x[rows, inDim]
        SgemmTN(dY, x, weight.Grad, outDim, inDim, rows, zeroC: false);
        // dX[rows, inDim] = dY[rows, outDim] @ W[outDim, inDim]
        float[] dX = new float[rows * inDim];
        SgemmNN(dY, weight.Data, dX, rows, inDim, outDim, zeroC: true);
        return dX;
    }

    public static float[] LayerNormForward(float[] x, int rows, int d, NativeParam? gamma, NativeParam? beta, float eps, out float[] means, out float[] invStds)
    {
        float[] y = new float[rows * d];
        means = new float[rows];
        invStds = new float[rows];
        for (int r = 0; r < rows; r++)
        {
            int off = r * d;
            double m = 0.0;
            for (int j = 0; j < d; j++) m += x[off + j];
            m /= d;
            double v = 0.0;
            for (int j = 0; j < d; j++) { double df = x[off + j] - m; v += df * df; }
            float mf = (float)m;
            float inv = (float)(1.0 / Math.Sqrt(v / d + eps));
            means[r] = mf;
            invStds[r] = inv;
            if (gamma is not null && beta is not null)
                for (int j = 0; j < d; j++) y[off + j] = ((x[off + j] - mf) * inv) * gamma.Data[j] + beta.Data[j];
            else
                for (int j = 0; j < d; j++) y[off + j] = (x[off + j] - mf) * inv;
        }
        return y;
    }

    public static float[] LayerNormBackward(float[] x, float[] dY, int rows, int d, NativeParam? gamma, NativeParam? beta, float[] means, float[] invStds)
    {
        float[] dX = new float[rows * d];
        for (int r = 0; r < rows; r++)
        {
            int off = r * d;
            float mf = means[r], inv = invStds[r];
            double s1 = 0.0, s2 = 0.0;
            for (int j = 0; j < d; j++)
            {
                float xh = (x[off + j] - mf) * inv;
                float dy = dY[off + j];
                if (gamma is not null && beta is not null)
                {
                    gamma.Grad[j] += dy * xh;
                    beta.Grad[j] += dy;
                    dy *= gamma.Data[j];
                }
                s1 += dy;
                s2 += dy * xh;
            }
            float c1 = (float)(s1 / d), c2 = (float)(s2 / d);
            for (int j = 0; j < d; j++)
            {
                float xh = (x[off + j] - mf) * inv;
                float dy = gamma is not null ? dY[off + j] * gamma.Data[j] : dY[off + j];
                dX[off + j] = inv * (dy - c1 - xh * c2);
            }
        }
        return dX;
    }

    public static (float[] Cos, float[] Sin) Build2dRope(int gh, int gw, int hd, float theta)
    {
        int half = hd / 2;
        int quarter = half / 2;
        float[] freqs = new float[quarter];
        for (int i = 0; i < quarter; i++) freqs[i] = 1.0f / MathF.Pow(theta, (2.0f * i) / half);
        int n = gh * gw;
        float[] cos = new float[n * half];
        float[] sin = new float[n * half];
        for (int y = 0; y < gh; y++)
            for (int x = 0; x < gw; x++)
            {
                int off = (y * gw + x) * half;
                for (int i = 0; i < quarter; i++)
                {
                    cos[off + i] = MathF.Cos(y * freqs[i]);
                    sin[off + i] = MathF.Sin(y * freqs[i]);
                    cos[off + quarter + i] = MathF.Cos(x * freqs[i]);
                    sin[off + quarter + i] = MathF.Sin(x * freqs[i]);
                }
            }
        return (cos, sin);
    }

    public static float[] HeadRmsNormForward(float[] x, int nTok, int numHeads, int hd, NativeParam normW, float[]? cos, float[]? sin, out float[] invRms)
    {
        int d = numHeads * hd;
        int half = hd / 2;
        float[] y = new float[x.Length];
        invRms = new float[nTok * numHeads];
        for (int t = 0; t < nTok; t++)
        {
            int rOff = t * half;
            for (int h = 0; h < numHeads; h++)
            {
                int off = t * d + h * hd;
                double sq = 0.0;
                for (int j = 0; j < hd; j++) { double v = x[off + j]; sq += v * v; }
                float inv = (float)(1.0 / Math.Sqrt(sq / hd + 1e-6));
                invRms[t * numHeads + h] = inv;
                if (cos is not null && sin is not null)
                {
                    for (int j = 0; j < half; j++)
                    {
                        float x0 = x[off + 2 * j] * inv * normW.Data[2 * j];
                        float x1 = x[off + 2 * j + 1] * inv * normW.Data[2 * j + 1];
                        float c = cos[rOff + j], s = sin[rOff + j];
                        y[off + 2 * j] = x0 * c - x1 * s;
                        y[off + 2 * j + 1] = x0 * s + x1 * c;
                    }
                }
                else
                {
                    for (int j = 0; j < hd; j++) y[off + j] = x[off + j] * inv * normW.Data[j];
                }
            }
        }
        return y;
    }

    public static float[] HeadRmsNormBackward(float[] x, float[] dY, int nTok, int numHeads, int hd, NativeParam normW, float[]? cos, float[]? sin, float[] invRms)
    {
        int d = numHeads * hd;
        int half = hd / 2;
        float[] dX = new float[x.Length];
        float[] dNormed = new float[hd];
        for (int t = 0; t < nTok; t++)
        {
            int rOff = t * half;
            for (int h = 0; h < numHeads; h++)
            {
                int off = t * d + h * hd;
                float inv = invRms[t * numHeads + h];
                if (cos is not null && sin is not null)
                {
                    for (int j = 0; j < half; j++)
                    {
                        float dy0 = dY[off + 2 * j], dy1 = dY[off + 2 * j + 1];
                        float c = cos[rOff + j], s = sin[rOff + j];
                        // Inverse rotation transpose of [[c, -s],[s, c]] is [[c, s],[-s, c]]
                        dNormed[2 * j] = dy0 * c + dy1 * s;
                        dNormed[2 * j + 1] = -dy0 * s + dy1 * c;
                    }
                }
                else
                {
                    Buffer.BlockCopy(dY, off * sizeof(float), dNormed, 0, hd * sizeof(float));
                }

                double dot = 0.0;
                for (int j = 0; j < hd; j++)
                {
                    float xh = x[off + j] * inv;
                    normW.Grad[j] += dNormed[j] * xh;
                    dot += dNormed[j] * normW.Data[j] * xh;
                }
                float meanDot = (float)(dot / hd);
                for (int j = 0; j < hd; j++)
                {
                    float xh = x[off + j] * inv;
                    dX[off + j] = inv * (dNormed[j] * normW.Data[j] - xh * meanDot);
                }
            }
        }
        return dX;
    }

    public static float[] MultiHeadAttentionForward(
        float[] q, float[] k, float[] v,
        int qLen, int kvLen, int numHeads, int hd, float scale, bool[]? kvMask,
        out float[] attnWeights)
    {
        int d = numHeads * hd;
        float[] outBuf = new float[qLen * d];
        float[] weights = new float[numHeads * qLen * kvLen];

        Parallel.For(0, numHeads, head =>
        {
            int hOff = head * hd;
            int wHeadBase = head * qLen * kvLen;
            for (int qi = 0; qi < qLen; qi++)
            {
                int qBase = qi * d + hOff;
                int wRow = wHeadBase + qi * kvLen;
                float maxS = float.NegativeInfinity;
                for (int ki = 0; ki < kvLen; ki++)
                {
                    if (kvMask is not null && !kvMask[ki]) { weights[wRow + ki] = float.NegativeInfinity; continue; }
                    float s = DotSpan(q.AsSpan(qBase, hd), k.AsSpan(ki * d + hOff, hd)) * scale;
                    weights[wRow + ki] = s;
                    if (s > maxS) maxS = s;
                }
                float sumExp = 0f;
                for (int ki = 0; ki < kvLen; ki++)
                {
                    if (float.IsNegativeInfinity(weights[wRow + ki])) { weights[wRow + ki] = 0f; continue; }
                    float e = MathF.Exp(weights[wRow + ki] - maxS);
                    weights[wRow + ki] = e;
                    sumExp += e;
                }
                float inv = sumExp > 0f ? 1f / sumExp : 0f;
                Span<float> outSlice = outBuf.AsSpan(qi * d + hOff, hd);
                for (int ki = 0; ki < kvLen; ki++)
                {
                    float wt = weights[wRow + ki] * inv;
                    weights[wRow + ki] = wt;
                    if (wt != 0f) AxpyInPlace(outSlice, v.AsSpan(ki * d + hOff, hd), wt);
                }
            }
        });

        attnWeights = weights;
        return outBuf;
    }

    public static (float[] dQ, float[] dK, float[] dV) MultiHeadAttentionBackward(
        float[] q, float[] k, float[] v, float[] attnWeights, float[] dOut,
        int qLen, int kvLen, int numHeads, int hd, float scale)
    {
        int d = numHeads * hd;
        float[] dQ = new float[qLen * d];
        float[] dK = new float[kvLen * d];
        float[] dV = new float[kvLen * d];

        Parallel.For(0, numHeads, head =>
        {
            int hOff = head * hd;
            int wHeadBase = head * qLen * kvLen;
            float[] dP = new float[kvLen];
            for (int qi = 0; qi < qLen; qi++)
            {
                int qBase = qi * d + hOff;
                int wRow = wHeadBase + qi * kvLen;
                ReadOnlySpan<float> dOutRow = dOut.AsSpan(qBase, hd);

                float dotP = 0f;
                for (int ki = 0; ki < kvLen; ki++)
                {
                    float p = attnWeights[wRow + ki];
                    if (p != 0f) AxpyInPlace(dV.AsSpan(ki * d + hOff, hd), dOutRow, p);
                    float dp = DotSpan(dOutRow, v.AsSpan(ki * d + hOff, hd));
                    dP[ki] = dp;
                    dotP += p * dp;
                }

                Span<float> dQRow = dQ.AsSpan(qBase, hd);
                ReadOnlySpan<float> qRow = q.AsSpan(qBase, hd);
                for (int ki = 0; ki < kvLen; ki++)
                {
                    float p = attnWeights[wRow + ki];
                    if (p == 0f) continue;
                    float dS = p * (dP[ki] - dotP) * scale;
                    AxpyInPlace(dQRow, k.AsSpan(ki * d + hOff, hd), dS);
                    AxpyInPlace(dK.AsSpan(ki * d + hOff, hd), qRow, dS);
                }
            }
        });

        return (dQ, dK, dV);
    }

    // ==================== VAE LOSSES (2-SCALE STRUCTURAL + SOBEL + BT.601 CHROMA + KL) ====================

    /// <summary>
    /// Exact analytical forward + backward for Diffusion Forge's 2-scale structural + Sobel + BT.601 chroma + RGB color-moment loss.
    /// Accumulates gradient directly into dPred scaled by gradScale (= 1 / gradAccum).
    /// </summary>
    public static float VaeReconstructionLossForwardBackward(float[] pred, float[] target, int h, int w, float gradScale, out float[] dPred)
    {
        int hw = h * w;
        int n = 3 * hw;
        dPred = new float[n];
        float invN = 1f / n;
        double loss = 0.0;

        // 1. Full-resolution L1 + 0.5 * MSE
        for (int i = 0; i < n; i++)
        {
            float diff = pred[i] - target[i];
            loss += (MathF.Abs(diff) + 0.5f * diff * diff) * invN;
            float sign = diff > 0f ? 1f : (diff < 0f ? -1f : 0f);
            dPred[i] += (sign + diff) * invN * gradScale;
        }

        // 2. Full-resolution 0.2 * Sobel edge loss + 0.15 * Laplacian high-frequency curvature loss
        loss += AddSobelEdgeLoss(pred, target, h, w, weight: 0.2f, gradScale, dPred);
        loss += AddLaplacianFrequencyLoss(pred, target, h, w, weight: 0.15f, gradScale, dPred);

        // 3. Half-resolution 2-scale pyramid: 0.35 * (L1 + 0.25 * Sobel + 0.15 * Laplacian)
        if (h >= 64 && w >= 64)
        {
            int hh = h / 2, ww = w / 2, hhw = hh * ww, hn = 3 * hhw;
            float[] pHalf = AvgPool2x2(pred, 3, h, w);
            float[] tHalf = AvgPool2x2(target, 3, h, w);
            float[] dHalf = new float[hn];
            float invHn = 1f / hn;
            double halfLoss = 0.0;
            for (int i = 0; i < hn; i++)
            {
                float diff = pHalf[i] - tHalf[i];
                halfLoss += MathF.Abs(diff) * invHn;
                float sign = diff > 0f ? 1f : (diff < 0f ? -1f : 0f);
                dHalf[i] += sign * invHn * 0.35f * gradScale;
            }
            halfLoss += AddSobelEdgeLoss(pHalf, tHalf, hh, ww, weight: 0.25f, 0.35f * gradScale, dHalf);
            halfLoss += AddLaplacianFrequencyLoss(pHalf, tHalf, hh, ww, weight: 0.15f, 0.35f * gradScale, dHalf);
            loss += 0.35 * halfLoss;
            AvgPool2x2BackwardAdd(dHalf, 3, h, w, dPred);
        }

        // 4. 0.25 * ColorToneLoss (BT.601 Cb/Cr L1 + Opponent-Hue L1 + RGB Mean/Std Moments)
        loss += 0.25 * AddColorToneLoss(pred, target, hw, 0.25f * gradScale, dPred);
        return (float)loss;
    }

    private static float[] AvgPool2x2(float[] x, int ch, int h, int w)
    {
        int hh = h / 2, ww = w / 2;
        float[] y = new float[ch * hh * ww];
        for (int c = 0; c < ch; c++)
        {
            int sc = c * h * w, dc = c * hh * ww;
            for (int oy = 0; oy < hh; oy++)
            {
                int iy0 = (oy * 2) * w, iy1 = (oy * 2 + 1) * w;
                for (int ox = 0; ox < ww; ox++)
                {
                    int ix0 = ox * 2;
                    y[dc + oy * ww + ox] = 0.25f * (x[sc + iy0 + ix0] + x[sc + iy0 + ix0 + 1] + x[sc + iy1 + ix0] + x[sc + iy1 + ix0 + 1]);
                }
            }
        }
        return y;
    }

    private static void AvgPool2x2BackwardAdd(float[] dY, int ch, int h, int w, float[] dX)
    {
        int hh = h / 2, ww = w / 2;
        for (int c = 0; c < ch; c++)
        {
            int sc = c * hh * ww, dc = c * h * w;
            for (int oy = 0; oy < hh; oy++)
            {
                int iy0 = (oy * 2) * w, iy1 = (oy * 2 + 1) * w;
                for (int ox = 0; ox < ww; ox++)
                {
                    float g = 0.25f * dY[sc + oy * ww + ox];
                    int ix0 = ox * 2;
                    dX[dc + iy0 + ix0] += g; dX[dc + iy0 + ix0 + 1] += g;
                    dX[dc + iy1 + ix0] += g; dX[dc + iy1 + ix0 + 1] += g;
                }
            }
        }
    }

    private static double AddSobelEdgeLoss(float[] pred, float[] target, int h, int w, float weight, float gradScale, float[] dPred)
    {
        int hw = h * w;
        float[] pg = new float[hw];
        float[] tg = new float[hw];
        for (int i = 0; i < hw; i++)
        {
            pg[i] = (pred[i] + pred[hw + i] + pred[2 * hw + i]) * (1f / 3f);
            tg[i] = (target[i] + target[hw + i] + target[2 * hw + i]) * (1f / 3f);
        }

        float invHw = 1f / hw;
        float gFactor = weight * gradScale * invHw * (1f / 3f);
        double total = 0.0;
        float[] dGray = new float[hw];

        for (int y = 0; y < h; y++)
        {
            for (int x = 0; x < w; x++)
            {
                float px = 0f, py = 0f, tx = 0f, ty = 0f;
                for (int ky = -1; ky <= 1; ky++)
                {
                    int iy = y + ky;
                    if ((uint)iy >= (uint)h) continue;
                    int row = iy * w;
                    for (int kx = -1; kx <= 1; kx++)
                    {
                        int ix = x + kx;
                        if ((uint)ix >= (uint)w) continue;
                        float wx = kx == 0 ? 0f : (ky == 0 ? 2f * kx : kx);
                        float wy = ky == 0 ? 0f : (kx == 0 ? 2f * ky : ky);
                        float pv = pg[row + ix], tv = tg[row + ix];
                        px += pv * wx; py += pv * wy;
                        tx += tv * wx; ty += tv * wy;
                    }
                }
                float dx = px - tx, dy = py - ty;
                total += (MathF.Abs(dx) + MathF.Abs(dy)) * invHw;
                float sx = (dx > 0f ? 1f : (dx < 0f ? -1f : 0f)) * gFactor;
                float sy = (dy > 0f ? 1f : (dy < 0f ? -1f : 0f)) * gFactor;

                for (int ky = -1; ky <= 1; ky++)
                {
                    int iy = y + ky;
                    if ((uint)iy >= (uint)h) continue;
                    int row = iy * w;
                    for (int kx = -1; kx <= 1; kx++)
                    {
                        int ix = x + kx;
                        if ((uint)ix >= (uint)w) continue;
                        float wx = kx == 0 ? 0f : (ky == 0 ? 2f * kx : kx);
                        float wy = ky == 0 ? 0f : (kx == 0 ? 2f * ky : ky);
                        dGray[row + ix] += sx * wx + sy * wy;
                    }
                }
            }
        }

        for (int i = 0; i < hw; i++)
        {
            float dg = dGray[i];
            dPred[i] += dg; dPred[hw + i] += dg; dPred[2 * hw + i] += dg;
        }
        return weight * total;
    }

    /// <summary>
    /// Exact analytical 2nd-order 2D Laplacian high-frequency curvature loss [[0,-1,0],[-1,4,-1],[0,-1,0]] per RGB channel.
    /// Directly anchors 1-2px detail (irises, eyelashes, hair strands, fabric weave) against L1/MSE blur!
    /// </summary>
    private static double AddLaplacianFrequencyLoss(float[] pred, float[] target, int h, int w, float weight, float gradScale, float[] dPred)
    {
        int hw = h * w;
        int n = 3 * hw;
        float invN = 1f / n;
        float gFactor = weight * gradScale * invN;
        double total = 0.0;

        for (int c = 0; c < 3; c++)
        {
            int cOff = c * hw;
            for (int y = 0; y < h; y++)
            {
                int row = cOff + y * w;
                for (int x = 0; x < w; x++)
                {
                    int idx = row + x;
                    float lp = 4f * pred[idx];
                    float lt = 4f * target[idx];
                    if (y > 0) { lp -= pred[idx - w]; lt -= target[idx - w]; }
                    if (y + 1 < h) { lp -= pred[idx + w]; lt -= target[idx + w]; }
                    if (x > 0) { lp -= pred[idx - 1]; lt -= target[idx - 1]; }
                    if (x + 1 < w) { lp -= pred[idx + 1]; lt -= target[idx + 1]; }

                    float diff = lp - lt;
                    total += MathF.Abs(diff) * invN;
                    float s = (diff > 0f ? 1f : (diff < 0f ? -1f : 0f)) * gFactor;
                    dPred[idx] += 4f * s;
                    if (y > 0) dPred[idx - w] -= s;
                    if (y + 1 < h) dPred[idx + w] -= s;
                    if (x > 0) dPred[idx - 1] -= s;
                    if (x + 1 < w) dPred[idx + 1] -= s;
                }
            }
        }
        return weight * total;
    }

    private static double AddColorToneLoss(float[] pred, float[] target, int hw, float gradScale, float[] dPred)
    {
        float invHw = 1f / hw;
        double chromaL1 = 0.0, oppL1 = 0.0;
        double prSum = 0, pgSum = 0, pbSum = 0, trSum = 0, tgSum = 0, tbSum = 0;

        for (int i = 0; i < hw; i++)
        {
            float pr = (pred[i] + 1f) * 0.5f, pg = (pred[hw + i] + 1f) * 0.5f, pb = (pred[2 * hw + i] + 1f) * 0.5f;
            float tr = (target[i] + 1f) * 0.5f, tg = (target[hw + i] + 1f) * 0.5f, tb = (target[2 * hw + i] + 1f) * 0.5f;
            prSum += pr; pgSum += pg; pbSum += pb;
            trSum += tr; tgSum += tg; tbSum += tb;

            float pcb = -0.168736f * pr - 0.331264f * pg + 0.5f * pb;
            float tcb = -0.168736f * tr - 0.331264f * tg + 0.5f * tb;
            float pcr = 0.5f * pr - 0.418688f * pg - 0.081312f * pb;
            float tcr = 0.5f * tr - 0.418688f * tg - 0.081312f * tb;

            float dcb = pcb - tcb, dcr = pcr - tcr;
            chromaL1 += (MathF.Abs(dcb) + MathF.Abs(dcr)) * invHw;
            float scb = (dcb > 0f ? 1f : (dcb < 0f ? -1f : 0f)) * invHw * 0.5f * gradScale;
            float scr = (dcr > 0f ? 1f : (dcr < 0f ? -1f : 0f)) * invHw * 0.5f * gradScale;

            float dRG = (pr - pg) - (tr - tg);
            float dGB = (pg - pb) - (tg - tb);
            float dBR = (pb - pr) - (tb - tr);
            oppL1 += (MathF.Abs(dRG) + MathF.Abs(dGB) + MathF.Abs(dBR)) * invHw / 3.0;
            float ow = (0.35f / 3f) * invHw * 0.5f * gradScale;
            float sRG = (dRG > 0f ? 1f : (dRG < 0f ? -1f : 0f)) * ow;
            float sGB = (dGB > 0f ? 1f : (dGB < 0f ? -1f : 0f)) * ow;
            float sBR = (dBR > 0f ? 1f : (dBR < 0f ? -1f : 0f)) * ow;

            dPred[i] += scb * -0.168736f + scr * 0.5f + sRG - sBR;
            dPred[hw + i] += scb * -0.331264f + scr * -0.418688f - sRG + sGB;
            dPred[2 * hw + i] += scb * 0.5f + scr * -0.081312f - sGB + sBR;
        }

        // Per-channel mean & std matching (weight 0.5, averaged over 3 channels)
        float[] pm = [(float)(prSum * invHw), (float)(pgSum * invHw), (float)(pbSum * invHw)];
        float[] tm = [(float)(trSum * invHw), (float)(tgSum * invHw), (float)(tbSum * invHw)];
        float[] pv = new float[3];
        float[] tv = new float[3];
        for (int c = 0; c < 3; c++)
        {
            int off = c * hw;
            double v1 = 0, v2 = 0;
            for (int i = 0; i < hw; i++)
            {
                double dp = (pred[off + i] + 1f) * 0.5f - pm[c];
                double dt = (target[off + i] + 1f) * 0.5f - tm[c];
                v1 += dp * dp; v2 += dt * dt;
            }
            pv[c] = MathF.Sqrt((float)(v1 * invHw) + 1e-6f);
            tv[c] = MathF.Sqrt((float)(v2 * invHw) + 1e-6f);
        }

        double momentL1 = 0.0;
        float mw = (0.5f / 3f) * invHw * 0.5f * gradScale;
        for (int c = 0; c < 3; c++)
        {
            float dm = pm[c] - tm[c];
            float ds = pv[c] - tv[c];
            momentL1 += (MathF.Abs(dm) + MathF.Abs(ds)) / 3.0;
            float sm = (dm > 0f ? 1f : (dm < 0f ? -1f : 0f)) * mw;
            float ss = (ds > 0f ? 1f : (ds < 0f ? -1f : 0f)) * mw / pv[c];
            int off = c * hw;
            for (int i = 0; i < hw; i++)
            {
                float p01 = (pred[off + i] + 1f) * 0.5f;
                dPred[off + i] += sm + ss * (p01 - pm[c]);
            }
        }

        return chromaL1 + 0.35 * oppL1 + 0.5 * momentL1;
    }

    public static float KlDivergenceForwardBackward(float[] mu, float[] logvar, float klWeight, float gradScale, out float[] dMu, out float[] dLogvar)
    {
        int n = mu.Length;
        dMu = new float[n];
        dLogvar = new float[n];
        float invN = 1f / n;
        double sum = 0.0;
        float scale = klWeight * gradScale * invN;
        for (int i = 0; i < n; i++)
        {
            float m = mu[i];
            float lv = Math.Clamp(logvar[i], -20f, 10f);
            float elv = MathF.Exp(lv);
            sum += -0.5 * (1.0 + lv - m * m - elv);
            dMu[i] = m * scale;
            dLogvar[i] = (logvar[i] >= -20f && logvar[i] <= 10f) ? 0.5f * (elv - 1f) * scale : 0f;
        }
        return (float)(sum * invN);
    }

    // ==================== ADAMW + COSINE LR + CLIP ====================

    public static float CosineLr(int stepZeroBased, int totalSteps, float baseLr, int warmup)
    {
        if (stepZeroBased < warmup) return baseLr * (stepZeroBased + 1f) / MathF.Max(1f, warmup);
        float prog = Math.Clamp((stepZeroBased - warmup) / MathF.Max(1f, totalSteps - warmup), 0f, 1f);
        return baseLr * (0.1f + 0.45f * (1f + MathF.Cos(MathF.PI * prog)));
    }

    public static float ClipGradNorm(IReadOnlyList<NativeParam> parameters, float maxNorm)
    {
        double sq = 0.0;
        for (int p = 0; p < parameters.Count; p++)
        {
            float[] g = parameters[p].Grad;
            for (int i = 0; i < g.Length; i++) { double v = g[i]; sq += v * v; }
        }
        float norm = (float)Math.Sqrt(sq);
        if (norm > maxNorm && norm > 1e-12f)
        {
            float scale = maxNorm / norm;
            for (int p = 0; p < parameters.Count; p++)
            {
                float[] g = parameters[p].Grad;
                for (int i = 0; i < g.Length; i++) g[i] *= scale;
            }
        }
        return norm;
    }

    public static void AdamWStep(IReadOnlyList<NativeParam> parameters, int stepOneBased, float lr, float beta1, float beta2, float weightDecay, float eps = 1e-8f)
    {
        float bc1 = 1f - MathF.Pow(beta1, stepOneBased);
        float bc2 = 1f - MathF.Pow(beta2, stepOneBased);
        float invB1 = 1f - beta1;
        float invB2 = 1f - beta2;
        float stepSize = lr / MathF.Max(1e-12f, bc1);
        float invSqrtBc2 = 1f / MathF.Sqrt(MathF.Max(1e-12f, bc2));

        Parallel.For(0, parameters.Count, pIdx =>
        {
            var p = parameters[pIdx];
            float[] data = p.Data, grad = p.Grad, m = p.M, v = p.V;
            float wd = p.DecayWeight ? (1f - lr * weightDecay) : 1f;
            for (int i = 0; i < data.Length; i++)
            {
                float g = grad[i];
                float mi = m[i] = beta1 * m[i] + invB1 * g;
                float vi = v[i] = beta2 * v[i] + invB2 * g * g;
                float denom = MathF.Sqrt(vi) * invSqrtBc2 + eps;
                data[i] = data[i] * wd - stepSize * (mi / denom);
            }
        });
    }

    // ==================== COLOR SCOPE TELEMETRY (HUE WHEEL + RGB SPECTRUM) ====================

    public static ColorScopeTelemetry ComputeColorTelemetry(float[] reconChw, float[]? targetChw, int h, int w)
    {
        static (float[] wheel, float[][] spec, float cbMean, float crMean, float[] meanRgb, float[] cbPx, float[] crPx) Analyze(float[] img, int h, int w)
        {
            int hw = h * w;
            int stride = (h > 128 && w > 128) ? 2 : 1;
            int count = ((h + stride - 1) / stride) * ((w + stride - 1) / stride);
            float[] wheel = new float[12];
            float[][] spec = [new float[24], new float[24], new float[24]];
            float[] cbPx = new float[count];
            float[] crPx = new float[count];
            double rSum = 0, gSum = 0, bSum = 0, cbSum = 0, crSum = 0;
            int idx = 0;

            for (int y = 0; y < h; y += stride)
            {
                for (int x = 0; x < w; x += stride)
                {
                    int p = y * w + x;
                    float r = Math.Clamp((img[p] + 1f) * 0.5f, 0f, 1f);
                    float g = Math.Clamp((img[hw + p] + 1f) * 0.5f, 0f, 1f);
                    float b = Math.Clamp((img[2 * hw + p] + 1f) * 0.5f, 0f, 1f);
                    rSum += r; gSum += g; bSum += b;

                    float maxc = MathF.Max(r, MathF.Max(g, b));
                    float minc = MathF.Min(r, MathF.Min(g, b));
                    float delta = maxc - minc;
                    if (delta > 1e-4f)
                    {
                        float hue = maxc == r ? (((g - b) / delta) % 6f + 6f) % 6f
                                  : maxc == g ? ((b - r) / delta + 2f)
                                  : ((r - g) / delta + 4f);
                        int sector = Math.Clamp((int)(hue * 2f), 0, 11);
                        wheel[sector] += delta;
                    }

                    spec[0][Math.Clamp((int)(r * 24f), 0, 23)] += 1f;
                    spec[1][Math.Clamp((int)(g * 24f), 0, 23)] += 1f;
                    spec[2][Math.Clamp((int)(b * 24f), 0, 23)] += 1f;

                    float cb = -0.168736f * r - 0.331264f * g + 0.5f * b;
                    float cr = 0.5f * r - 0.418688f * g - 0.081312f * b;
                    cbPx[idx] = cb; crPx[idx] = cr;
                    cbSum += cb; crSum += cr;
                    idx++;
                }
            }

            float inv = 1f / Math.Max(1, idx);
            for (int s = 0; s < 12; s++) wheel[s] *= inv;
            for (int c = 0; c < 3; c++) for (int b = 0; b < 24; b++) spec[c][b] *= inv;
            return (wheel, spec, (float)(cbSum * inv), (float)(crSum * inv), [(float)(rSum * inv), (float)(gSum * inv), (float)(bSum * inv)], cbPx, crPx);
        }

        var (rw, rs, rcb, rcr, rrgb, rcbPx, rcrPx) = Analyze(reconChw, h, w);
        if (targetChw is not null)
        {
            var (tw, ts, tcb, tcr, trgb, tcbPx, tcrPx) = Analyze(targetChw, h, w);
            float wMax = 1e-5f, sMax = 1e-5f;
            for (int i = 0; i < 12; i++) wMax = MathF.Max(wMax, MathF.Max(rw[i], tw[i]));
            for (int c = 0; c < 3; c++) for (int i = 0; i < 24; i++) sMax = MathF.Max(sMax, MathF.Max(rs[c][i], ts[c][i]));

            double chromaErr = 0.0;
            for (int i = 0; i < rcbPx.Length; i++) chromaErr += Math.Abs(rcbPx[i] - tcbPx[i]) + Math.Abs(rcrPx[i] - tcrPx[i]);
            chromaErr /= Math.Max(1, rcbPx.Length);

            double specErr = 0.0;
            for (int c = 0; c < 3; c++) for (int i = 0; i < 24; i++) specErr += Math.Abs(rs[c][i] - ts[c][i]);
            specErr /= 6.0;

            double acc = Math.Round(Math.Clamp(100.0 * Math.Exp(-(chromaErr * 4.5 + specErr * 0.85)), 0.0, 100.0), 1);
            return new ColorScopeTelemetry
            {
                HueTarget = tw.Select(v => Math.Round(v / wMax, 3)).ToArray(),
                HueRecon = rw.Select(v => Math.Round(v / wMax, 3)).ToArray(),
                SpecRTarget = ts[0].Select(v => Math.Round(v / sMax, 3)).ToArray(),
                SpecGTarget = ts[1].Select(v => Math.Round(v / sMax, 3)).ToArray(),
                SpecBTarget = ts[2].Select(v => Math.Round(v / sMax, 3)).ToArray(),
                SpecRRecon = rs[0].Select(v => Math.Round(v / sMax, 3)).ToArray(),
                SpecGRecon = rs[1].Select(v => Math.Round(v / sMax, 3)).ToArray(),
                SpecBRecon = rs[2].Select(v => Math.Round(v / sMax, 3)).ToArray(),
                WhiteBalanceCb = Math.Round(rcb - tcb, 4),
                WhiteBalanceCr = Math.Round(rcr - tcr, 4),
                RgbDelta = [Math.Round(rrgb[0] - trgb[0], 4), Math.Round(rrgb[1] - trgb[1], 4), Math.Round(rrgb[2] - trgb[2], 4)],
                ColorAccuracyPct = acc
            };
        }

        float wMaxOnly = MathF.Max(1e-5f, rw.Max());
        float sMaxOnly = MathF.Max(1e-5f, rs.SelectMany(a => a).Max());
        return new ColorScopeTelemetry
        {
            HueRecon = rw.Select(v => Math.Round(v / wMaxOnly, 3)).ToArray(),
            SpecRRecon = rs[0].Select(v => Math.Round(v / sMaxOnly, 3)).ToArray(),
            SpecGRecon = rs[1].Select(v => Math.Round(v / sMaxOnly, 3)).ToArray(),
            SpecBRecon = rs[2].Select(v => Math.Round(v / sMaxOnly, 3)).ToArray(),
            WhiteBalanceCb = Math.Round(rcb, 4),
            WhiteBalanceCr = Math.Round(rcr, 4),
            ColorAccuracyPct = -1.0
        };
    }

    // ==================== BUILT-IN PROCEDURAL CALIBRATION PRIORS (ALL 6 FAMILIES) ====================

    private static readonly (float R, float G, float B)[] Macbeth24 =
    [
        (0.451f, 0.322f, 0.267f), (0.761f, 0.588f, 0.510f), (0.384f, 0.478f, 0.616f), (0.341f, 0.424f, 0.263f),
        (0.522f, 0.502f, 0.694f), (0.404f, 0.741f, 0.667f), (0.839f, 0.494f, 0.173f), (0.314f, 0.357f, 0.651f),
        (0.757f, 0.353f, 0.388f), (0.369f, 0.235f, 0.424f), (0.616f, 0.737f, 0.251f), (0.878f, 0.639f, 0.180f),
        (0.220f, 0.239f, 0.588f), (0.275f, 0.580f, 0.286f), (0.686f, 0.212f, 0.235f), (0.906f, 0.780f, 0.122f),
        (0.733f, 0.337f, 0.584f), (0.031f, 0.522f, 0.631f), (0.953f, 0.953f, 0.949f), (0.784f, 0.784f, 0.784f),
        (0.627f, 0.627f, 0.627f), (0.478f, 0.478f, 0.475f), (0.333f, 0.333f, 0.333f), (0.204f, 0.204f, 0.204f)
    ];

    private static readonly (string Name, float R, float G, float B)[] NamedColors =
    [
        ("crimson red", 0.86f, 0.14f, 0.20f), ("warm orange", 0.95f, 0.48f, 0.14f), ("golden yellow", 0.96f, 0.80f, 0.18f),
        ("emerald green", 0.14f, 0.74f, 0.42f), ("bright cyan", 0.12f, 0.82f, 0.90f), ("cobalt blue", 0.16f, 0.42f, 0.92f),
        ("navy blue", 0.10f, 0.18f, 0.44f), ("royal violet", 0.56f, 0.26f, 0.88f), ("soft pastel pink", 0.96f, 0.68f, 0.78f),
        ("rose magenta", 0.88f, 0.22f, 0.58f), ("warm peach skin tone", 0.92f, 0.72f, 0.60f), ("teal", 0.10f, 0.56f, 0.58f),
        ("pure white", 0.96f, 0.96f, 0.96f), ("ivory cream", 0.95f, 0.91f, 0.82f), ("neutral gray", 0.52f, 0.52f, 0.52f),
        ("deep charcoal black", 0.10f, 0.10f, 0.12f)
    ];

    public static (float[] ImageChw, string Caption) GenerateCalibrationSample(int res, Random rng, bool forDit = false)
    {
        int[] weights = forDit ? [1, 2, 2, 1, 4, 3] : [3, 3, 3, 3, 2, 1];
        int sumW = weights.Sum();
        int pick = rng.Next(sumW);
        int kind = 0, acc = 0;
        for (int i = 0; i < weights.Length; i++) { acc += weights[i]; if (pick < acc) { kind = i; break; } }

        int hw = res * res;
        float[] img = new float[3 * hw];
        float invDen = res > 1 ? 2f / (res - 1) : 0f;
        string cap;

        if (kind == 0)
        {
            Array.Fill(img, 0.08f);
            int pad = Math.Max(2, res / 24);
            int cw = Math.Max(2, (res - 7 * pad) / 6);
            int ch = Math.Max(2, (res - 5 * pad) / 4);
            int ox = Math.Max(0, (res - (6 * cw + 5 * pad)) / 2);
            int oy = Math.Max(0, (res - (4 * ch + 3 * pad)) / 2);
            for (int idx = 0; idx < 24; idx++)
            {
                var (r, g, b) = Macbeth24[idx];
                int y0 = oy + (idx / 6) * (ch + pad), x0 = ox + (idx % 6) * (cw + pad);
                int y1 = Math.Min(res, y0 + ch), x1 = Math.Min(res, x0 + cw);
                for (int y = y0; y < y1; y++)
                    for (int x = x0; x < x1; x++)
                    {
                        int p = y * res + x;
                        img[p] = r; img[hw + p] = g; img[2 * hw + p] = b;
                    }
            }
            cap = "color calibration chart, 24 color swatches, accurate skin tones, neutral grayscale ramp, balanced white balance";
        }
        else if (kind == 1)
        {
            bool polar = rng.NextDouble() < 0.55;
            float hueShift = (float)rng.NextDouble();
            float ang = (float)(rng.NextDouble() * Math.PI);
            float ca = MathF.Cos(ang), sa = MathF.Sin(ang);
            float valW = (float)(0.75 + rng.NextDouble() * 0.25);
            float bg = rng.Next(3) switch { 0 => 0.08f, 1 => 0.50f, _ => 0.92f };
            for (int y = 0; y < res; y++)
            {
                float yy = y * invDen - 1f;
                for (int x = 0; x < res; x++)
                {
                    float xx = x * invDen - 1f;
                    int p = y * res + x;
                    if (polar)
                    {
                        float r = MathF.Sqrt(xx * xx + yy * yy);
                        float h = ((MathF.Atan2(yy, xx) / (2f * MathF.PI) + hueShift) % 1f + 1f) % 1f;
                        float s = Math.Clamp(r / 0.90f, 0f, 1f);
                        var (cr, cg, cb) = HsvToRgb(h, s, valW);
                        float m = Math.Clamp((0.92f - r) * (res * 0.25f), 0f, 1f);
                        img[p] = cr * m + bg * (1f - m); img[hw + p] = cg * m + bg * (1f - m); img[2 * hw + p] = cb * m + bg * (1f - m);
                    }
                    else
                    {
                        float u = (xx * ca + yy * sa) * 0.5f + 0.5f;
                        float v = (-xx * sa + yy * ca) * 0.5f + 0.5f;
                        var (cr, cg, cb) = HsvToRgb(((u + hueShift) % 1f + 1f) % 1f, Math.Clamp(0.45f + 0.55f * v, 0f, 1f), Math.Clamp(0.35f + 0.65f * (1f - 0.35f * v), 0f, 1f));
                        img[p] = cr; img[hw + p] = cg; img[2 * hw + p] = cb;
                    }
                }
            }
            cap = polar
                ? "vibrant full color wheel, continuous rainbow hue spectrum, smooth saturation gradient, crisp circle"
                : "vibrant rainbow spectrum gradient, smooth continuous color transitions, vivid tones";
        }
        else if (kind == 2)
        {
            var c1 = NamedColors[rng.Next(NamedColors.Length)];
            var c2 = NamedColors[rng.Next(NamedColors.Length)];
            float rad = (float)(0.45 + rng.NextDouble() * 0.27);
            float cx = (float)(rng.NextDouble() * 0.36 - 0.18), cy = (float)(rng.NextDouble() * 0.36 - 0.18);
            float lx = (float)(rng.NextDouble() * 1.7 - 0.85), ly = (float)(rng.NextDouble() * 1.3 - 0.85), lz = (float)(0.55 + rng.NextDouble() * 0.45);
            float ln = MathF.Sqrt(lx * lx + ly * ly + lz * lz); lx /= ln; ly /= ln; lz /= ln;
            float hx = lx, hy = ly, hz = lz + 1f; float hn = MathF.Sqrt(hx * hx + hy * hy + hz * hz); hx /= hn; hy /= hn; hz /= hn;
            for (int y = 0; y < res; y++)
            {
                float yy = y * invDen - 1f;
                float bgG = 0.72f + 0.28f * (-yy * 0.5f + 0.5f);
                for (int x = 0; x < res; x++)
                {
                    float xx = x * invDen - 1f;
                    float dx = (xx - cx) / rad, dy = (yy - cy) / rad;
                    float r2 = dx * dx + dy * dy;
                    float nz = MathF.Sqrt(MathF.Max(0f, 1f - r2));
                    float ndl = MathF.Max(0f, dx * lx + dy * ly + nz * lz);
                    float sp = MathF.Pow(MathF.Max(0f, dx * hx + dy * hy + nz * hz), 28f) * 0.65f;
                    float sh = 0.16f + 0.84f * ndl;
                    float m = Math.Clamp((1f - MathF.Sqrt(r2 + 1e-6f)) * (res * 0.22f), 0f, 1f);
                    int p = y * res + x;
                    img[p] = Math.Clamp(c1.R * sh + sp, 0f, 1f) * m + Math.Clamp(c2.R * bgG, 0f, 1f) * (1f - m);
                    img[hw + p] = Math.Clamp(c1.G * sh + sp, 0f, 1f) * m + Math.Clamp(c2.G * bgG, 0f, 1f) * (1f - m);
                    img[2 * hw + p] = Math.Clamp(c1.B * sh + sp, 0f, 1f) * m + Math.Clamp(c2.B * bgG, 0f, 1f) * (1f - m);
                }
            }
            cap = $"smooth 3d shaded {c1.Name} sphere, soft studio lighting, gradual shadow falloff, specular highlight, {c2.Name} background";
        }
        else if (kind == 3)
        {
            var c1 = NamedColors[rng.Next(NamedColors.Length)];
            var c2 = NamedColors[rng.Next(NamedColors.Length)];
            int sub = rng.Next(3);
            int freqI = rng.Next(4) switch { 0 => 4, 1 => 6, 2 => 8, _ => 12 };
            float ang = (float)(rng.NextDouble() * Math.PI);
            float ca = MathF.Cos(ang), sa = MathF.Sin(ang);
            float freqF = (float)(5.0 + rng.NextDouble() * 8.0);
            for (int y = 0; y < res; y++)
            {
                float yy = y * invDen - 1f;
                for (int x = 0; x < res; x++)
                {
                    float xx = x * invDen - 1f;
                    float pat = sub switch
                    {
                        0 => (((int)MathF.Floor((xx + 1f) * freqI * 0.5f) + (int)MathF.Floor((yy + 1f) * freqI * 0.5f)) & 1),
                        1 => Math.Clamp(MathF.Sin((xx * ca + yy * sa) * MathF.PI * freqF) * 6f + 0.5f, 0f, 1f),
                        _ => Math.Clamp(MathF.Sin(MathF.Sqrt(xx * xx + yy * yy) * MathF.PI * freqF) * 6f + 0.5f, 0f, 1f)
                    };
                    int p = y * res + x;
                    img[p] = c1.R * pat + c2.R * (1f - pat);
                    img[hw + p] = c1.G * pat + c2.G * (1f - pat);
                    img[2 * hw + p] = c1.B * pat + c2.B * (1f - pat);
                }
            }
            cap = sub == 0 ? $"sharp high contrast {c1.Name} and {c2.Name} checkerboard pattern, crisp edges"
                : sub == 1 ? $"sharp {c1.Name} and {c2.Name} geometric stripes pattern, crisp contrast"
                : $"concentric {c1.Name} and {c2.Name} circle pattern, sharp crisp rings";
        }
        else if (kind == 4)
        {
            var c1 = NamedColors[rng.Next(NamedColors.Length)];
            var c2 = NamedColors[rng.Next(NamedColors.Length)];
            bool solid = rng.NextDouble() < 0.45;
            bool vert = rng.NextDouble() < 0.5;
            for (int y = 0; y < res; y++)
            {
                float yy = y * invDen - 1f;
                for (int x = 0; x < res; x++)
                {
                    float xx = x * invDen - 1f;
                    int p = y * res + x;
                    if (solid)
                    {
                        float vig = Math.Clamp(1f - 0.18f * (xx * xx + yy * yy), 0.65f, 1.05f);
                        img[p] = Math.Clamp(c1.R * vig, 0f, 1f); img[hw + p] = Math.Clamp(c1.G * vig, 0f, 1f); img[2 * hw + p] = Math.Clamp(c1.B * vig, 0f, 1f);
                    }
                    else
                    {
                        float wg = (vert ? yy : xx) * 0.5f + 0.5f;
                        img[p] = c1.R * (1f - wg) + c2.R * wg;
                        img[hw + p] = c1.G * (1f - wg) + c2.G * wg;
                        img[2 * hw + p] = c1.B * (1f - wg) + c2.B * wg;
                    }
                }
            }
            cap = solid ? $"pure {c1.Name} background, smooth soft studio lighting"
                : vert ? $"smooth vertical gradient from {c1.Name} at the top to {c2.Name} at the bottom"
                : $"smooth horizontal gradient from {c1.Name} on the left to {c2.Name} on the right";
        }
        else
        {
            var c1 = NamedColors[rng.Next(NamedColors.Length)];
            var c2 = NamedColors[rng.Next(NamedColors.Length)];
            var bg = NamedColors[rng.Next(NamedColors.Length)];
            int layout = rng.Next(4);
            float aa = res * 0.25f;
            for (int y = 0; y < res; y++)
            {
                float yy = y * invDen - 1f;
                for (int x = 0; x < res; x++)
                {
                    float xx = x * invDen - 1f;
                    float r = bg.R, g = bg.G, b = bg.B;
                    if (layout == 0)
                    {
                        float m1 = Math.Clamp((0.30f - MathF.Sqrt((xx + 0.45f) * (xx + 0.45f) + yy * yy)) * aa, 0f, 1f);
                        float m2 = (MathF.Abs(xx - 0.45f) < 0.27f && MathF.Abs(yy) < 0.27f) ? 1f : 0f;
                        r = r * (1f - m1) + c1.R * m1; g = g * (1f - m1) + c1.G * m1; b = b * (1f - m1) + c1.B * m1;
                        r = r * (1f - m2) + c2.R * m2; g = g * (1f - m2) + c2.G * m2; b = b * (1f - m2) + c2.B * m2;
                    }
                    else if (layout == 1)
                    {
                        float m1 = Math.Clamp((0.30f - MathF.Sqrt(xx * xx + (yy + 0.45f) * (yy + 0.45f))) * aa, 0f, 1f);
                        float m2 = (MathF.Abs(xx) < 0.30f && MathF.Abs(yy - 0.45f) < 0.24f) ? 1f : 0f;
                        r = r * (1f - m1) + c1.R * m1; g = g * (1f - m1) + c1.G * m1; b = b * (1f - m1) + c1.B * m1;
                        r = r * (1f - m2) + c2.R * m2; g = g * (1f - m2) + c2.G * m2; b = b * (1f - m2) + c2.B * m2;
                    }
                    else if (layout == 2)
                    {
                        float m1 = Math.Clamp((0.46f - MathF.Sqrt(xx * xx + yy * yy)) * aa, 0f, 1f);
                        r = r * (1f - m1) + c1.R * m1; g = g * (1f - m1) + c1.G * m1; b = b * (1f - m1) + c1.B * m1;
                    }
                    else
                    {
                        float m1 = Math.Clamp((0.24f - MathF.Sqrt((xx + 0.40f) * (xx + 0.40f) + yy * yy)) * aa, 0f, 1f);
                        float m2 = Math.Clamp((0.24f - MathF.Sqrt((xx - 0.40f) * (xx - 0.40f) + yy * yy)) * aa, 0f, 1f);
                        float m = Math.Clamp(m1 + m2, 0f, 1f);
                        r = r * (1f - m) + c1.R * m; g = g * (1f - m) + c1.G * m; b = b * (1f - m) + c1.B * m;
                    }
                    int p = y * res + x;
                    img[p] = r; img[hw + p] = g; img[2 * hw + p] = b;
                }
            }
            cap = layout == 0 ? $"bright {c1.Name} circle on the left, {c2.Name} square on the right, {bg.Name} background"
                : layout == 1 ? $"{c1.Name} circle at the top, {c2.Name} square at the bottom, {bg.Name} background"
                : layout == 2 ? $"centered large {c1.Name} circle on {bg.Name} background"
                : $"two small {c1.Name} circles side by side on {bg.Name} background";
        }

        for (int i = 0; i < img.Length; i++) img[i] = Math.Clamp(img[i] * 2f - 1f, -1f, 1f);
        return (img, cap);
    }

    private static (float R, float G, float B) HsvToRgb(float h, float s, float v)
    {
        float h6 = ((h % 1f) + 1f) % 1f * 6f;
        float c = v * s;
        float x = c * (1f - MathF.Abs(h6 % 2f - 1f));
        float m = v - c;
        (float r, float g, float b) = h6 switch
        {
            < 1f => (c, x, 0f),
            < 2f => (x, c, 0f),
            < 3f => (0f, c, x),
            < 4f => (0f, x, c),
            < 5f => (x, 0f, c),
            _ => (c, 0f, x)
        };
        return (r + m, g + m, b + m);
    }

    [GeneratedRegex(@"\b(left|right)\b", RegexOptions.IgnoreCase)]
    private static partial Regex FlipWordRegex();

    public static string AugmentCaption(string caption, bool flipped, Random rng, bool smartAug = true)
    {
        string text = (caption ?? "").Trim();
        if (text.Length == 0) return text;
        if (flipped)
        {
            text = FlipWordRegex().Replace(text, m =>
            {
                string w = m.Value;
                string rep = w.Equals("left", StringComparison.OrdinalIgnoreCase) ? "right" : "left";
                return char.IsUpper(w[0]) ? char.ToUpperInvariant(rep[0]) + rep[1..] : rep;
            });
        }
        if (smartAug && text.Contains(','))
        {
            var tags = text.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).ToList();
            if (tags.Count >= 4)
            {
                if (rng.NextDouble() < 0.65)
                {
                    int start = rng.NextDouble() < 0.35 ? 1 : 0;
                    for (int i = tags.Count - 1; i > start; i--)
                    {
                        int j = rng.Next(start, i + 1);
                        (tags[i], tags[j]) = (tags[j], tags[i]);
                    }
                }
                if (rng.NextDouble() < 0.50)
                {
                    int dropMax = Math.Max(1, (int)(tags.Count * 0.20));
                    int keep = Math.Max(3, tags.Count - rng.Next(0, dropMax + 1));
                    if (keep < tags.Count) tags.RemoveRange(keep, tags.Count - keep);
                }
                text = string.Join(", ", tags);
            }
        }
        return text;
    }

    // ==================== NATIVE SAFETENSORS & OPTIMIZER & PNG GRID PERSISTENCE ====================

    public static void SaveSafeTensorsAtomic(
        string destPath,
        IReadOnlyList<NativeParam> parameters,
        Dictionary<string, string> metadata,
        bool useEma = false,
        bool asBf16 = false)
    {
        string full = Path.GetFullPath(destPath);
        Directory.CreateDirectory(Path.GetDirectoryName(full)!);
        string tmp = full + $".tmp.{Guid.NewGuid():N}";

        var headerObj = new Dictionary<string, object>(parameters.Count + 1)
        {
            ["__metadata__"] = metadata
        };

        long offset = 0;
        int elemBytes = asBf16 ? 2 : 4;
        string dtype = asBf16 ? "BF16" : "F32";
        foreach (var p in parameters)
        {
            long bytes = (long)p.Data.Length * elemBytes;
            headerObj[p.Name] = new Dictionary<string, object>
            {
                ["dtype"] = dtype,
                ["shape"] = p.Shape,
                ["data_offsets"] = new long[] { offset, offset + bytes }
            };
            offset += bytes;
        }

        byte[] headerBytes = Encoding.UTF8.GetBytes(JsonSerializer.Serialize(headerObj));
        using (var fs = new FileStream(tmp, FileMode.Create, FileAccess.Write, FileShare.None, 1024 * 1024))
        {
            Span<byte> lenBuf = stackalloc byte[8];
            BinaryPrimitives.WriteUInt64LittleEndian(lenBuf, (ulong)headerBytes.Length);
            fs.Write(lenBuf);
            fs.Write(headerBytes);

            foreach (var p in parameters)
            {
                float[] src = (useEma && p.Ema is not null) ? p.Ema : p.Data;
                if (!asBf16)
                {
                    ReadOnlySpan<byte> raw = System.Runtime.InteropServices.MemoryMarshal.AsBytes(src.AsSpan());
                    fs.Write(raw);
                }
                else
                {
                    byte[] bf = ScalarMath.EncodeFromFloat32(src, "BF16");
                    fs.Write(bf);
                }
            }
        }
        File.Move(tmp, full, overwrite: true);
    }

    public static Dictionary<string, string> LoadSafeTensorsIntoParams(string path, IReadOnlyList<NativeParam> parameters, bool loadIntoEma = false)
    {
        var rep = CheckpointInspector.Inspect(path);
        var byName = parameters.ToDictionary(p => p.Name, StringComparer.Ordinal);
        using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite, 1024 * 1024);
        foreach (var t in rep.Tensors)
        {
            if (!byName.TryGetValue(t.Name, out var param)) continue;
            byte[] raw = new byte[t.ByteLength];
            fs.Position = (long)(rep.TensorDataBaseOffset + t.DataOffset);
            fs.ReadExactly(raw);
            float[] decoded = ScalarMath.DecodeToFloat32(raw, t.Dtype);
            if (decoded.Length == param.Data.Length)
            {
                Buffer.BlockCopy(decoded, 0, param.Data, 0, decoded.Length * sizeof(float));
                if (loadIntoEma && param.Ema is not null)
                    Buffer.BlockCopy(decoded, 0, param.Ema, 0, decoded.Length * sizeof(float));
            }
        }
        return new Dictionary<string, string>(rep.Metadata, StringComparer.OrdinalIgnoreCase);
    }

    public static void SaveNativeOptimizerState(string destPath, int step, IReadOnlyList<NativeParam> parameters)
    {
        string full = Path.GetFullPath(destPath);
        Directory.CreateDirectory(Path.GetDirectoryName(full)!);
        string tmp = full + $".tmp.{Guid.NewGuid():N}";
        using (var bw = new BinaryWriter(new FileStream(tmp, FileMode.Create, FileAccess.Write, FileShare.None, 1024 * 1024)))
        {
            bw.Write(0x4F505446); // "FTPO"
            bw.Write(1);
            bw.Write(step);
            bw.Write(parameters.Count);
            foreach (var p in parameters)
            {
                bw.Write(p.Name);
                bw.Write(p.Data.Length);
                bw.Write(System.Runtime.InteropServices.MemoryMarshal.AsBytes(p.M.AsSpan()));
                bw.Write(System.Runtime.InteropServices.MemoryMarshal.AsBytes(p.V.AsSpan()));
            }
        }
        File.Move(tmp, full, overwrite: true);
    }

    public static int TryLoadNativeOptimizerState(string path, IReadOnlyList<NativeParam> parameters)
    {
        if (!File.Exists(path)) return 0;
        try
        {
            var byName = parameters.ToDictionary(p => p.Name, StringComparer.Ordinal);
            using var br = new BinaryReader(new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite, 1024 * 1024));
            if (br.ReadInt32() != 0x4F505446 || br.ReadInt32() != 1) return 0;
            int step = br.ReadInt32();
            int count = br.ReadInt32();
            for (int i = 0; i < count; i++)
            {
                string name = br.ReadString();
                int len = br.ReadInt32();
                byte[] mBytes = br.ReadBytes(len * sizeof(float));
                byte[] vBytes = br.ReadBytes(len * sizeof(float));
                if (byName.TryGetValue(name, out var p) && p.Data.Length == len)
                {
                    Buffer.BlockCopy(mBytes, 0, p.M, 0, mBytes.Length);
                    Buffer.BlockCopy(vBytes, 0, p.V, 0, vBytes.Length);
                }
            }
            return step;
        }
        catch { return 0; }
    }

    public static string SaveSampleGridPng(IReadOnlyList<float[]> bottomImgs, IReadOnlyList<float[]>? topImgs, int h, int w, string outPath)
    {
        string full = Path.GetFullPath(outPath);
        Directory.CreateDirectory(Path.GetDirectoryName(full)!);
        int n = Math.Min(4, bottomImgs.Count);
        if (n == 0) return "";
        int hw = h * w;
        if (topImgs is not null && topImgs.Count >= n)
        {
            int gw = w * n, gh = h * 2;
            byte[] rgb = new byte[gw * gh * 3];
            for (int i = 0; i < n; i++)
            {
                BlitChw(topImgs[i], h, w, hw, rgb, gw, i * w, 0);
                BlitChw(bottomImgs[i], h, w, hw, rgb, gw, i * w, h);
            }
            NativePngWriter.WriteRgbPng(full, gw, gh, rgb);
        }
        else
        {
            int cols = Math.Min(2, n);
            int rows = (n + cols - 1) / cols;
            int gw = w * cols, gh = h * rows;
            byte[] rgb = new byte[gw * gh * 3];
            for (int i = 0; i < n; i++)
                BlitChw(bottomImgs[i], h, w, hw, rgb, gw, (i % cols) * w, (i / cols) * h);
            NativePngWriter.WriteRgbPng(full, gw, gh, rgb);
        }
        return full;
    }

    private static void BlitChw(float[] chw, int h, int w, int hw, byte[] dst, int dstW, int ox, int oy)
    {
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
            {
                int p = y * w + x;
                int d = ((oy + y) * dstW + (ox + x)) * 3;
                dst[d + 0] = (byte)Math.Clamp((int)MathF.Round((Math.Clamp(chw[p], -1f, 1f) + 1f) * 127.5f), 0, 255);
                dst[d + 1] = (byte)Math.Clamp((int)MathF.Round((Math.Clamp(chw[hw + p], -1f, 1f) + 1f) * 127.5f), 0, 255);
                dst[d + 2] = (byte)Math.Clamp((int)MathF.Round((Math.Clamp(chw[2 * hw + p], -1f, 1f) + 1f) * 127.5f), 0, 255);
            }
    }

    public static float[] InitKaimingConv(int outCh, int inCh, int k, Random rng)
    {
        int fanIn = inCh * k * k;
        float bound = MathF.Sqrt(1f / MathF.Max(1, fanIn));
        float[] w = new float[outCh * fanIn];
        for (int i = 0; i < w.Length; i++) w[i] = (float)((rng.NextDouble() * 2.0 - 1.0) * bound);
        return w;
    }

    public static float[] InitXavierLinear(int outDim, int inDim, Random rng)
    {
        float bound = MathF.Sqrt(6f / MathF.Max(1, inDim + outDim));
        float[] w = new float[outDim * inDim];
        for (int i = 0; i < w.Length; i++) w[i] = (float)((rng.NextDouble() * 2.0 - 1.0) * bound);
        return w;
    }

    public static float[] InitNormal(int count, float std, Random rng)
    {
        float[] a = new float[count];
        for (int i = 0; i < count; i += 2)
        {
            double u1 = Math.Max(1e-12, 1.0 - rng.NextDouble());
            double u2 = 1.0 - rng.NextDouble();
            double mag = Math.Sqrt(-2.0 * Math.Log(u1)) * std;
            a[i] = (float)(mag * Math.Cos(2.0 * Math.PI * u2));
            if (i + 1 < count) a[i + 1] = (float)(mag * Math.Sin(2.0 * Math.PI * u2));
        }
        return a;
    }

    public static float[] InitOnes(int count)
    {
        float[] a = new float[count];
        Array.Fill(a, 1f);
        return a;
    }
}
