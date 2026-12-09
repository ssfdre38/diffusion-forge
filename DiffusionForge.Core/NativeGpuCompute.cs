// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-DiffusionForge-Commercial

using System.Runtime.InteropServices;
using System.Text;

namespace DiffusionForge.Core;

/// <summary>Hardware compute backend selected by Diffusion Forge's Zero-Python Native C# engine.</summary>
public enum NativeComputeKind
{
    CpuSimd,
    CudaCuBlas,
    VulkanCompute
}

/// <summary>Snapshot of detected zero-Python native GPU/CPU compute capabilities.</summary>
public sealed record NativeComputeDeviceInfo
{
    public NativeComputeKind Kind { get; init; } = NativeComputeKind.CpuSimd;
    public string DeviceName { get; init; } = "CPU AVX2/FMA";
    public string DriverDetail { get; init; } = "";
    public bool IsGpuAccelerated => Kind is NativeComputeKind.CudaCuBlas or NativeComputeKind.VulkanCompute;
    public IReadOnlyList<string> DetectedVulkanDevices { get; init; } = [];
}

/// <summary>
/// 100% Zero-NuGet, Zero-Python native GPU compute accelerator for Diffusion Forge's C# trainer &amp; generator.
/// Dynamically binds native NVIDIA CUDA/cuBLAS (nvcuda + cublas64) OR Khronos Vulkan 1.1+ Compute (vulkan-1 / libvulkan)
/// with built-in pure-C# SPIR-V 1.3 SGEMM shader bytecode emission (NVIDIA, AMD, Intel) and graceful AVX2/FMA CPU fallback.
/// </summary>
public static unsafe class NativeGpuCompute
{
    private const long MinGpuOpsThreshold = 4_000_000L; // Offload large GEMMs where GPU speedup beats PCIe transfer

    private static readonly object InitLock = new();
    private static bool _initialized;
    private static INativeGemmBackend? _activeBackend;
    private static NativeComputeDeviceInfo _deviceInfo = new();

    public static bool EnableGpuOffload { get; set; } = true;

    /// <summary>Probes local native NVIDIA cuBLAS and Vulkan Compute GPU backends without requiring Python or NuGet.</summary>
    public static NativeComputeDeviceInfo Probe()
    {
        EnsureInitialized();
        return _deviceInfo;
    }

    /// <summary>Attempts GPU-accelerated C[M,N] (+)= op(A) @ op(B). Returns false if CPU SIMD should execute it.</summary>
    public static bool TrySgemm(int mode, float[] a, float[] b, float[] c, int m, int n, int k, bool zeroC)
    {
        if (!EnableGpuOffload) return false;
        long ops = (long)m * n * k;
        if (ops < MinGpuOpsThreshold || m <= 0 || n <= 0 || k <= 0) return false;

        EnsureInitialized();
        var backend = _activeBackend;
        if (backend is null) return false;

        try
        {
            return backend.TrySgemm(mode, a, b, c, m, n, k, zeroC);
        }
        catch
        {
            return false;
        }
    }

    private static void EnsureInitialized()
    {
        if (_initialized) return;
        lock (InitLock)
        {
            if (_initialized) return;
            _initialized = true;

            var vkDevices = VulkanComputeBackend.EnumerateDeviceNames();

            // 1. Prefer native NVIDIA CUDA + cuBLAS (zero-overhead native FP32/TF32 GEMM)
            if (CudaCuBlasBackend.TryCreate(out var cudaBackend, out string cudaName))
            {
                _activeBackend = cudaBackend;
                _deviceInfo = new NativeComputeDeviceInfo
                {
                    Kind = NativeComputeKind.CudaCuBlas,
                    DeviceName = cudaName,
                    DriverDetail = "Native CUDA + cuBLAS P/Invoke (Zero Python)",
                    DetectedVulkanDevices = vkDevices
                };
                return;
            }

            // 2. Next prefer Khronos Vulkan 1.1+ Compute (AMD Radeon / Intel Arc / NVIDIA without CUDA Toolkit)
            if (VulkanComputeBackend.TryCreate(out var vkBackend, out string vkName))
            {
                _activeBackend = vkBackend;
                _deviceInfo = new NativeComputeDeviceInfo
                {
                    Kind = NativeComputeKind.VulkanCompute,
                    DeviceName = vkName,
                    DriverDetail = "Native Vulkan 1.1 Compute SPIR-V (Zero Python)",
                    DetectedVulkanDevices = vkDevices
                };
                return;
            }

            // 3. Fallback: multi-threaded AVX2/FMA SIMD on CPU
            string cpuTag = (System.Runtime.Intrinsics.X86.Avx2.IsSupported && System.Runtime.Intrinsics.X86.Fma.IsSupported)
                ? $"CPU AVX2+FMA ({Environment.ProcessorCount}T)"
                : $"CPU SIMD ({Environment.ProcessorCount}T)";
            _deviceInfo = new NativeComputeDeviceInfo
            {
                Kind = NativeComputeKind.CpuSimd,
                DeviceName = cpuTag,
                DriverDetail = vkDevices.Count > 0
                    ? $"No discrete/integrated Vulkan compute GPU active (found: {string.Join(", ", vkDevices)})"
                    : "Pure .NET 10 SIMD (Zero Python)",
                DetectedVulkanDevices = vkDevices
            };
        }
    }

    private interface INativeGemmBackend : IDisposable
    {
        // mode: 0 = NN (A[M,K] @ B[K,N]), 1 = NT (A[M,K] @ B[N,K]^T), 2 = TN (A[K,M]^T @ B[K,N])
        bool TrySgemm(int mode, float[] a, float[] b, float[] c, int m, int n, int k, bool zeroC);
    }

    // ==================== 1. NATIVE NVIDIA CUDA + cuBLAS DIRECT P/INVOKE ====================

    private sealed class CudaCuBlasBackend : INativeGemmBackend
    {
        private const int CublasOpN = 0;
        private const int CublasOpT = 1;

        private readonly object _sync = new();
        private readonly IntPtr _cudaLib;
        private readonly IntPtr _blasLib;
        private readonly IntPtr _cuCtx;
        private readonly IntPtr _blasHandle;

        private readonly delegate* unmanaged[Cdecl]<ulong*, nuint, int> _cuMemAlloc;
        private readonly delegate* unmanaged[Cdecl]<ulong, int> _cuMemFree;
        private readonly delegate* unmanaged[Cdecl]<ulong, void*, nuint, int> _cuMemcpyHtoD;
        private readonly delegate* unmanaged[Cdecl]<void*, ulong, nuint, int> _cuMemcpyDtoH;
        private readonly delegate* unmanaged[Cdecl]<int> _cuCtxSynchronize;
        private readonly delegate* unmanaged[Cdecl]<IntPtr, int, int, int, int, int, float*, ulong, int, ulong, int, float*, ulong, int, int> _cublasSgemm;

        private ulong _devA, _devB, _devC;
        private nuint _capA, _capB, _capC;

        private CudaCuBlasBackend(
            IntPtr cudaLib, IntPtr blasLib, IntPtr cuCtx, IntPtr blasHandle,
            delegate* unmanaged[Cdecl]<ulong*, nuint, int> cuMemAlloc,
            delegate* unmanaged[Cdecl]<ulong, int> cuMemFree,
            delegate* unmanaged[Cdecl]<ulong, void*, nuint, int> cuMemcpyHtoD,
            delegate* unmanaged[Cdecl]<void*, ulong, nuint, int> cuMemcpyDtoH,
            delegate* unmanaged[Cdecl]<int> cuCtxSynchronize,
            delegate* unmanaged[Cdecl]<IntPtr, int, int, int, int, int, float*, ulong, int, ulong, int, float*, ulong, int, int> cublasSgemm)
        {
            _cudaLib = cudaLib; _blasLib = blasLib; _cuCtx = cuCtx; _blasHandle = blasHandle;
            _cuMemAlloc = cuMemAlloc; _cuMemFree = cuMemFree;
            _cuMemcpyHtoD = cuMemcpyHtoD; _cuMemcpyDtoH = cuMemcpyDtoH;
            _cuCtxSynchronize = cuCtxSynchronize; _cublasSgemm = cublasSgemm;
        }

        public static bool TryCreate(out CudaCuBlasBackend? backend, out string deviceName)
        {
            backend = null;
            deviceName = "";

            string[] cudaNames = OperatingSystem.IsWindows() ? ["nvcuda.dll"] : ["libcuda.so.1", "libcuda.so"];
            string[] blasNames = OperatingSystem.IsWindows()
                ? ["cublas64_12.dll", "cublas64_11.dll"]
                : ["libcublas.so.12", "libcublas.so.11", "libcublas.so"];

            if (!TryLoadAny(cudaNames, out IntPtr cudaLib)) return false;
            if (!TryLoadAny(blasNames, out IntPtr blasLib)) { NativeLibrary.Free(cudaLib); return false; }

            try
            {
                var cuInit = (delegate* unmanaged[Cdecl]<uint, int>)NativeLibrary.GetExport(cudaLib, "cuInit");
                var cuDeviceGetCount = (delegate* unmanaged[Cdecl]<int*, int>)NativeLibrary.GetExport(cudaLib, "cuDeviceGetCount");
                var cuDeviceGet = (delegate* unmanaged[Cdecl]<int*, int, int>)NativeLibrary.GetExport(cudaLib, "cuDeviceGet");
                var cuDeviceGetName = (delegate* unmanaged[Cdecl]<byte*, int, int, int>)NativeLibrary.GetExport(cudaLib, "cuDeviceGetName");
                var cuCtxCreate = (delegate* unmanaged[Cdecl]<IntPtr*, uint, int, int>)NativeLibrary.GetExport(cudaLib, "cuCtxCreate_v2");
                var cuMemAlloc = (delegate* unmanaged[Cdecl]<ulong*, nuint, int>)NativeLibrary.GetExport(cudaLib, "cuMemAlloc_v2");
                var cuMemFree = (delegate* unmanaged[Cdecl]<ulong, int>)NativeLibrary.GetExport(cudaLib, "cuMemFree_v2");
                var cuMemcpyHtoD = (delegate* unmanaged[Cdecl]<ulong, void*, nuint, int>)NativeLibrary.GetExport(cudaLib, "cuMemcpyHtoD_v2");
                var cuMemcpyDtoH = (delegate* unmanaged[Cdecl]<void*, ulong, nuint, int>)NativeLibrary.GetExport(cudaLib, "cuMemcpyDtoH_v2");
                var cuCtxSync = (delegate* unmanaged[Cdecl]<int>)NativeLibrary.GetExport(cudaLib, "cuCtxSynchronize");

                var blasCreate = (delegate* unmanaged[Cdecl]<IntPtr*, int>)NativeLibrary.GetExport(blasLib, "cublasCreate_v2");
                var blasSgemm = (delegate* unmanaged[Cdecl]<IntPtr, int, int, int, int, int, float*, ulong, int, ulong, int, float*, ulong, int, int>)NativeLibrary.GetExport(blasLib, "cublasSgemm_v2");

                int count = 0, dev = 0;
                if (cuInit(0) != 0 || cuDeviceGetCount(&count) != 0 || count <= 0 || cuDeviceGet(&dev, 0) != 0)
                    return false;

                byte* nameBuf = stackalloc byte[256];
                if (cuDeviceGetName(nameBuf, 256, dev) == 0)
                    deviceName = Marshal.PtrToStringUTF8((IntPtr)nameBuf) ?? "NVIDIA CUDA GPU";
                else
                    deviceName = "NVIDIA CUDA GPU";

                IntPtr ctx = IntPtr.Zero, blas = IntPtr.Zero;
                if (cuCtxCreate(&ctx, 0, dev) != 0 || ctx == IntPtr.Zero) return false;
                if (blasCreate(&blas) != 0 || blas == IntPtr.Zero) return false;

                backend = new CudaCuBlasBackend(cudaLib, blasLib, ctx, blas, cuMemAlloc, cuMemFree, cuMemcpyHtoD, cuMemcpyDtoH, cuCtxSync, blasSgemm);
                return true;
            }
            catch
            {
                NativeLibrary.Free(blasLib);
                NativeLibrary.Free(cudaLib);
                return false;
            }
        }

        private bool EnsureCapacity(ref ulong ptr, ref nuint cap, nuint needed)
        {
            if (cap >= needed && ptr != 0) return true;
            if (ptr != 0) { _cuMemFree(ptr); ptr = 0; cap = 0; }
            nuint alloc = Math.Max(needed, 4 * 1024 * 1024);
            ulong next = 0;
            if (_cuMemAlloc(&next, alloc) != 0 || next == 0) return false;
            ptr = next; cap = alloc;
            return true;
        }

        public bool TrySgemm(int mode, float[] a, float[] b, float[] c, int m, int n, int k, bool zeroC)
        {
            nuint bytesA = (nuint)((long)(mode == 2 ? k * m : m * k) * sizeof(float));
            nuint bytesB = (nuint)((long)(mode == 1 ? n * k : k * n) * sizeof(float));
            nuint bytesC = (nuint)((long)m * n * sizeof(float));

            lock (_sync)
            {
                if (!EnsureCapacity(ref _devA, ref _capA, bytesA) ||
                    !EnsureCapacity(ref _devB, ref _capB, bytesB) ||
                    !EnsureCapacity(ref _devC, ref _capC, bytesC))
                    return false;

                fixed (float* pA = a)
                fixed (float* pB = b)
                fixed (float* pC = c)
                {
                    if (_cuMemcpyHtoD(_devA, pA, bytesA) != 0) return false;
                    if (_cuMemcpyHtoD(_devB, pB, bytesB) != 0) return false;
                    if (!zeroC && _cuMemcpyHtoD(_devC, pC, bytesC) != 0) return false;

                    // Row-major C[m,n] = opA(A) @ opB(B)  <=>  Col-major C^T[n,m] = opB(B)^T @ opA(A)^T
                    float alpha = 1f;
                    float beta = zeroC ? 0f : 1f;
                    int status = mode switch
                    {
                        0 => _cublasSgemm(_blasHandle, CublasOpN, CublasOpN, n, m, k, &alpha, _devB, n, _devA, k, &beta, _devC, n),
                        1 => _cublasSgemm(_blasHandle, CublasOpT, CublasOpN, n, m, k, &alpha, _devB, k, _devA, k, &beta, _devC, n),
                        _ => _cublasSgemm(_blasHandle, CublasOpN, CublasOpT, n, m, k, &alpha, _devB, n, _devA, m, &beta, _devC, n)
                    };
                    if (status != 0) return false;
                    if (_cuCtxSynchronize() != 0) return false;
                    return _cuMemcpyDtoH(pC, _devC, bytesC) == 0;
                }
            }
        }

        public void Dispose()
        {
            if (_devA != 0) _cuMemFree(_devA);
            if (_devB != 0) _cuMemFree(_devB);
            if (_devC != 0) _cuMemFree(_devC);
            if (_blasLib != IntPtr.Zero) NativeLibrary.Free(_blasLib);
            if (_cudaLib != IntPtr.Zero) NativeLibrary.Free(_cudaLib);
        }
    }

    // ==================== 2. NATIVE KHRONOS VULKAN 1.1 COMPUTE + PURE-C# SPIR-V 1.3 ====================

    /// <summary>
    /// Pure-C# SPIR-V 1.3 binary compute shader emitter for FP32 SGEMM (NN / NT / TN).
    /// Produces spec-compliant SPIR-V bytecode with zero glslang / shaderc / NuGet dependencies!
    /// </summary>
    public static class SpirvSgemmBuilder
    {
        // SPIR-V 1.3 Magic & Opcodes
        public const uint SpirvMagic = 0x07230203u;
        private const uint SpirvVersion13 = 0x00010300u;

        /// <summary>Builds a valid SPIR-V 1.3 compute shader binary for C[m,n] (+)= op(A) @ op(B) with WorkgroupSize=(16,16,1).</summary>
        public static uint[] BuildSgemmComputeShader(int mode)
        {
            // Layout:
            //   set=0, binding=0: buffer A { float data[]; }
            //   set=0, binding=1: buffer B { float data[]; }
            //   set=0, binding=2: buffer C { float data[]; }
            //   PushConstant: struct { uint M, uint N, uint K, uint accum; }
            // GlobalInvocationId.x = col (j in 0..N), GlobalInvocationId.y = row (i in 0..M)
            var words = new List<uint>(256);
            uint nextId = 1;
            uint Id() => nextId++;

            // Reserve IDs
            uint idExtGlsl = Id();
            uint idVoid = Id();
            uint idFnVoid = Id();
            uint idU32 = Id();
            uint idF32 = Id();
            uint idBool = Id();
            uint idVec3U32 = Id();
            uint idPtrInputVec3U32 = Id();
            uint idPtrInputU32 = Id();
            uint idVarGlId = Id();

            uint idRtArrF32 = Id();
            uint idBufStruct = Id();
            uint idPtrSbStruct = Id();
            uint idPtrSbF32 = Id();
            uint idVarA = Id();
            uint idVarB = Id();
            uint idVarC = Id();

            uint idPcStruct = Id();
            uint idPtrPcStruct = Id();
            uint idPtrPcU32 = Id();
            uint idVarPc = Id();

            uint idPtrFnF32 = Id();
            uint idPtrFnU32 = Id();

            uint idConst0U = Id();
            uint idConst1U = Id();
            uint idConst2U = Id();
            uint idConst3U = Id();
            uint idConst0F = Id();

            uint idMain = Id();

            // Local IDs inside main
            uint idEntryLbl = Id();
            uint idVarSum = Id();
            uint idVarP = Id();
            uint idPtrCol = Id(); uint idCol = Id();
            uint idPtrRow = Id(); uint idRow = Id();
            uint idPtrM = Id(); uint idM = Id();
            uint idPtrN = Id(); uint idN = Id();
            uint idPtrK = Id(); uint idK = Id();
            uint idPtrAcc = Id(); uint idAcc = Id();
            uint idRowLtM = Id(); uint idColLtN = Id(); uint idInBounds = Id();

            uint idLblCompute = Id();
            uint idLblExit = Id();
            uint idLblLoopHdr = Id();
            uint idLblLoopBody = Id();
            uint idLblLoopCont = Id();
            uint idLblLoopExit = Id();
            uint idLblAccum = Id();
            uint idLblStore = Id();

            uint idPVal = Id(); uint idPLtK = Id();
            uint idIdxA = Id(); uint idPtrAElem = Id(); uint idValA = Id();
            uint idIdxB = Id(); uint idPtrBElem = Id(); uint idValB = Id();
            uint idMulAB = Id(); uint idSumCur = Id(); uint idSumNew = Id();
            uint idPNext = Id();
            uint idMulA0 = Id(); uint idMulB0 = Id();

            uint idIdxC = Id(); uint idMulC0 = Id();
            uint idPtrCElem = Id();
            uint idIsAccum = Id();
            uint idOldC = Id(); uint idSumLoaded = Id(); uint idSumAdded = Id();
            uint idFinalSum = Id();

            static void Emit(List<uint> w, ushort op, params uint[] args)
            {
                w.Add(((uint)(args.Length + 1) << 16) | op);
                foreach (uint a in args) w.Add(a);
            }

            static uint[] EncodeStr(string s)
            {
                byte[] b = Encoding.UTF8.GetBytes(s);
                int wc = (b.Length + 4) / 4;
                uint[] res = new uint[wc];
                for (int i = 0; i < b.Length; i++) res[i / 4] |= (uint)b[i] << ((i % 4) * 8);
                return res;
            }

            // Header (5 words; word 3 = idBound filled at end)
            words.Add(SpirvMagic);
            words.Add(SpirvVersion13);
            words.Add(0u);
            words.Add(0u); // patched below
            words.Add(0u);

            // OpCapability Shader (17)
            Emit(words, 17, 1);
            // OpExtInstImport "GLSL.std.450" (11)
            {
                uint[] s = EncodeStr("GLSL.std.450");
                var args = new uint[1 + s.Length]; args[0] = idExtGlsl; Array.Copy(s, 0, args, 1, s.Length);
                Emit(words, 11, args);
            }
            // OpMemoryModel Logical GLSL450 (14)
            Emit(words, 14, 0, 1);
            // OpEntryPoint GLCompute %main "main" %gl_GlobalInvocationID (15)
            {
                uint[] s = EncodeStr("main");
                var args = new uint[3 + s.Length];
                args[0] = 5; // GLCompute
                args[1] = idMain;
                Array.Copy(s, 0, args, 2, s.Length);
                args[2 + s.Length] = idVarGlId;
                Emit(words, 15, args);
            }
            // OpExecutionMode %main LocalSize 16 16 1 (16)
            Emit(words, 16, idMain, 17, 16, 16, 1);

            // Decorations (71 = OpDecorate, 72 = OpMemberDecorate)
            Emit(words, 71, idVarGlId, 11, 28); // BuiltIn GlobalInvocationId
            Emit(words, 71, idRtArrF32, 6, 4);  // ArrayStride 4
            Emit(words, 72, idBufStruct, 0, 35, 0); // Offset 0
            Emit(words, 71, idBufStruct, 2);    // Block
            Emit(words, 71, idVarA, 34, 0); Emit(words, 71, idVarA, 33, 0); // DescriptorSet 0, Binding 0
            Emit(words, 71, idVarB, 34, 0); Emit(words, 71, idVarB, 33, 1); // DescriptorSet 0, Binding 1
            Emit(words, 71, idVarC, 34, 0); Emit(words, 71, idVarC, 33, 2); // DescriptorSet 0, Binding 2
            Emit(words, 72, idPcStruct, 0, 35, 0);
            Emit(words, 72, idPcStruct, 1, 35, 4);
            Emit(words, 72, idPcStruct, 2, 35, 8);
            Emit(words, 72, idPcStruct, 3, 35, 12);
            Emit(words, 71, idPcStruct, 2);     // Block

            // Types & Constants
            Emit(words, 19, idVoid);                        // OpTypeVoid
            Emit(words, 33, idFnVoid, idVoid);              // OpTypeFunction
            Emit(words, 21, idU32, 32, 0);                  // OpTypeInt 32 unsigned
            Emit(words, 22, idF32, 32);                     // OpTypeFloat 32
            Emit(words, 20, idBool);                        // OpTypeBool
            Emit(words, 23, idVec3U32, idU32, 3);           // OpTypeVector uvec3
            Emit(words, 32, idPtrInputVec3U32, 1, idVec3U32); // Input ptr
            Emit(words, 32, idPtrInputU32, 1, idU32);
            Emit(words, 59, idPtrInputVec3U32, idVarGlId, 1); // OpVariable Input

            Emit(words, 29, idRtArrF32, idF32);             // OpTypeRuntimeArray
            Emit(words, 30, idBufStruct, idRtArrF32);       // OpTypeStruct
            Emit(words, 32, idPtrSbStruct, 12, idBufStruct); // StorageBuffer (12)
            Emit(words, 32, idPtrSbF32, 12, idF32);
            Emit(words, 59, idPtrSbStruct, idVarA, 12);
            Emit(words, 59, idPtrSbStruct, idVarB, 12);
            Emit(words, 59, idPtrSbStruct, idVarC, 12);

            Emit(words, 30, idPcStruct, idU32, idU32, idU32, idU32);
            Emit(words, 32, idPtrPcStruct, 9, idPcStruct);  // PushConstant (9)
            Emit(words, 32, idPtrPcU32, 9, idU32);
            Emit(words, 59, idPtrPcStruct, idVarPc, 9);

            Emit(words, 32, idPtrFnF32, 7, idF32);          // Function (7)
            Emit(words, 32, idPtrFnU32, 7, idU32);

            Emit(words, 43, idU32, idConst0U, 0);
            Emit(words, 43, idU32, idConst1U, 1);
            Emit(words, 43, idU32, idConst2U, 2);
            Emit(words, 43, idU32, idConst3U, 3);
            Emit(words, 43, idF32, idConst0F, 0);

            // OpFunction %void %main None %fnVoid (54)
            Emit(words, 54, idVoid, idMain, 0, idFnVoid);
            Emit(words, 248, idEntryLbl);                   // OpLabel
            Emit(words, 59, idPtrFnF32, idVarSum, 7);       // float sum
            Emit(words, 59, idPtrFnU32, idVarP, 7);         // uint p

            // col = gl_GlobalInvocationID.x; row = gl_GlobalInvocationID.y;
            Emit(words, 65, idPtrInputU32, idPtrCol, idVarGlId, idConst0U); // OpAccessChain
            Emit(words, 61, idU32, idCol, idPtrCol);
            Emit(words, 65, idPtrInputU32, idPtrRow, idVarGlId, idConst1U);
            Emit(words, 61, idU32, idRow, idPtrRow);

            // Load M, N, K, accum from PushConstant
            Emit(words, 65, idPtrPcU32, idPtrM, idVarPc, idConst0U); Emit(words, 61, idU32, idM, idPtrM);
            Emit(words, 65, idPtrPcU32, idPtrN, idVarPc, idConst1U); Emit(words, 61, idU32, idN, idPtrN);
            Emit(words, 65, idPtrPcU32, idPtrK, idVarPc, idConst2U); Emit(words, 61, idU32, idK, idPtrK);
            Emit(words, 65, idPtrPcU32, idPtrAcc, idVarPc, idConst3U); Emit(words, 61, idU32, idAcc, idPtrAcc);

            // Bounds check: row < M && col < N
            Emit(words, 176, idBool, idRowLtM, idRow, idM); // OpULessThan
            Emit(words, 176, idBool, idColLtN, idCol, idN);
            Emit(words, 167, idBool, idInBounds, idRowLtM, idColLtN); // OpLogicalAnd
            Emit(words, 247, idLblExit, 0);                 // OpSelectionMerge
            Emit(words, 250, idInBounds, idLblCompute, idLblExit); // OpBranchConditional

            // Compute block
            Emit(words, 248, idLblCompute);
            Emit(words, 62, idVarSum, idConst0F);           // sum = 0.0f
            Emit(words, 62, idVarP, idConst0U);             // p = 0u
            Emit(words, 249, idLblLoopHdr);                 // OpBranch

            // Loop header
            Emit(words, 248, idLblLoopHdr);
            Emit(words, 61, idU32, idPVal, idVarP);
            Emit(words, 176, idBool, idPLtK, idPVal, idK);
            Emit(words, 246, idLblLoopExit, idLblLoopCont, 0); // OpLoopMerge
            Emit(words, 250, idPLtK, idLblLoopBody, idLblLoopExit);

            // Loop body: sum += A[idxA] * B[idxB]
            Emit(words, 248, idLblLoopBody);
            if (mode == 0) // NN: A[row*K + p], B[p*N + col]
            {
                Emit(words, 132, idU32, idMulA0, idRow, idK); Emit(words, 128, idU32, idIdxA, idMulA0, idPVal);
                Emit(words, 132, idU32, idMulB0, idPVal, idN); Emit(words, 128, idU32, idIdxB, idMulB0, idCol);
            }
            else if (mode == 1) // NT: A[row*K + p], B[col*K + p]
            {
                Emit(words, 132, idU32, idMulA0, idRow, idK); Emit(words, 128, idU32, idIdxA, idMulA0, idPVal);
                Emit(words, 132, idU32, idMulB0, idCol, idK); Emit(words, 128, idU32, idIdxB, idMulB0, idPVal);
            }
            else // TN: A[p*M + row], B[p*N + col]
            {
                Emit(words, 132, idU32, idMulA0, idPVal, idM); Emit(words, 128, idU32, idIdxA, idMulA0, idRow);
                Emit(words, 132, idU32, idMulB0, idPVal, idN); Emit(words, 128, idU32, idIdxB, idMulB0, idCol);
            }
            Emit(words, 65, idPtrSbF32, idPtrAElem, idVarA, idConst0U, idIdxA);
            Emit(words, 61, idF32, idValA, idPtrAElem);
            Emit(words, 65, idPtrSbF32, idPtrBElem, idVarB, idConst0U, idIdxB);
            Emit(words, 61, idF32, idValB, idPtrBElem);
            Emit(words, 133, idF32, idMulAB, idValA, idValB); // OpFMul
            Emit(words, 61, idF32, idSumCur, idVarSum);
            Emit(words, 129, idF32, idSumNew, idSumCur, idMulAB); // OpFAdd
            Emit(words, 62, idVarSum, idSumNew);
            Emit(words, 249, idLblLoopCont);

            // Loop continue
            Emit(words, 248, idLblLoopCont);
            Emit(words, 128, idU32, idPNext, idPVal, idConst1U);
            Emit(words, 62, idVarP, idPNext);
            Emit(words, 249, idLblLoopHdr);

            // Loop exit -> optional accumulate + store C[row*N + col]
            Emit(words, 248, idLblLoopExit);
            Emit(words, 132, idU32, idMulC0, idRow, idN);
            Emit(words, 128, idU32, idIdxC, idMulC0, idCol);
            Emit(words, 65, idPtrSbF32, idPtrCElem, idVarC, idConst0U, idIdxC);

            Emit(words, 171, idBool, idIsAccum, idAcc, idConst0U); // OpINotEqual
            Emit(words, 247, idLblStore, 0);
            Emit(words, 250, idIsAccum, idLblAccum, idLblStore);

            Emit(words, 248, idLblAccum);
            Emit(words, 61, idF32, idOldC, idPtrCElem);
            Emit(words, 61, idF32, idSumLoaded, idVarSum);
            Emit(words, 129, idF32, idSumAdded, idSumLoaded, idOldC);
            Emit(words, 62, idVarSum, idSumAdded);
            Emit(words, 249, idLblStore);

            Emit(words, 248, idLblStore);
            Emit(words, 61, idF32, idFinalSum, idVarSum);
            Emit(words, 62, idPtrCElem, idFinalSum);
            Emit(words, 249, idLblExit);

            Emit(words, 248, idLblExit);
            Emit(words, 253); // OpReturn
            Emit(words, 56);  // OpFunctionEnd

            words[3] = nextId; // Patch Bound
            return words.ToArray();
        }
    }

    private sealed class VulkanComputeBackend : INativeGemmBackend
    {
        private const uint VkStructureTypeApplicationInfo = 0;
        private const uint VkStructureTypeInstanceCreateInfo = 1;
        private const uint VkStructureTypeDeviceQueueCreateInfo = 2;
        private const uint VkStructureTypeDeviceCreateInfo = 3;
        private const uint VkStructureTypeSubmitInfo = 4;
        private const uint VkStructureTypeMemoryAllocateInfo = 5;
        private const uint VkStructureTypeBufferCreateInfo = 12;
        private const uint VkStructureTypeShaderModuleCreateInfo = 16;
        private const uint VkStructureTypePipelineShaderStageCreateInfo = 18;
        private const uint VkStructureTypeComputePipelineCreateInfo = 29;
        private const uint VkStructureTypePipelineLayoutCreateInfo = 30;
        private const uint VkStructureTypeDescriptorSetLayoutCreateInfo = 32;
        private const uint VkStructureTypeDescriptorPoolCreateInfo = 33;
        private const uint VkStructureTypeDescriptorSetAllocateInfo = 34;
        private const uint VkStructureTypeWriteDescriptorSet = 35;
        private const uint VkStructureTypeCommandPoolCreateInfo = 39;
        private const uint VkStructureTypeCommandBufferAllocateInfo = 40;
        private const uint VkStructureTypeCommandBufferBeginInfo = 42;

        [StructLayout(LayoutKind.Sequential)] private struct VkAppInfo { public uint sType; public IntPtr pNext; public IntPtr pAppName; public uint appVer; public IntPtr pEngName; public uint engVer; public uint apiVer; }
        [StructLayout(LayoutKind.Sequential)] private struct VkInstCreateInfo { public uint sType; public IntPtr pNext; public uint flags; public VkAppInfo* pAppInfo; public uint enabledLayers; public IntPtr ppLayers; public uint enabledExts; public IntPtr ppExts; }
        [StructLayout(LayoutKind.Sequential)] private struct VkQueueCreateInfo { public uint sType; public IntPtr pNext; public uint flags; public uint queueFamilyIdx; public uint queueCount; public float* pPriorities; }
        [StructLayout(LayoutKind.Sequential)] private struct VkDevCreateInfo { public uint sType; public IntPtr pNext; public uint flags; public uint queueCreateInfoCount; public VkQueueCreateInfo* pQueueCreateInfos; public uint enabledLayers; public IntPtr ppLayers; public uint enabledExts; public IntPtr ppExts; public IntPtr pEnabledFeatures; }
        [StructLayout(LayoutKind.Sequential)] private struct VkQueueFamProps { public uint queueFlags; public uint queueCount; public uint timestampValidBits; public uint gW, gH, gD; }
        [StructLayout(LayoutKind.Sequential)] private struct VkMemType { public uint propertyFlags; public uint heapIndex; }
        [StructLayout(LayoutKind.Sequential)] private struct VkMemHeap { public ulong size; public uint flags; }
        [StructLayout(LayoutKind.Sequential)] private struct VkPhysMemProps { public uint memTypeCount; public fixed uint memTypesRaw[64]; public uint memHeapCount; public fixed ulong memHeapsRaw[32]; }
        [StructLayout(LayoutKind.Sequential)] private struct VkMemReqs { public ulong size; public ulong alignment; public uint memoryTypeBits; }
        [StructLayout(LayoutKind.Sequential)] private struct VkBufCreateInfo { public uint sType; public IntPtr pNext; public uint flags; public ulong size; public uint usage; public uint sharingMode; public uint qfCount; public IntPtr pQfs; }
        [StructLayout(LayoutKind.Sequential)] private struct VkMemAllocInfo { public uint sType; public IntPtr pNext; public ulong allocationSize; public uint memoryTypeIndex; }
        [StructLayout(LayoutKind.Sequential)] private struct VkShaderCreateInfo { public uint sType; public IntPtr pNext; public uint flags; public nuint codeSize; public uint* pCode; }
        [StructLayout(LayoutKind.Sequential)] private struct VkDescBinding { public uint binding; public uint descriptorType; public uint descriptorCount; public uint stageFlags; public IntPtr pImmSamplers; }
        [StructLayout(LayoutKind.Sequential)] private struct VkDescLayoutInfo { public uint sType; public IntPtr pNext; public uint flags; public uint bindingCount; public VkDescBinding* pBindings; }
        [StructLayout(LayoutKind.Sequential)] private struct VkPushRange { public uint stageFlags; public uint offset; public uint size; }
        [StructLayout(LayoutKind.Sequential)] private struct VkPipeLayoutInfo { public uint sType; public IntPtr pNext; public uint flags; public uint setLayoutCount; public ulong* pSetLayouts; public uint pushConstantRangeCount; public VkPushRange* pPushConstantRanges; }
        [StructLayout(LayoutKind.Sequential)] private struct VkStageInfo { public uint sType; public IntPtr pNext; public uint flags; public uint stage; public ulong module; public IntPtr pName; public IntPtr pSpec; }
        [StructLayout(LayoutKind.Sequential)] private struct VkComputePipeInfo { public uint sType; public IntPtr pNext; public uint flags; public VkStageInfo stage; public ulong layout; public ulong basePipelineHandle; public int basePipelineIndex; }
        [StructLayout(LayoutKind.Sequential)] private struct VkDescPoolSize { public uint type; public uint count; }
        [StructLayout(LayoutKind.Sequential)] private struct VkDescPoolInfo { public uint sType; public IntPtr pNext; public uint flags; public uint maxSets; public uint poolSizeCount; public VkDescPoolSize* pPoolSizes; }
        [StructLayout(LayoutKind.Sequential)] private struct VkDescAllocInfo { public uint sType; public IntPtr pNext; public ulong descriptorPool; public uint descriptorSetCount; public ulong* pSetLayouts; }
        [StructLayout(LayoutKind.Sequential)] private struct VkDescBufInfo { public ulong buffer; public ulong offset; public ulong range; }
        [StructLayout(LayoutKind.Sequential)] private struct VkWriteDescSet { public uint sType; public IntPtr pNext; public ulong dstSet; public uint dstBinding; public uint dstArrayElem; public uint descriptorCount; public uint descriptorType; public IntPtr pImgInfo; public VkDescBufInfo* pBufInfo; public IntPtr pTexelView; }
        [StructLayout(LayoutKind.Sequential)] private struct VkCmdPoolInfo { public uint sType; public IntPtr pNext; public uint flags; public uint queueFamilyIndex; }
        [StructLayout(LayoutKind.Sequential)] private struct VkCmdAllocInfo { public uint sType; public IntPtr pNext; public ulong commandPool; public uint level; public uint commandBufferCount; }
        [StructLayout(LayoutKind.Sequential)] private struct VkCmdBeginInfo { public uint sType; public IntPtr pNext; public uint flags; public IntPtr pInheritance; }
        [StructLayout(LayoutKind.Sequential)] private struct VkSubmitInfo { public uint sType; public IntPtr pNext; public uint waitCount; public IntPtr pWaitSems; public IntPtr pWaitStages; public uint cmdCount; public IntPtr* pCmdBufs; public uint sigCount; public IntPtr pSigSems; }
        [StructLayout(LayoutKind.Sequential)] private struct PushDims { public uint M, N, K, Accum; }

        private readonly object _sync = new();
        private readonly IntPtr _lib, _instance, _physDev, _device, _queue, _cmdBuf;
        private readonly ulong _descLayout, _pipeLayout, _descPool, _descSet, _cmdPool;
        private readonly ulong[] _pipelines = new ulong[3];
        private readonly ulong[] _shaders = new ulong[3];
        private readonly VkPhysMemProps _memProps;

        private ulong _bufA, _memA, _bufB, _memB, _bufC, _memC;
        private ulong _capA, _capB, _capC;
        private void* _mapA, _mapB, _mapC;

        // Cached function pointers
        private readonly delegate* unmanaged<IntPtr, VkBufCreateInfo*, IntPtr, ulong*, int> _vkCreateBuffer;
        private readonly delegate* unmanaged<IntPtr, ulong, IntPtr, void> _vkDestroyBuffer;
        private readonly delegate* unmanaged<IntPtr, ulong, VkMemReqs*, void> _vkGetBufferMemoryRequirements;
        private readonly delegate* unmanaged<IntPtr, VkMemAllocInfo*, IntPtr, ulong*, int> _vkAllocateMemory;
        private readonly delegate* unmanaged<IntPtr, ulong, IntPtr, void> _vkFreeMemory;
        private readonly delegate* unmanaged<IntPtr, ulong, ulong, ulong, int> _vkBindBufferMemory;
        private readonly delegate* unmanaged<IntPtr, ulong, ulong, ulong, uint, void**, int> _vkMapMemory;
        private readonly delegate* unmanaged<IntPtr, ulong, void> _vkUnmapMemory;
        private readonly delegate* unmanaged<IntPtr, uint, VkWriteDescSet*, uint, IntPtr, void> _vkUpdateDescriptorSets;
        private readonly delegate* unmanaged<IntPtr, uint, int> _vkResetCommandBuffer;
        private readonly delegate* unmanaged<IntPtr, VkCmdBeginInfo*, int> _vkBeginCommandBuffer;
        private readonly delegate* unmanaged<IntPtr, int> _vkEndCommandBuffer;
        private readonly delegate* unmanaged<IntPtr, uint, ulong, void> _vkCmdBindPipeline;
        private readonly delegate* unmanaged<IntPtr, uint, ulong, uint, uint, ulong*, uint, IntPtr, void> _vkCmdBindDescriptorSets;
        private readonly delegate* unmanaged<IntPtr, ulong, uint, uint, uint, void*, void> _vkCmdPushConstants;
        private readonly delegate* unmanaged<IntPtr, uint, uint, uint, void> _vkCmdDispatch;
        private readonly delegate* unmanaged<IntPtr, uint, VkSubmitInfo*, ulong, int> _vkQueueSubmit;
        private readonly delegate* unmanaged<IntPtr, int> _vkQueueWaitIdle;

        private VulkanComputeBackend(
            IntPtr lib, IntPtr instance, IntPtr physDev, IntPtr device, IntPtr queue, IntPtr cmdBuf,
            ulong descLayout, ulong pipeLayout, ulong descPool, ulong descSet, ulong cmdPool,
            ulong[] pipelines, ulong[] shaders, VkPhysMemProps memProps)
        {
            _lib = lib; _instance = instance; _physDev = physDev; _device = device; _queue = queue; _cmdBuf = cmdBuf;
            _descLayout = descLayout; _pipeLayout = pipeLayout; _descPool = descPool; _descSet = descSet; _cmdPool = cmdPool;
            _pipelines = pipelines; _shaders = shaders; _memProps = memProps;

            _vkCreateBuffer = (delegate* unmanaged<IntPtr, VkBufCreateInfo*, IntPtr, ulong*, int>)NativeLibrary.GetExport(lib, "vkCreateBuffer");
            _vkDestroyBuffer = (delegate* unmanaged<IntPtr, ulong, IntPtr, void>)NativeLibrary.GetExport(lib, "vkDestroyBuffer");
            _vkGetBufferMemoryRequirements = (delegate* unmanaged<IntPtr, ulong, VkMemReqs*, void>)NativeLibrary.GetExport(lib, "vkGetBufferMemoryRequirements");
            _vkAllocateMemory = (delegate* unmanaged<IntPtr, VkMemAllocInfo*, IntPtr, ulong*, int>)NativeLibrary.GetExport(lib, "vkAllocateMemory");
            _vkFreeMemory = (delegate* unmanaged<IntPtr, ulong, IntPtr, void>)NativeLibrary.GetExport(lib, "vkFreeMemory");
            _vkBindBufferMemory = (delegate* unmanaged<IntPtr, ulong, ulong, ulong, int>)NativeLibrary.GetExport(lib, "vkBindBufferMemory");
            _vkMapMemory = (delegate* unmanaged<IntPtr, ulong, ulong, ulong, uint, void**, int>)NativeLibrary.GetExport(lib, "vkMapMemory");
            _vkUnmapMemory = (delegate* unmanaged<IntPtr, ulong, void>)NativeLibrary.GetExport(lib, "vkUnmapMemory");
            _vkUpdateDescriptorSets = (delegate* unmanaged<IntPtr, uint, VkWriteDescSet*, uint, IntPtr, void>)NativeLibrary.GetExport(lib, "vkUpdateDescriptorSets");
            _vkResetCommandBuffer = (delegate* unmanaged<IntPtr, uint, int>)NativeLibrary.GetExport(lib, "vkResetCommandBuffer");
            _vkBeginCommandBuffer = (delegate* unmanaged<IntPtr, VkCmdBeginInfo*, int>)NativeLibrary.GetExport(lib, "vkBeginCommandBuffer");
            _vkEndCommandBuffer = (delegate* unmanaged<IntPtr, int>)NativeLibrary.GetExport(lib, "vkEndCommandBuffer");
            _vkCmdBindPipeline = (delegate* unmanaged<IntPtr, uint, ulong, void>)NativeLibrary.GetExport(lib, "vkCmdBindPipeline");
            _vkCmdBindDescriptorSets = (delegate* unmanaged<IntPtr, uint, ulong, uint, uint, ulong*, uint, IntPtr, void>)NativeLibrary.GetExport(lib, "vkCmdBindDescriptorSets");
            _vkCmdPushConstants = (delegate* unmanaged<IntPtr, ulong, uint, uint, uint, void*, void>)NativeLibrary.GetExport(lib, "vkCmdPushConstants");
            _vkCmdDispatch = (delegate* unmanaged<IntPtr, uint, uint, uint, void>)NativeLibrary.GetExport(lib, "vkCmdDispatch");
            _vkQueueSubmit = (delegate* unmanaged<IntPtr, uint, VkSubmitInfo*, ulong, int>)NativeLibrary.GetExport(lib, "vkQueueSubmit");
            _vkQueueWaitIdle = (delegate* unmanaged<IntPtr, int>)NativeLibrary.GetExport(lib, "vkQueueWaitIdle");
        }

        private static string[] GetVulkanLibNames() =>
            OperatingSystem.IsWindows() ? ["vulkan-1.dll"] :
            OperatingSystem.IsMacOS() ? ["libMoltenVK.dylib", "libvulkan.1.dylib"] :
            ["libvulkan.so.1", "libvulkan.so"];

        public static List<string> EnumerateDeviceNames()
        {
            var names = new List<string>();
            if (!TryLoadAny(GetVulkanLibNames(), out IntPtr lib)) return names;
            IntPtr inst = IntPtr.Zero;
            try
            {
                var vkCreateInstance = (delegate* unmanaged<VkInstCreateInfo*, IntPtr, IntPtr*, int>)NativeLibrary.GetExport(lib, "vkCreateInstance");
                var vkDestroyInstance = (delegate* unmanaged<IntPtr, IntPtr, void>)NativeLibrary.GetExport(lib, "vkDestroyInstance");
                var vkEnumPhys = (delegate* unmanaged<IntPtr, uint*, IntPtr*, int>)NativeLibrary.GetExport(lib, "vkEnumeratePhysicalDevices");
                var vkGetProps = (delegate* unmanaged<IntPtr, byte*, void>)NativeLibrary.GetExport(lib, "vkGetPhysicalDeviceProperties");

                var app = new VkAppInfo { sType = VkStructureTypeApplicationInfo, apiVer = (1u << 22) | (1u << 12) };
                var ci = new VkInstCreateInfo { sType = VkStructureTypeInstanceCreateInfo, pAppInfo = &app };
                if (vkCreateInstance(&ci, IntPtr.Zero, &inst) != 0 || inst == IntPtr.Zero) return names;

                uint count = 0;
                if (vkEnumPhys(inst, &count, null) == 0 && count > 0)
                {
                    IntPtr* devs = stackalloc IntPtr[(int)Math.Min(count, 16u)];
                    uint fetch = Math.Min(count, 16u);
                    if (vkEnumPhys(inst, &fetch, devs) == 0)
                    {
                        byte* props = stackalloc byte[1024];
                        for (uint i = 0; i < fetch; i++)
                        {
                            vkGetProps(devs[i], props);
                            // VkPhysicalDeviceProperties: deviceType at offset 16 (uint), deviceName at offset 20 (char[256])
                            uint devType = *(uint*)(props + 16);
                            string dName = Marshal.PtrToStringUTF8((IntPtr)(props + 20)) ?? "Vulkan Device";
                            string kind = devType switch { 2 => "Discrete", 1 => "Integrated", 3 => "Virtual", 4 => "CPU", _ => "Other" };
                            names.Add($"{dName} ({kind})");
                        }
                    }
                }
                vkDestroyInstance(inst, IntPtr.Zero);
            }
            catch { }
            finally
            {
                NativeLibrary.Free(lib);
            }
            return names;
        }

        public static bool TryCreate(out VulkanComputeBackend? backend, out string deviceName)
        {
            backend = null;
            deviceName = "";
            if (!TryLoadAny(GetVulkanLibNames(), out IntPtr lib)) return false;

            try
            {
                var vkCreateInstance = (delegate* unmanaged<VkInstCreateInfo*, IntPtr, IntPtr*, int>)NativeLibrary.GetExport(lib, "vkCreateInstance");
                var vkEnumPhys = (delegate* unmanaged<IntPtr, uint*, IntPtr*, int>)NativeLibrary.GetExport(lib, "vkEnumeratePhysicalDevices");
                var vkGetProps = (delegate* unmanaged<IntPtr, byte*, void>)NativeLibrary.GetExport(lib, "vkGetPhysicalDeviceProperties");
                var vkGetQFam = (delegate* unmanaged<IntPtr, uint*, VkQueueFamProps*, void>)NativeLibrary.GetExport(lib, "vkGetPhysicalDeviceQueueFamilyProperties");
                var vkGetMemProps = (delegate* unmanaged<IntPtr, VkPhysMemProps*, void>)NativeLibrary.GetExport(lib, "vkGetPhysicalDeviceMemoryProperties");
                var vkCreateDevice = (delegate* unmanaged<IntPtr, VkDevCreateInfo*, IntPtr, IntPtr*, int>)NativeLibrary.GetExport(lib, "vkCreateDevice");
                var vkGetQueue = (delegate* unmanaged<IntPtr, uint, uint, IntPtr*, void>)NativeLibrary.GetExport(lib, "vkGetDeviceQueue");
                var vkCreateShader = (delegate* unmanaged<IntPtr, VkShaderCreateInfo*, IntPtr, ulong*, int>)NativeLibrary.GetExport(lib, "vkCreateShaderModule");
                var vkCreateDescLayout = (delegate* unmanaged<IntPtr, VkDescLayoutInfo*, IntPtr, ulong*, int>)NativeLibrary.GetExport(lib, "vkCreateDescriptorSetLayout");
                var vkCreatePipeLayout = (delegate* unmanaged<IntPtr, VkPipeLayoutInfo*, IntPtr, ulong*, int>)NativeLibrary.GetExport(lib, "vkCreatePipelineLayout");
                var vkCreateCompPipes = (delegate* unmanaged<IntPtr, ulong, uint, VkComputePipeInfo*, IntPtr, ulong*, int>)NativeLibrary.GetExport(lib, "vkCreateComputePipelines");
                var vkCreateDescPool = (delegate* unmanaged<IntPtr, VkDescPoolInfo*, IntPtr, ulong*, int>)NativeLibrary.GetExport(lib, "vkCreateDescriptorPool");
                var vkAllocDescSets = (delegate* unmanaged<IntPtr, VkDescAllocInfo*, ulong*, int>)NativeLibrary.GetExport(lib, "vkAllocateDescriptorSets");
                var vkCreateCmdPool = (delegate* unmanaged<IntPtr, VkCmdPoolInfo*, IntPtr, ulong*, int>)NativeLibrary.GetExport(lib, "vkCreateCommandPool");
                var vkAllocCmdBufs = (delegate* unmanaged<IntPtr, VkCmdAllocInfo*, IntPtr*, int>)NativeLibrary.GetExport(lib, "vkAllocateCommandBuffers");

                var app = new VkAppInfo { sType = VkStructureTypeApplicationInfo, apiVer = (1u << 22) | (1u << 12) };
                var instInfo = new VkInstCreateInfo { sType = VkStructureTypeInstanceCreateInfo, pAppInfo = &app };
                IntPtr inst = IntPtr.Zero;
                if (vkCreateInstance(&instInfo, IntPtr.Zero, &inst) != 0 || inst == IntPtr.Zero) return false;

                uint devCount = 0;
                if (vkEnumPhys(inst, &devCount, null) != 0 || devCount == 0) return false;
                IntPtr* physDevs = stackalloc IntPtr[(int)Math.Min(devCount, 16u)];
                uint fetch = Math.Min(devCount, 16u);
                if (vkEnumPhys(inst, &fetch, physDevs) != 0) return false;

                // Select best hardware GPU (Discrete > Integrated; skip CPU software emulators like llvmpipe/SwiftShader!)
                IntPtr chosenPhys = IntPtr.Zero;
                uint chosenType = 0;
                uint chosenQf = uint.MaxValue;
                byte* props = stackalloc byte[1024];

                for (uint i = 0; i < fetch; i++)
                {
                    vkGetProps(physDevs[i], props);
                    uint devType = *(uint*)(props + 16);
                    if (devType != 2 && devType != 1) continue; // Only Discrete(2) or Integrated(1) hardware GPUs

                    uint qCount = 0;
                    vkGetQFam(physDevs[i], &qCount, null);
                    if (qCount == 0) continue;
                    var qFams = new VkQueueFamProps[qCount];
                    fixed (VkQueueFamProps* pQ = qFams) vkGetQFam(physDevs[i], &qCount, pQ);

                    uint qfIdx = uint.MaxValue;
                    for (uint q = 0; q < qCount; q++)
                    {
                        if ((qFams[q].queueFlags & 0x00000002u) != 0) { qfIdx = q; break; } // VK_QUEUE_COMPUTE_BIT
                    }
                    if (qfIdx == uint.MaxValue) continue;

                    if (chosenPhys == IntPtr.Zero || (devType == 2 && chosenType != 2))
                    {
                        chosenPhys = physDevs[i];
                        chosenType = devType;
                        chosenQf = qfIdx;
                        deviceName = Marshal.PtrToStringUTF8((IntPtr)(props + 20)) ?? "Vulkan Compute GPU";
                    }
                }
                if (chosenPhys == IntPtr.Zero) return false;

                VkPhysMemProps memProps = default;
                vkGetMemProps(chosenPhys, &memProps);

                float prio = 1.0f;
                var qci = new VkQueueCreateInfo { sType = VkStructureTypeDeviceQueueCreateInfo, queueFamilyIdx = chosenQf, queueCount = 1, pPriorities = &prio };
                var dci = new VkDevCreateInfo { sType = VkStructureTypeDeviceCreateInfo, queueCreateInfoCount = 1, pQueueCreateInfos = &qci };
                IntPtr dev = IntPtr.Zero;
                if (vkCreateDevice(chosenPhys, &dci, IntPtr.Zero, &dev) != 0 || dev == IntPtr.Zero) return false;

                IntPtr queue = IntPtr.Zero;
                vkGetQueue(dev, chosenQf, 0, &queue);

                VkDescBinding* bindings = stackalloc VkDescBinding[3];
                for (uint b = 0; b < 3; b++)
                    bindings[b] = new VkDescBinding { binding = b, descriptorType = 7 /* STORAGE_BUFFER */, descriptorCount = 1, stageFlags = 0x20 /* COMPUTE */ };
                var dlInfo = new VkDescLayoutInfo { sType = VkStructureTypeDescriptorSetLayoutCreateInfo, bindingCount = 3, pBindings = bindings };
                ulong descLayout = 0;
                if (vkCreateDescLayout(dev, &dlInfo, IntPtr.Zero, &descLayout) != 0) return false;

                var pushRange = new VkPushRange { stageFlags = 0x20, offset = 0, size = (uint)sizeof(PushDims) };
                var plInfo = new VkPipeLayoutInfo { sType = VkStructureTypePipelineLayoutCreateInfo, setLayoutCount = 1, pSetLayouts = &descLayout, pushConstantRangeCount = 1, pPushConstantRanges = &pushRange };
                ulong pipeLayout = 0;
                if (vkCreatePipeLayout(dev, &plInfo, IntPtr.Zero, &pipeLayout) != 0) return false;

                IntPtr mainNamePtr = Marshal.StringToCoTaskMemUTF8("main");
                ulong[] shaders = new ulong[3];
                ulong[] pipelines = new ulong[3];
                try
                {
                    for (int m = 0; m < 3; m++)
                    {
                        uint[] spirv = SpirvSgemmBuilder.BuildSgemmComputeShader(m);
                        ulong sh = 0;
                        fixed (uint* pCode = spirv)
                        {
                            var sci = new VkShaderCreateInfo { sType = VkStructureTypeShaderModuleCreateInfo, codeSize = (nuint)(spirv.Length * 4), pCode = pCode };
                            if (vkCreateShader(dev, &sci, IntPtr.Zero, &sh) != 0) return false;
                        }
                        shaders[m] = sh;
                        var cpi = new VkComputePipeInfo
                        {
                            sType = VkStructureTypeComputePipelineCreateInfo,
                            stage = new VkStageInfo { sType = VkStructureTypePipelineShaderStageCreateInfo, stage = 0x20, module = sh, pName = mainNamePtr },
                            layout = pipeLayout,
                            basePipelineIndex = -1
                        };
                        ulong pipe = 0;
                        if (vkCreateCompPipes(dev, 0, 1, &cpi, IntPtr.Zero, &pipe) != 0) return false;
                        pipelines[m] = pipe;
                    }
                }
                finally
                {
                    Marshal.FreeCoTaskMem(mainNamePtr);
                }

                var poolSize = new VkDescPoolSize { type = 7, count = 3 };
                var dpInfo = new VkDescPoolInfo { sType = VkStructureTypeDescriptorPoolCreateInfo, maxSets = 1, poolSizeCount = 1, pPoolSizes = &poolSize };
                ulong descPool = 0;
                if (vkCreateDescPool(dev, &dpInfo, IntPtr.Zero, &descPool) != 0) return false;

                var daInfo = new VkDescAllocInfo { sType = VkStructureTypeDescriptorSetAllocateInfo, descriptorPool = descPool, descriptorSetCount = 1, pSetLayouts = &descLayout };
                ulong descSet = 0;
                if (vkAllocDescSets(dev, &daInfo, &descSet) != 0) return false;

                var cpInfo = new VkCmdPoolInfo { sType = VkStructureTypeCommandPoolCreateInfo, flags = 0x02 /* RESET_COMMAND_BUFFER */, queueFamilyIndex = chosenQf };
                ulong cmdPool = 0;
                if (vkCreateCmdPool(dev, &cpInfo, IntPtr.Zero, &cmdPool) != 0) return false;

                var caInfo = new VkCmdAllocInfo { sType = VkStructureTypeCommandBufferAllocateInfo, commandPool = cmdPool, level = 0, commandBufferCount = 1 };
                IntPtr cmdBuf = IntPtr.Zero;
                if (vkAllocCmdBufs(dev, &caInfo, &cmdBuf) != 0) return false;

                backend = new VulkanComputeBackend(lib, inst, chosenPhys, dev, queue, cmdBuf, descLayout, pipeLayout, descPool, descSet, cmdPool, pipelines, shaders, memProps);
                return true;
            }
            catch
            {
                NativeLibrary.Free(lib);
                return false;
            }
        }

        private uint FindHostVisibleMemoryType(uint typeFilter)
        {
            const uint want = 0x06u; // HOST_VISIBLE | HOST_COHERENT
            fixed (uint* pTypes = _memProps.memTypesRaw)
            {
                for (uint i = 0; i < _memProps.memTypeCount && i < 32; i++)
                {
                    uint propFlags = pTypes[i * 2];
                    if ((typeFilter & (1u << (int)i)) != 0 && (propFlags & want) == want)
                        return i;
                }
            }
            return uint.MaxValue;
        }

        private bool EnsureBuffer(ref ulong buf, ref ulong mem, ref ulong cap, ref void* mapped, ulong needed)
        {
            if (cap >= needed && buf != 0 && mapped != null) return true;
            if (mapped != null && mem != 0) { _vkUnmapMemory(_device, mem); mapped = null; }
            if (buf != 0) { _vkDestroyBuffer(_device, buf, IntPtr.Zero); buf = 0; }
            if (mem != 0) { _vkFreeMemory(_device, mem, IntPtr.Zero); mem = 0; }
            cap = 0;

            ulong allocSize = Math.Max(needed, 4UL * 1024 * 1024);
            var bci = new VkBufCreateInfo { sType = VkStructureTypeBufferCreateInfo, size = allocSize, usage = 0x20 /* STORAGE_BUFFER */, sharingMode = 0 };
            ulong newBuf = 0;
            if (_vkCreateBuffer(_device, &bci, IntPtr.Zero, &newBuf) != 0) return false;

            VkMemReqs reqs = default;
            _vkGetBufferMemoryRequirements(_device, newBuf, &reqs);
            uint mtIdx = FindHostVisibleMemoryType(reqs.memoryTypeBits);
            if (mtIdx == uint.MaxValue) { _vkDestroyBuffer(_device, newBuf, IntPtr.Zero); return false; }

            var mai = new VkMemAllocInfo { sType = VkStructureTypeMemoryAllocateInfo, allocationSize = reqs.size, memoryTypeIndex = mtIdx };
            ulong newMem = 0;
            if (_vkAllocateMemory(_device, &mai, IntPtr.Zero, &newMem) != 0) { _vkDestroyBuffer(_device, newBuf, IntPtr.Zero); return false; }
            if (_vkBindBufferMemory(_device, newBuf, newMem, 0) != 0) { _vkDestroyBuffer(_device, newBuf, IntPtr.Zero); _vkFreeMemory(_device, newMem, IntPtr.Zero); return false; }

            void* ptr = null;
            if (_vkMapMemory(_device, newMem, 0, allocSize, 0, &ptr) != 0 || ptr == null)
            {
                _vkDestroyBuffer(_device, newBuf, IntPtr.Zero); _vkFreeMemory(_device, newMem, IntPtr.Zero); return false;
            }

            buf = newBuf; mem = newMem; cap = allocSize; mapped = ptr;
            return true;
        }

        public bool TrySgemm(int mode, float[] a, float[] b, float[] c, int m, int n, int k, bool zeroC)
        {
            ulong bytesA = (ulong)((long)(mode == 2 ? k : m) * (mode == 2 ? m : k)) * sizeof(float);
            ulong bytesB = (ulong)((long)(mode == 1 ? n : k) * (mode == 1 ? k : n)) * sizeof(float);
            ulong bytesC = (ulong)((long)m * n) * sizeof(float);

            lock (_sync)
            {
                bool rebind = _capA < bytesA || _capB < bytesB || _capC < bytesC || _bufA == 0;
                if (!EnsureBuffer(ref _bufA, ref _memA, ref _capA, ref _mapA, bytesA) ||
                    !EnsureBuffer(ref _bufB, ref _memB, ref _capB, ref _mapB, bytesB) ||
                    !EnsureBuffer(ref _bufC, ref _memC, ref _capC, ref _mapC, bytesC))
                    return false;

                if (rebind)
                {
                    VkDescBufInfo* infos = stackalloc VkDescBufInfo[3];
                    infos[0] = new VkDescBufInfo { buffer = _bufA, offset = 0, range = _capA };
                    infos[1] = new VkDescBufInfo { buffer = _bufB, offset = 0, range = _capB };
                    infos[2] = new VkDescBufInfo { buffer = _bufC, offset = 0, range = _capC };
                    VkWriteDescSet* writes = stackalloc VkWriteDescSet[3];
                    for (uint i = 0; i < 3; i++)
                        writes[i] = new VkWriteDescSet { sType = VkStructureTypeWriteDescriptorSet, dstSet = _descSet, dstBinding = i, descriptorCount = 1, descriptorType = 7, pBufInfo = &infos[i] };
                    _vkUpdateDescriptorSets(_device, 3, writes, 0, IntPtr.Zero);
                }

                fixed (float* pA = a)
                fixed (float* pB = b)
                fixed (float* pC = c)
                {
                    Buffer.MemoryCopy(pA, _mapA, _capA, bytesA);
                    Buffer.MemoryCopy(pB, _mapB, _capB, bytesB);
                    if (!zeroC) Buffer.MemoryCopy(pC, _mapC, _capC, bytesC);

                    if (_vkResetCommandBuffer(_cmdBuf, 0) != 0) return false;
                    var bi = new VkCmdBeginInfo { sType = VkStructureTypeCommandBufferBeginInfo, flags = 0x01 /* ONE_TIME_SUBMIT */ };
                    if (_vkBeginCommandBuffer(_cmdBuf, &bi) != 0) return false;

                    _vkCmdBindPipeline(_cmdBuf, 1 /* COMPUTE */, _pipelines[mode]);
                    ulong ds = _descSet;
                    _vkCmdBindDescriptorSets(_cmdBuf, 1, _pipeLayout, 0, 1, &ds, 0, IntPtr.Zero);
                    var pc = new PushDims { M = (uint)m, N = (uint)n, K = (uint)k, Accum = zeroC ? 0u : 1u };
                    _vkCmdPushConstants(_cmdBuf, _pipeLayout, 0x20, 0, (uint)sizeof(PushDims), &pc);
                    _vkCmdDispatch(_cmdBuf, (uint)((n + 15) / 16), (uint)((m + 15) / 16), 1);
                    if (_vkEndCommandBuffer(_cmdBuf) != 0) return false;

                    IntPtr cb = _cmdBuf;
                    var si = new VkSubmitInfo { sType = VkStructureTypeSubmitInfo, cmdCount = 1, pCmdBufs = &cb };
                    if (_vkQueueSubmit(_queue, 1, &si, 0) != 0) return false;
                    if (_vkQueueWaitIdle(_queue) != 0) return false;

                    Buffer.MemoryCopy(_mapC, pC, bytesC, bytesC);
                    return true;
                }
            }
        }

        public void Dispose()
        {
            if (_mapA != null && _memA != 0) _vkUnmapMemory(_device, _memA);
            if (_mapB != null && _memB != 0) _vkUnmapMemory(_device, _memB);
            if (_mapC != null && _memC != 0) _vkUnmapMemory(_device, _memC);
            if (_bufA != 0) _vkDestroyBuffer(_device, _bufA, IntPtr.Zero);
            if (_bufB != 0) _vkDestroyBuffer(_device, _bufB, IntPtr.Zero);
            if (_bufC != 0) _vkDestroyBuffer(_device, _bufC, IntPtr.Zero);
            if (_memA != 0) _vkFreeMemory(_device, _memA, IntPtr.Zero);
            if (_memB != 0) _vkFreeMemory(_device, _memB, IntPtr.Zero);
            if (_memC != 0) _vkFreeMemory(_device, _memC, IntPtr.Zero);
            if (_lib != IntPtr.Zero) NativeLibrary.Free(_lib);
        }
    }

    private static bool TryLoadAny(string[] candidates, out IntPtr handle)
    {
        foreach (string name in candidates)
        {
            if (NativeLibrary.TryLoad(name, out handle)) return true;
        }
        handle = IntPtr.Zero;
        return false;
    }
}
