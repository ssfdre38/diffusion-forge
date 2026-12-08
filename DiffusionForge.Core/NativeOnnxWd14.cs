// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-DiffusionForge-Commercial

using System.Diagnostics;
using System.Globalization;
using System.IO.Compression;
using System.Net.Http;
using System.Runtime.InteropServices;
using System.Text;

namespace DiffusionForge.Core;

/// <summary>
/// 100% Zero-Python, Zero-NuGet Native C# ONNX Runtime P/Invoke engine for SmilingWolf WD14 v3 tagging.
/// Calls Microsoft's ABI-stable ONNX Runtime C API (OrtApi v17) directly via NativeLibrary + unmanaged function pointers,
/// auto-reusing cached models/DLLs or downloading them directly over HTTPS with zero Python and zero .venv required.
/// </summary>
public static class NativeOnnxWd14
{
    private const string OrtNugetUrl = "https://www.nuget.org/api/v2/package/Microsoft.ML.OnnxRuntime/1.20.1";
    private const uint OrtApiVersion = 17;
    private const int OnnxTensorElementTypeFloat = 1;

    private static readonly HttpClient SharedHttp = new() { Timeout = TimeSpan.FromMinutes(15) };

    public sealed record Wd14TagEntry(string Name, int Category);

    public sealed record NativeWd14InferenceResult(
        string Caption,
        string Rating,
        IReadOnlyList<(string Tag, float Score)> Characters,
        IReadOnlyList<(string Tag, float Score)> GeneralTags,
        long ElapsedMs,
        string ProviderLabel);

    public static string GetNativeOrtDirectory() => Path.Combine(Wd14OnnxTagger.GetAppDataRoot(), "ort-native");
    public static string GetModelsCacheDirectory() => Path.Combine(Wd14OnnxTagger.GetAppDataRoot(), "wd14-models");

    public static string GetNativeLibraryFileName() =>
        OperatingSystem.IsWindows() ? "onnxruntime.dll" :
        OperatingSystem.IsMacOS() ? "libonnxruntime.dylib" :
        "libonnxruntime.so";

    /// <summary>Finds an existing native onnxruntime shared library on disk without touching the network.</summary>
    public static string? TryFindExistingOrtLibrary()
    {
        string libName = GetNativeLibraryFileName();
        var candidates = new List<string>
        {
            Path.Combine(AppContext.BaseDirectory, libName),
            Path.Combine(GetNativeOrtDirectory(), libName)
        };

        if (OperatingSystem.IsWindows())
        {
            string localApp = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
            if (!string.IsNullOrWhiteSpace(localApp))
            {
                candidates.Add(Path.Combine(localApp, "DiffusionForge", "wd14-venv", "Lib", "site-packages", "onnxruntime", "capi", libName));
                candidates.Add(Path.Combine(localApp, "LoraForge", "wd14-venv", "Lib", "site-packages", "onnxruntime", "capi", libName));
            }
        }
        else
        {
            candidates.Add($"/usr/lib/{libName}");
            candidates.Add($"/usr/local/lib/{libName}");
        }

        foreach (string c in candidates)
        {
            if (File.Exists(c)) return c;
        }
        return null;
    }

    /// <summary>Ensures native onnxruntime.dll / libonnxruntime.so is present locally (zero Python, zero NuGet build dep).</summary>
    public static async Task<string> EnsureOrtLibraryAsync(IProgress<string>? status = null, CancellationToken ct = default)
    {
        string? existing = TryFindExistingOrtLibrary();
        if (!string.IsNullOrWhiteSpace(existing))
            return existing;

        string ortDir = GetNativeOrtDirectory();
        Directory.CreateDirectory(ortDir);
        string destPath = Path.Combine(ortDir, GetNativeLibraryFileName());
        if (File.Exists(destPath)) return destPath;

        string rid = OperatingSystem.IsWindows()
            ? (RuntimeInformation.ProcessArchitecture == Architecture.Arm64 ? "win-arm64" : "win-x64")
            : OperatingSystem.IsMacOS()
                ? (RuntimeInformation.ProcessArchitecture == Architecture.Arm64 ? "osx-arm64" : "osx-x64")
                : (RuntimeInformation.ProcessArchitecture == Architecture.Arm64 ? "linux-arm64" : "linux-x64");

        status?.Report($"[WD14 Native C#] Downloading Microsoft ONNX Runtime native library ({rid}, ~12 MB, zero Python)...");
        string tmpZip = Path.Combine(ortDir, $"ort_{Guid.NewGuid():N}.nupkg.tmp");
        try
        {
            using (var resp = await SharedHttp.GetAsync(OrtNugetUrl, HttpCompletionOption.ResponseHeadersRead, ct).ConfigureAwait(false))
            {
                resp.EnsureSuccessStatusCode();
                await using var fs = new FileStream(tmpZip, FileMode.Create, FileAccess.Write, FileShare.None, 262144, useAsync: true);
                await resp.Content.CopyToAsync(fs, ct).ConfigureAwait(false);
            }

            string prefix = $"runtimes/{rid}/native/";
            using var zip = ZipFile.OpenRead(tmpZip);
            bool extractedMain = false;
            foreach (var entry in zip.Entries)
            {
                if (!entry.FullName.StartsWith(prefix, StringComparison.OrdinalIgnoreCase)) continue;
                string fileName = Path.GetFileName(entry.FullName);
                if (string.IsNullOrWhiteSpace(fileName)) continue;
                string outFile = Path.Combine(ortDir, fileName);
                string outTmp = outFile + ".tmp";
                entry.ExtractToFile(outTmp, overwrite: true);
                File.Move(outTmp, outFile, overwrite: true);
                if (fileName.Equals(GetNativeLibraryFileName(), StringComparison.OrdinalIgnoreCase))
                    extractedMain = true;
            }

            if (!extractedMain || !File.Exists(destPath))
                throw new FileNotFoundException($"Native library '{prefix}{GetNativeLibraryFileName()}' not found inside ONNX Runtime package.");

            status?.Report($"[WD14 Native C#] Ready: {destPath}");
            return destPath;
        }
        finally
        {
            try { if (File.Exists(tmpZip)) File.Delete(tmpZip); } catch { }
        }
    }

    /// <summary>Finds or downloads SmilingWolf WD14 v3 model.onnx and selected_tags.csv directly over HTTPS (reusing any HF hub cache).</summary>
    public static async Task<(string ModelPath, string TagsCsvPath)> EnsureModelFilesAsync(
        string repoId,
        IProgress<string>? status = null,
        CancellationToken ct = default)
    {
        string cleanRepo = string.IsNullOrWhiteSpace(repoId) ? Wd14OnnxTagger.DefaultModelId : repoId.Trim();

        // 1. Check existing HuggingFace hub cache first (instant reuse if already downloaded!)
        string home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
        if (!string.IsNullOrWhiteSpace(home))
        {
            string hfSlug = "models--" + cleanRepo.Replace("/", "--");
            string snapRoot = Path.Combine(home, ".cache", "huggingface", "hub", hfSlug, "snapshots");
            if (Directory.Exists(snapRoot))
            {
                foreach (string snap in Directory.EnumerateDirectories(snapRoot).OrderByDescending(Directory.GetLastWriteTimeUtc))
                {
                    string m = Path.Combine(snap, "model.onnx");
                    string csv = Path.Combine(snap, "selected_tags.csv");
                    if (File.Exists(m) && File.Exists(csv))
                        return (m, csv);
                }
            }
        }

        // 2. Native DiffusionForge cache directory
        string safeFolder = cleanRepo.Replace('/', '_').Replace('\\', '_');
        string modelDir = Path.Combine(GetModelsCacheDirectory(), safeFolder);
        Directory.CreateDirectory(modelDir);
        string modelPath = Path.Combine(modelDir, "model.onnx");
        string tagsPath = Path.Combine(modelDir, "selected_tags.csv");

        if (!File.Exists(tagsPath))
        {
            status?.Report($"[WD14 Native C#] Downloading selected_tags.csv from {cleanRepo}...");
            await DownloadFileAtomicAsync($"https://huggingface.co/{cleanRepo}/resolve/main/selected_tags.csv", tagsPath, ct).ConfigureAwait(false);
        }
        if (!File.Exists(modelPath))
        {
            status?.Report($"[WD14 Native C#] Downloading model.onnx from {cleanRepo}...");
            await DownloadFileAtomicAsync($"https://huggingface.co/{cleanRepo}/resolve/main/model.onnx", modelPath, ct).ConfigureAwait(false);
        }

        return (modelPath, tagsPath);
    }

    private static async Task DownloadFileAtomicAsync(string url, string destPath, CancellationToken ct)
    {
        string tmp = destPath + $".tmp.{Guid.NewGuid():N}";
        try
        {
            using var resp = await SharedHttp.GetAsync(url, HttpCompletionOption.ResponseHeadersRead, ct).ConfigureAwait(false);
            resp.EnsureSuccessStatusCode();
            await using var fs = new FileStream(tmp, FileMode.Create, FileAccess.Write, FileShare.None, 262144, useAsync: true);
            await resp.Content.CopyToAsync(fs, ct).ConfigureAwait(false);
            fs.Close();
            File.Move(tmp, destPath, overwrite: true);
        }
        catch
        {
            try { if (File.Exists(tmp)) File.Delete(tmp); } catch { }
            throw;
        }
    }

    public static List<Wd14TagEntry> LoadTagsCsv(string csvPath)
    {
        var tags = new List<Wd14TagEntry>(12000);
        using var sr = new StreamReader(csvPath, Encoding.UTF8);
        string? header = sr.ReadLine();
        if (header is null) return tags;
        while (sr.ReadLine() is string line)
        {
            if (string.IsNullOrWhiteSpace(line)) continue;
            // Columns: tag_id,name,category,count
            string[] parts = SplitCsvLine(line);
            if (parts.Length < 3) continue;
            string name = parts[1].Trim();
            int cat = int.TryParse(parts[2].Trim(), NumberStyles.Integer, CultureInfo.InvariantCulture, out int c) ? c : 0;
            tags.Add(new Wd14TagEntry(name, cat));
        }
        return tags;
    }

    private static string[] SplitCsvLine(string line)
    {
        if (!line.Contains('"')) return line.Split(',');
        var list = new List<string>(4);
        var sb = new StringBuilder();
        bool inQuotes = false;
        for (int i = 0; i < line.Length; i++)
        {
            char ch = line[i];
            if (ch == '"') { inQuotes = !inQuotes; continue; }
            if (ch == ',' && !inQuotes) { list.Add(sb.ToString()); sb.Clear(); continue; }
            sb.Append(ch);
        }
        list.Add(sb.ToString());
        return list.ToArray();
    }

    /// <summary>Opens a persistent native ONNX Runtime WD14 session for single-image or high-speed batch tagging.</summary>
    public static async Task<NativeWd14Session> OpenSessionAsync(
        string repoId,
        IProgress<string>? status = null,
        CancellationToken ct = default)
    {
        string ortPath = await EnsureOrtLibraryAsync(status, ct).ConfigureAwait(false);
        var (modelPath, tagsPath) = await EnsureModelFilesAsync(repoId, status, ct).ConfigureAwait(false);
        return await Task.Run(() => new NativeWd14Session(ortPath, modelPath, tagsPath), ct).ConfigureAwait(false);
    }

    /// <summary>Native unmanaged ORT v17 C API session wrapper (100% zero-Python, zero-NuGet).</summary>
    public sealed unsafe class NativeWd14Session : IDisposable
    {
        private readonly IntPtr _libHandle;
        private readonly IntPtr* _api;
        private IntPtr _env;
        private IntPtr _sessionOptions;
        private IntPtr _session;
        private IntPtr _memInfo;
        private IntPtr _allocator;
        private readonly IntPtr _inputNamePtr;
        private readonly IntPtr _outputNamePtr;
        private readonly int _targetSize;
        private readonly List<Wd14TagEntry> _tags;
        private bool _disposed;

        public string ProviderLabel => "CPU (Native C# ORT)";
        public int InputSize => _targetSize;

        [StructLayout(LayoutKind.Sequential)]
        private struct OrtApiBase
        {
            public delegate* unmanaged[Cdecl]<uint, IntPtr> GetApi;
            public delegate* unmanaged[Cdecl]<IntPtr> GetVersionString;
        }

        public NativeWd14Session(string ortLibraryPath, string modelPath, string tagsCsvPath)
        {
            _tags = LoadTagsCsv(tagsCsvPath);
            _libHandle = NativeLibrary.Load(ortLibraryPath);

            try
            {
                IntPtr getBaseSym = NativeLibrary.GetExport(_libHandle, "OrtGetApiBase");
                var getApiBase = (delegate* unmanaged[Cdecl]<OrtApiBase*>)getBaseSym;
                OrtApiBase* apiBase = getApiBase();
                if (apiBase == null) throw new InvalidOperationException("OrtGetApiBase returned null.");

                IntPtr apiPtr = apiBase->GetApi(OrtApiVersion);
                if (apiPtr == IntPtr.Zero) throw new InvalidOperationException($"ONNX Runtime API v{OrtApiVersion} not supported by {ortLibraryPath}.");
                _api = (IntPtr*)apiPtr;

                // Slot 3: CreateEnv(logLevel=3 ERROR, logId, outEnv)
                byte[] logId = Encoding.ASCII.GetBytes("diffusion-forge-wd14\0");
                fixed (byte* pLogId = logId)
                fixed (IntPtr* pEnv = &_env)
                {
                    var fn = (delegate* unmanaged[Cdecl]<int, byte*, IntPtr*, IntPtr>)_api[3];
                    CheckStatus(fn(3, pLogId, pEnv), "CreateEnv");
                }

                // Slot 10: CreateSessionOptions
                fixed (IntPtr* pOpts = &_sessionOptions)
                {
                    var fn = (delegate* unmanaged[Cdecl]<IntPtr*, IntPtr>)_api[10];
                    CheckStatus(fn(pOpts), "CreateSessionOptions");
                }

                // Slot 23: SetSessionGraphOptimizationLevel (99 = ORT_ENABLE_ALL)
                {
                    var fn = (delegate* unmanaged[Cdecl]<IntPtr, int, IntPtr>)_api[23];
                    CheckStatus(fn(_sessionOptions, 99), "SetSessionGraphOptimizationLevel");
                }

                // Slot 24 & 25: SetIntraOpNumThreads / SetInterOpNumThreads
                {
                    int threads = Math.Max(1, Math.Min(8, Environment.ProcessorCount / 2));
                    var fnIntra = (delegate* unmanaged[Cdecl]<IntPtr, int, IntPtr>)_api[24];
                    var fnInter = (delegate* unmanaged[Cdecl]<IntPtr, int, IntPtr>)_api[25];
                    CheckStatus(fnIntra(_sessionOptions, threads), "SetIntraOpNumThreads");
                    CheckStatus(fnInter(_sessionOptions, 1), "SetInterOpNumThreads");
                }

                // Slot 7: CreateSession(env, ORTCHAR_T* modelPath, opts, outSession)
                IntPtr pathPtr = OperatingSystem.IsWindows()
                    ? Marshal.StringToHGlobalUni(modelPath)
                    : Marshal.StringToCoTaskMemUTF8(modelPath);
                try
                {
                    fixed (IntPtr* pSess = &_session)
                    {
                        var fn = (delegate* unmanaged[Cdecl]<IntPtr, IntPtr, IntPtr, IntPtr*, IntPtr>)_api[7];
                        CheckStatus(fn(_env, pathPtr, _sessionOptions, pSess), "CreateSession");
                    }
                }
                finally
                {
                    if (OperatingSystem.IsWindows()) Marshal.FreeHGlobal(pathPtr);
                    else Marshal.FreeCoTaskMem(pathPtr);
                }

                // Slot 78: GetAllocatorWithDefaultOptions
                fixed (IntPtr* pAlloc = &_allocator)
                {
                    var fn = (delegate* unmanaged[Cdecl]<IntPtr*, IntPtr>)_api[78];
                    CheckStatus(fn(pAlloc), "GetAllocatorWithDefaultOptions");
                }

                // Slot 69: CreateCpuMemoryInfo(OrtArenaAllocator=1, OrtMemTypeDefault=0, outMemInfo)
                fixed (IntPtr* pMem = &_memInfo)
                {
                    var fn = (delegate* unmanaged[Cdecl]<int, int, IntPtr*, IntPtr>)_api[69];
                    CheckStatus(fn(1, 0, pMem), "CreateCpuMemoryInfo");
                }

                // Slot 36 & 37: SessionGetInputName / SessionGetOutputName
                IntPtr inNameRaw = IntPtr.Zero, outNameRaw = IntPtr.Zero;
                {
                    var fnIn = (delegate* unmanaged[Cdecl]<IntPtr, nuint, IntPtr, IntPtr*, IntPtr>)_api[36];
                    var fnOut = (delegate* unmanaged[Cdecl]<IntPtr, nuint, IntPtr, IntPtr*, IntPtr>)_api[37];
                    CheckStatus(fnIn(_session, 0, _allocator, &inNameRaw), "SessionGetInputName");
                    CheckStatus(fnOut(_session, 0, _allocator, &outNameRaw), "SessionGetOutputName");
                    string inNameStr = Marshal.PtrToStringUTF8(inNameRaw) ?? "input_1:0";
                    string outNameStr = Marshal.PtrToStringUTF8(outNameRaw) ?? "predictions_sigmoid";
                    var fnFree = (delegate* unmanaged[Cdecl]<IntPtr, IntPtr, IntPtr>)_api[76];
                    CheckStatus(fnFree(_allocator, inNameRaw), "AllocatorFree(inName)");
                    CheckStatus(fnFree(_allocator, outNameRaw), "AllocatorFree(outName)");
                    _inputNamePtr = Marshal.StringToCoTaskMemUTF8(inNameStr);
                    _outputNamePtr = Marshal.StringToCoTaskMemUTF8(outNameStr);
                }

                // Detect target input height from input tensor info (default 448 for WD14 v3)
                _targetSize = DetectInputHeight();
            }
            catch
            {
                Dispose();
                throw;
            }
        }

        private int DetectInputHeight()
        {
            IntPtr typeInfo = IntPtr.Zero;
            try
            {
                var fnGetInfo = (delegate* unmanaged[Cdecl]<IntPtr, nuint, IntPtr*, IntPtr>)_api[33];
                if (fnGetInfo(_session, 0, &typeInfo) != IntPtr.Zero || typeInfo == IntPtr.Zero) return 448;
                IntPtr tensorInfo = IntPtr.Zero;
                var fnCast = (delegate* unmanaged[Cdecl]<IntPtr, IntPtr*, IntPtr>)_api[55];
                if (fnCast(typeInfo, &tensorInfo) != IntPtr.Zero || tensorInfo == IntPtr.Zero) return 448;
                nuint ndims = 0;
                var fnCount = (delegate* unmanaged[Cdecl]<IntPtr, nuint*, IntPtr>)_api[61];
                if (fnCount(tensorInfo, &ndims) != IntPtr.Zero || ndims < 3 || ndims > 8) return 448;
                long* dims = stackalloc long[(int)ndims];
                var fnDims = (delegate* unmanaged[Cdecl]<IntPtr, long*, nuint, IntPtr>)_api[62];
                if (fnDims(tensorInfo, dims, ndims) != IntPtr.Zero) return 448;
                // WD14 NHWC shape is [batch, 448, 448, 3]
                if (dims[1] >= 128 && dims[1] <= 1024) return (int)dims[1];
                if (ndims >= 4 && dims[2] >= 128 && dims[2] <= 1024) return (int)dims[2];
                return 448;
            }
            finally
            {
                if (typeInfo != IntPtr.Zero)
                {
                    var fnRel = (delegate* unmanaged[Cdecl]<IntPtr, void>)_api[98];
                    fnRel(typeInfo);
                }
            }
        }

        public NativeWd14InferenceResult PredictImage(string imagePath, Wd14TaggerOptions options)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            var sw = Stopwatch.StartNew();

            // Composite any transparency over pure white (matching SmilingWolf WD14 standard)
            var rgb = NativeImageDecoder.DecodeFile(imagePath, alphaBgR: 255, alphaBgG: 255, alphaBgB: 255);
            float[] inputData = NativeImageDecoder.PreprocessForWd14(rgb, _targetSize);
            float[] probs = RunRaw(inputData);

            var excluded = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            if (!string.IsNullOrWhiteSpace(options.ExcludeTags))
            {
                foreach (string rawEx in options.ExcludeTags.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
                {
                    excluded.Add(rawEx);
                    excluded.Add(Wd14OnnxTagger.FormatDanbooruTag(rawEx));
                }
            }

            int n = Math.Min(probs.Length, _tags.Count);
            string bestRating = "";
            float bestRatingScore = -1f;
            var characters = new List<(string Tag, float Score)>();
            var general = new List<(string Tag, float Score)>();

            double genThresh = Math.Clamp(options.GeneralThreshold, 0.05, 0.99);
            double charThresh = Math.Clamp(options.CharacterThreshold, 0.05, 0.99);

            for (int i = 0; i < n; i++)
            {
                float score = probs[i];
                var tag = _tags[i];
                if (tag.Category == 9)
                {
                    if (score > bestRatingScore) { bestRatingScore = score; bestRating = tag.Name; }
                }
                else if (tag.Category == 4)
                {
                    if (score >= charThresh)
                    {
                        string fmt = Wd14OnnxTagger.FormatDanbooruTag(tag.Name);
                        if (!excluded.Contains(tag.Name) && !excluded.Contains(fmt))
                            characters.Add((fmt, score));
                    }
                }
                else if (tag.Category == 0)
                {
                    if (score >= genThresh)
                    {
                        string fmt = Wd14OnnxTagger.FormatDanbooruTag(tag.Name);
                        if (!excluded.Contains(tag.Name) && !excluded.Contains(fmt))
                            general.Add((fmt, score));
                    }
                }
            }

            characters.Sort((a, b) => b.Score.CompareTo(a.Score));
            general.Sort((a, b) => b.Score.CompareTo(a.Score));

            var ordered = new List<string>();
            if (!string.IsNullOrWhiteSpace(options.TriggerWord))
                ordered.Add(options.TriggerWord.Trim());
            if (options.IncludeRating && !string.IsNullOrWhiteSpace(bestRating))
                ordered.Add(Wd14OnnxTagger.FormatDanbooruTag(bestRating));
            foreach (var (t, _) in characters)
                if (!ordered.Contains(t, StringComparer.OrdinalIgnoreCase)) ordered.Add(t);

            int maxTags = Math.Clamp(options.MaxTags, 1, 250);
            foreach (var (t, _) in general)
            {
                if (ordered.Count >= maxTags) break;
                if (!ordered.Contains(t, StringComparer.OrdinalIgnoreCase)) ordered.Add(t);
            }

            string caption = string.Join(", ", ordered);
            sw.Stop();
            return new NativeWd14InferenceResult(caption, bestRating, characters, general, sw.ElapsedMilliseconds, ProviderLabel);
        }

        private float[] RunRaw(float[] nhwcBgr)
        {
            long* shape = stackalloc long[4];
            shape[0] = 1;
            shape[1] = _targetSize;
            shape[2] = _targetSize;
            shape[3] = 3;

            IntPtr inputTensor = IntPtr.Zero;
            IntPtr outputTensor = IntPtr.Zero;
            IntPtr outShapeInfo = IntPtr.Zero;

            fixed (float* pIn = nhwcBgr)
            {
                try
                {
                    // Slot 49: CreateTensorWithDataAsOrtValue
                    var fnCreate = (delegate* unmanaged[Cdecl]<IntPtr, void*, nuint, long*, nuint, int, IntPtr*, IntPtr>)_api[49];
                    CheckStatus(fnCreate(_memInfo, pIn, (nuint)(nhwcBgr.Length * sizeof(float)), shape, 4, OnnxTensorElementTypeFloat, &inputTensor),
                        "CreateTensorWithDataAsOrtValue");

                    IntPtr inName = _inputNamePtr;
                    IntPtr outName = _outputNamePtr;
                    IntPtr inVal = inputTensor;
                    IntPtr outVal = IntPtr.Zero;

                    // Slot 9: Run
                    var fnRun = (delegate* unmanaged[Cdecl]<IntPtr, IntPtr, IntPtr*, IntPtr*, nuint, IntPtr*, nuint, IntPtr*, IntPtr>)_api[9];
                    CheckStatus(fnRun(_session, IntPtr.Zero, &inName, &inVal, 1, &outName, 1, &outVal), "Run");
                    outputTensor = outVal;

                    // Slot 65 + 64: GetTensorTypeAndShape + GetTensorShapeElementCount
                    var fnGetShape = (delegate* unmanaged[Cdecl]<IntPtr, IntPtr*, IntPtr>)_api[65];
                    CheckStatus(fnGetShape(outputTensor, &outShapeInfo), "GetTensorTypeAndShape");
                    nuint elemCount = 0;
                    var fnElemCount = (delegate* unmanaged[Cdecl]<IntPtr, nuint*, IntPtr>)_api[64];
                    CheckStatus(fnElemCount(outShapeInfo, &elemCount), "GetTensorShapeElementCount");

                    // Slot 51: GetTensorMutableData
                    void* pOutRaw = null;
                    var fnGetData = (delegate* unmanaged[Cdecl]<IntPtr, void**, IntPtr>)_api[51];
                    CheckStatus(fnGetData(outputTensor, &pOutRaw), "GetTensorMutableData");

                    int count = (int)elemCount;
                    float[] result = new float[count];
                    new ReadOnlySpan<float>(pOutRaw, count).CopyTo(result);
                    return result;
                }
                finally
                {
                    var fnRelVal = (delegate* unmanaged[Cdecl]<IntPtr, void>)_api[96];
                    var fnRelShape = (delegate* unmanaged[Cdecl]<IntPtr, void>)_api[99];
                    if (outShapeInfo != IntPtr.Zero) fnRelShape(outShapeInfo);
                    if (outputTensor != IntPtr.Zero) fnRelVal(outputTensor);
                    if (inputTensor != IntPtr.Zero) fnRelVal(inputTensor);
                }
            }
        }

        private void CheckStatus(IntPtr status, string op)
        {
            if (status == IntPtr.Zero) return;
            try
            {
                var fnMsg = (delegate* unmanaged[Cdecl]<IntPtr, IntPtr>)_api[2];
                string msg = Marshal.PtrToStringUTF8(fnMsg(status)) ?? "unknown error";
                throw new InvalidOperationException($"ONNX Runtime {op} failed: {msg}");
            }
            finally
            {
                var fnRel = (delegate* unmanaged[Cdecl]<IntPtr, void>)_api[93];
                fnRel(status);
            }
        }

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            if (_api != null)
            {
                if (_session != IntPtr.Zero) { ((delegate* unmanaged[Cdecl]<IntPtr, void>)_api[95])(_session); _session = IntPtr.Zero; }
                if (_memInfo != IntPtr.Zero) { ((delegate* unmanaged[Cdecl]<IntPtr, void>)_api[94])(_memInfo); _memInfo = IntPtr.Zero; }
                if (_sessionOptions != IntPtr.Zero) { ((delegate* unmanaged[Cdecl]<IntPtr, void>)_api[100])(_sessionOptions); _sessionOptions = IntPtr.Zero; }
                if (_env != IntPtr.Zero) { ((delegate* unmanaged[Cdecl]<IntPtr, void>)_api[92])(_env); _env = IntPtr.Zero; }
            }
            if (_inputNamePtr != IntPtr.Zero) Marshal.FreeCoTaskMem(_inputNamePtr);
            if (_outputNamePtr != IntPtr.Zero) Marshal.FreeCoTaskMem(_outputNamePtr);
            if (_libHandle != IntPtr.Zero) NativeLibrary.Free(_libHandle);
        }
    }
}
