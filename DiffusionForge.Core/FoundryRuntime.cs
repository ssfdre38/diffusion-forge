// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-DiffusionForge-Commercial

using System.Diagnostics;
using System.Globalization;
using System.Text;
using System.Text.Json;

namespace DiffusionForge.Core;

/// <summary>Python, PyTorch, CUDA, Native C# GPU/SIMD, and dependency preflight status for local from-scratch training.</summary>
public sealed record FoundryEnvironmentReport
{
    public bool NativeCSharpReady => true;
    public NativeComputeDeviceInfo NativeGpuInfo { get; init; } = new();
    public string? ResolvedPython { get; init; }
    public string PythonVersion { get; init; } = "";
    public bool HasTorch { get; init; }
    public string TorchVersion { get; init; } = "";
    public bool CudaAvailable { get; init; }
    public string GpuName { get; init; } = "";
    public bool HasSafetensors { get; init; }
    public bool HasPillow { get; init; }
    public bool HasTorchvision { get; init; }
    public bool HasDiffusers { get; init; }
    public bool HasTransformers { get; init; }
    public bool IsPyTorchCleanRoomReady => !string.IsNullOrWhiteSpace(ResolvedPython) && HasTorch && HasTorchvision && HasSafetensors && HasPillow;
    public bool IsCleanRoomReady => NativeCSharpReady || IsPyTorchCleanRoomReady;
    public bool IsHybridReady => IsPyTorchCleanRoomReady && HasDiffusers && HasTransformers;
    public string Summary { get; init; } = "";
}

/// <summary>Live 12-sector HSV Color Wheel + 24-bin RGB Color Spectrum + White-Balance telemetry.</summary>
public sealed record ColorScopeTelemetry
{
    public double[] HueTarget { get; init; } = [];
    public double[] HueRecon { get; init; } = [];
    public double[] SpecRTarget { get; init; } = [];
    public double[] SpecGTarget { get; init; } = [];
    public double[] SpecBTarget { get; init; } = [];
    public double[] SpecRRecon { get; init; } = [];
    public double[] SpecGRecon { get; init; } = [];
    public double[] SpecBRecon { get; init; } = [];
    public double WhiteBalanceCb { get; init; }
    public double WhiteBalanceCr { get; init; }
    public double[] RgbDelta { get; init; } = [];
    public double ColorAccuracyPct { get; init; } = -1.0;
}

/// <summary>Structured live telemetry event parsed from @@FORGE_JSON lines during VAE or DiT training.</summary>
public sealed record TrainingTelemetryEvent
{
    public string EventType { get; init; } = "step";
    public string Phase { get; init; } = "dit";
    public int Stage { get; init; }
    public int Step { get; init; }
    public int TotalSteps { get; init; }
    public double Loss { get; init; }
    public double LearningRate { get; init; }
    public double StepsPerSec { get; init; }
    public string SampleImagePath { get; init; } = "";
    public string CheckpointPath { get; init; } = "";
    public long Parameters { get; init; }
    public ColorScopeTelemetry? Color { get; init; }
}

/// <summary>Selects the local training execution backend for Clean-Room from-scratch training.</summary>
public enum TrainingEnginePreference
{
    Auto,          // Native C# AVX2/FMA SIMD on CPU (Zero Python); PyTorch kernel on CUDA GPU or Cloud TPU
    NativeCSharp,  // Force 100% Zero-Python Native .NET 10 AVX2/FMA SIMD trainer
    PyTorchKernel  // Force Python train_kernel.py (CUDA / TPU / PyTorch CPU)
}

/// <summary>Options for launching a live from-scratch training phase inside Diffusion Forge.</summary>
public sealed record TrainingRunOptions
{
    public required string ProjectDirectory { get; init; }
    public string Phase { get; init; } = "all"; // vae | precache | dit | all
    public int Stage { get; init; } = 1;
    public TrainingEnginePreference Engine { get; init; } = TrainingEnginePreference.Auto;
    public bool SyntheticSmokeTest { get; init; } = false;
    public int MaxStepsOverride { get; init; } = 0;
    public int ResolutionOverride { get; init; } = 0;
    public int BatchSizeOverride { get; init; } = 0;
    public string? ShardsDirOverride { get; init; }
    public string? RawImagesDirOverride { get; init; }
    public string? ValidationPrompt { get; init; }
    public string? PythonExecutable { get; init; }
    public bool? InjectCalibrationPriorsOverride { get; init; }
    public bool? SmartAugmentationsOverride { get; init; }
    public bool? EnableVaePatchGanOverride { get; init; }
    public bool? EnableAspectBucketingOverride { get; init; }
    public bool? UseLatentCacheOverride { get; init; }
}

/// <summary>Options for running prompt-to-image generation from a trained Diffusion Forge project.</summary>
public sealed record GenerateImageOptions
{
    public required string ProjectDirectory { get; init; }
    public required string Prompt { get; init; }
    public string NegativePrompt { get; init; } = "";
    public string? OutputImagePath { get; init; }
    public string? DitCheckpointPath { get; init; }
    public int Steps { get; init; } = 28;
    public double CfgScale { get; init; } = 5.0;
    public int Resolution { get; init; } = 0;
    public int Width { get; init; } = 0;
    public int Height { get; init; } = 0;
    public int Seed { get; init; } = 42;
    public string? PythonExecutable { get; init; }
}

/// <summary>
/// Manages local Python environment preflight, isolated project .venv bootstrapping,
/// live supervised training execution (with @@FORGE_JSON telemetry), and prompt-to-image generation.
/// </summary>
public static class FoundryRuntime
{
    private const string ForgeJsonPrefix = "@@FORGE_JSON ";

    /// <summary>Resolves the best Python executable (project .venv first, then explicit override, then PATH).</summary>
    public static string? ResolvePythonExecutable(string? projectDir = null, string? explicitPython = null)
    {
        var candidates = new List<string>();
        if (!string.IsNullOrWhiteSpace(explicitPython))
            candidates.Add(explicitPython.Trim());

        if (!string.IsNullOrWhiteSpace(projectDir))
        {
            string full = Path.GetFullPath(projectDir);
            candidates.Add(Path.Combine(full, ".venv", "Scripts", "python.exe"));
            candidates.Add(Path.Combine(full, ".venv", "bin", "python"));
        }

        candidates.Add("python");
        candidates.Add("python3");

        foreach (string c in candidates)
        {
            if (Path.IsPathRooted(c) && !File.Exists(c)) continue;
            try
            {
                var psi = new ProcessStartInfo(c, "--version")
                {
                    RedirectStandardOutput = true,
                    RedirectStandardError = true,
                    UseShellExecute = false,
                    CreateNoWindow = true
                };
                using var proc = Process.Start(psi);
                if (proc is null) continue;
                if (proc.WaitForExit(3000) && proc.ExitCode == 0)
                {
                    return c;
                }
            }
            catch { }
        }

        return null;
    }

    /// <summary>Inspects Python, PyTorch, CUDA GPU, safetensors, Pillow, and optional Hybrid libraries.</summary>
    public static async Task<FoundryEnvironmentReport> ProbeEnvironmentAsync(
        string? projectDir = null,
        string? explicitPython = null,
        CancellationToken ct = default)
    {
        var (py, nativeGpu) = await Task.Run(() => (ResolvePythonExecutable(projectDir, explicitPython), NativeGpuCompute.Probe()), ct).ConfigureAwait(false);
        string nativeLabel = nativeGpu.Kind switch
        {
            NativeComputeKind.CudaCuBlas => $"Native CUDA/cuBLAS ({nativeGpu.DeviceName})",
            NativeComputeKind.VulkanCompute => $"Native Vulkan GPU ({nativeGpu.DeviceName})",
            _ => "Native C# AVX2/FMA SIMD"
        };
        if (string.IsNullOrWhiteSpace(py))
        {
            return new FoundryEnvironmentReport
            {
                NativeGpuInfo = nativeGpu,
                Summary = $"{nativeLabel} Ready (100% Zero-Python Clean-Room training, FP16 latent caching, WD14 ONNX tagging & image generation). Python 3.10+ is optional."
            };
        }

        const string probeCode =
            "import json, sys, importlib.util\n" +
            "res = {'py': sys.version.split()[0], 'torch': False, 'torch_ver': '', 'cuda': False, 'gpu': '', " +
            "'tv': bool(importlib.util.find_spec('torchvision')), 'st': bool(importlib.util.find_spec('safetensors')), " +
            "'pil': bool(importlib.util.find_spec('PIL')), 'diffusers': bool(importlib.util.find_spec('diffusers')), " +
            "'transformers': bool(importlib.util.find_spec('transformers'))}\n" +
            "try:\n" +
            " import torch\n" +
            " res['torch'] = True\n" +
            " res['torch_ver'] = torch.__version__\n" +
            " res['cuda'] = bool(torch.cuda.is_available())\n" +
            " if res['cuda']: res['gpu'] = torch.cuda.get_device_name(0)\n" +
            "except Exception:\n" +
            " pass\n" +
            "print(json.dumps(res))\n";

        var psi = new ProcessStartInfo(py)
        {
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            UseShellExecute = false,
            CreateNoWindow = true
        };
        psi.ArgumentList.Add("-c");
        psi.ArgumentList.Add(probeCode);

        using var proc = Process.Start(psi);
        if (proc is null)
        {
            return new FoundryEnvironmentReport { NativeGpuInfo = nativeGpu, ResolvedPython = py, Summary = $"Failed to launch {py}." };
        }

        using var timeoutCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
        timeoutCts.CancelAfter(TimeSpan.FromSeconds(45));

        string stdout = await proc.StandardOutput.ReadToEndAsync(timeoutCts.Token).ConfigureAwait(false);
        await proc.WaitForExitAsync(timeoutCts.Token).ConfigureAwait(false);

        try
        {
            string line = stdout.Split(['\r', '\n'], StringSplitOptions.RemoveEmptyEntries).LastOrDefault() ?? "{}";
            using var doc = JsonDocument.Parse(line);
            var r = doc.RootElement;

            var rep = new FoundryEnvironmentReport
            {
                NativeGpuInfo = nativeGpu,
                ResolvedPython = py,
                PythonVersion = r.TryGetProperty("py", out var vPy) ? vPy.GetString() ?? "" : "",
                HasTorch = r.TryGetProperty("torch", out var vT) && vT.GetBoolean(),
                TorchVersion = r.TryGetProperty("torch_ver", out var vTv) ? vTv.GetString() ?? "" : "",
                CudaAvailable = r.TryGetProperty("cuda", out var vC) && vC.GetBoolean(),
                GpuName = r.TryGetProperty("gpu", out var vG) ? vG.GetString() ?? "" : "",
                HasTorchvision = r.TryGetProperty("tv", out var vTvis) && vTvis.GetBoolean(),
                HasSafetensors = r.TryGetProperty("st", out var vSt) && vSt.GetBoolean(),
                HasPillow = r.TryGetProperty("pil", out var vPil) && vPil.GetBoolean(),
                HasDiffusers = r.TryGetProperty("diffusers", out var vDif) && vDif.GetBoolean(),
                HasTransformers = r.TryGetProperty("transformers", out var vTr) && vTr.GetBoolean()
            };

            string status = rep.CudaAvailable && rep.IsPyTorchCleanRoomReady
                ? $"Ready for Clean-Room & GPU Training (CUDA: {rep.GpuName} | Python {rep.PythonVersion} | PyTorch {rep.TorchVersion} + {nativeLabel})"
                : rep.IsPyTorchCleanRoomReady
                    ? $"Ready for Clean-Room From-Scratch Training ({nativeLabel} Zero-Python + PyTorch {rep.TorchVersion} CPU | Python {rep.PythonVersion})"
                    : $"{nativeLabel} Ready (Zero Python) — optional PyTorch packages missing (torch={rep.HasTorch}, torchvision={rep.HasTorchvision}, safetensors={rep.HasSafetensors}, pillow={rep.HasPillow}).";
            return rep with { Summary = status };
        }
        catch (Exception ex)
        {
            return new FoundryEnvironmentReport { NativeGpuInfo = nativeGpu, ResolvedPython = py, Summary = $"Environment probe parse error: {ex.Message}" };
        }
    }

    /// <summary>Creates an isolated .venv inside the model project directory and installs requirements.txt inside it.</summary>
    public static async Task<int> BootstrapProjectVenvAsync(
        string projectDir,
        string? basePython = null,
        IProgress<string>? log = null,
        CancellationToken ct = default)
    {
        string full = await Task.Run(() => FoundryPaths.ExpandPath(projectDir), ct).ConfigureAwait(false);
        string reqPath = Path.Combine(full, "requirements.txt");
        if (!File.Exists(reqPath))
            throw new FileNotFoundException($"requirements.txt not found in {full}. Initialize the model project first.");

        string py = await Task.Run(() => ResolvePythonExecutable(null, basePython), ct).ConfigureAwait(false)
                    ?? throw new InvalidOperationException("No system Python 3.10+ found on PATH.");

        string venvDir = Path.Combine(full, ".venv");
        if (!Directory.Exists(venvDir))
        {
            log?.Report($"[Env] Creating isolated project virtual environment at {venvDir}...");
            int rc = await RunProcessStreamingAsync(py, ["-m", "venv", venvDir], full, log, null, ct).ConfigureAwait(false);
            if (rc != 0) return rc;
        }

        string venvPy = OperatingSystem.IsWindows()
            ? Path.Combine(venvDir, "Scripts", "python.exe")
            : Path.Combine(venvDir, "bin", "python");

        var pipArgs = new List<string> { "-m", "pip", "install", "-r", reqPath };
        if (await Task.Run(HasNvidiaGpu, ct).ConfigureAwait(false))
        {
            log?.Report("[Env] NVIDIA GPU detected via nvidia-smi — enabling PyTorch CUDA wheel index.");
            pipArgs.Add("--extra-index-url");
            pipArgs.Add("https://download.pytorch.org/whl/cu124");
        }

        log?.Report($"[Env] Installing project requirements into {venvDir}...");
        return await RunProcessStreamingAsync(venvPy, pipArgs, full, log, null, ct).ConfigureAwait(false);
    }

    private static bool HasNvidiaGpu()
    {
        try
        {
            var psi = new ProcessStartInfo("nvidia-smi", "--query-gpu=name --format=csv,noheader")
            {
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                UseShellExecute = false,
                CreateNoWindow = true
            };
            using var proc = Process.Start(psi);
            return proc is not null && proc.WaitForExit(3000) && proc.ExitCode == 0;
        }
        catch
        {
            return false;
        }
    }

    /// <summary>Signals train_kernel.py to finish the current step, save a resumable checkpoint, and exit cleanly.</summary>
    public static void RequestGracefulStop(string projectDir)
    {
        if (string.IsNullOrWhiteSpace(projectDir)) return;
        try
        {
            string outDir = Path.Combine(FoundryPaths.ExpandPath(projectDir), "out");
            Directory.CreateDirectory(outDir);
            File.WriteAllText(Path.Combine(outDir, ".stop_requested"), DateTimeOffset.UtcNow.ToString("O"));
        }
        catch { }
    }

    /// <summary>Executes VAE training, latent pre-caching, DiT training, or the full from-scratch pipeline live.</summary>
    public static async Task<int> RunTrainingAsync(
        TrainingRunOptions options,
        IProgress<string>? log = null,
        IProgress<TrainingTelemetryEvent>? telemetry = null,
        CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(options);

        // Run all filesystem, registry/NAS path expansion, Python probing, and tokenizer pre-building
        // off the caller's thread so WPF UI stays 100% responsive (never triggers AppHangB1).
        var prep = await Task.Run(() =>
        {
            ct.ThrowIfCancellationRequested();
            string resolvedDir = FoundryPaths.ExpandPath(options.ProjectDirectory);
            var loadedProfile = DitBlueprint.LoadProject(resolvedDir);
            string normPhase = options.Phase.Trim().ToLowerInvariant();

            bool canRunNative = loadedProfile.Mode == FoundryMode.CleanRoomScratch && normPhase is "vae" or "precache" or "dit" or "all";
            if (options.Engine == TrainingEnginePreference.NativeCSharp && !canRunNative)
            {
                throw new NotSupportedException("Native C# Zero-Python training supports Clean-Room Scratch mode (phases: vae, precache, dit, all). Use PyTorch Kernel for Hybrid Open-Latent.");
            }

            string? resolvedPy = options.Engine == TrainingEnginePreference.NativeCSharp
                ? null
                : ResolvePythonExecutable(resolvedDir, options.PythonExecutable);

            bool useNative = options.Engine switch
            {
                TrainingEnginePreference.NativeCSharp => true,
                TrainingEnginePreference.PyTorchKernel => false,
                _ => canRunNative && loadedProfile.Backend != ComputeTarget.CloudTpuXla && (!HasNvidiaGpu() || string.IsNullOrWhiteSpace(resolvedPy))
            };

            if (!useNative && string.IsNullOrWhiteSpace(resolvedPy))
            {
                throw new InvalidOperationException("PyTorch training kernel requested, but Python was not found. Switch Engine to 'Native C# SIMD (Zero Python)' or install Python 3.10+.");
            }

            try
            {
                string staleStop = Path.Combine(resolvedDir, "out", ".stop_requested");
                if (File.Exists(staleStop)) File.Delete(staleStop);
            }
            catch { }

            string resolvedShards = string.IsNullOrWhiteSpace(options.ShardsDirOverride)
                ? Path.Combine(resolvedDir, "shards")
                : FoundryPaths.ExpandPath(options.ShardsDirOverride);
            string resolvedRaw = !string.IsNullOrWhiteSpace(options.RawImagesDirOverride)
                ? FoundryPaths.ExpandPath(options.RawImagesDirOverride)
                : (string.IsNullOrWhiteSpace(loadedProfile.RawImagesDir) ? "" : FoundryPaths.ExpandPath(loadedProfile.RawImagesDir));

            // Native C# Clean-Room Tokenizer pre-build (Zero Python, seek-only .tar caption scan!)
            if (loadedProfile.Mode == FoundryMode.CleanRoomScratch && !options.SyntheticSmokeTest)
            {
                string tokPath = Path.Combine(resolvedDir, "out", "tokenizer.json");
                if (!File.Exists(tokPath))
                {
                    bool includePriorsVocab = options.InjectCalibrationPriorsOverride ?? loadedProfile.InjectCalibrationPriors;
                    log?.Report("[Native C#] Training CleanRoomTokenizer vocabulary from dataset captions...");
                    var tok = CleanRoomTokenizer.TrainFromDataset(resolvedShards, resolvedRaw, loadedProfile.CleanRoomVocabSize, log, ct, includeVisualFundamentals: includePriorsVocab);
                    tok.Save(tokPath);
                    log?.Report($"[Native C#] Saved {tok.Vocab.Count:N0}-token vocabulary -> {tokPath}");
                }
            }

            return (Dir: resolvedDir, Profile: loadedProfile, Python: resolvedPy ?? "", UseNative: useNative, ShardsDir: resolvedShards, RawDir: resolvedRaw);
        }, ct).ConfigureAwait(false);

        if (prep.UseNative)
        {
            var gpuInfo = NativeGpuCompute.Probe();
            string engineTag = gpuInfo.IsGpuAccelerated ? $"Native C# {gpuInfo.Kind} ({gpuInfo.DeviceName})" : "Native C# AVX2/FMA SIMD";
            log?.Report($"[Train] Launching 100% {engineTag} Trainer (Zero Python | phase={options.Phase} | model={prep.Profile.ModelName})...");
            var (nativeRc, _) = await NativeScratchTrainer.RunTrainingAsync(
                options, prep.Profile, prep.Dir, prep.ShardsDir, prep.RawDir, log, telemetry, ct).ConfigureAwait(false);
            return nativeRc;
        }

        string dir = prep.Dir;
        var profile = prep.Profile;
        string py = prep.Python;
        string phase = options.Phase.Trim().ToLowerInvariant();
        string shardsDir = prep.ShardsDir;
        string rawDir = prep.RawDir;
        bool useCalibration = options.InjectCalibrationPriorsOverride ?? profile.InjectCalibrationPriors;
        bool useSmartAug = options.SmartAugmentationsOverride ?? profile.SmartAugmentations;
        bool usePatchGan = options.EnableVaePatchGanOverride ?? profile.EnableVaePatchGan;
        bool useAspectBucket = options.EnableAspectBucketingOverride ?? profile.EnableAspectBucketing;
        bool useLatentCache = options.UseLatentCacheOverride ?? true;

        if (phase is "vae" or "all" && profile.Mode == FoundryMode.CleanRoomScratch)
        {
            string completedVae = Path.Combine(dir, "out", $"{profile.ModelName}_vae.safetensors");
            if (phase == "all" && !options.SyntheticSmokeTest && File.Exists(completedVae))
            {
                log?.Report($"[Train] Found completed Clean-Room KL-VAE ({Path.GetFileName(completedVae)}) — skipping Phase 1 and continuing to Phase 2 DiT.");
            }
            else
            {
                var vaeArgs = new List<string> { "train_kernel.py", "--phase", "vae", "--config", "dit_config.json", "--shards-dir", shardsDir, "--output-dir", "out" };
                if (!string.IsNullOrWhiteSpace(rawDir)) { vaeArgs.Add("--raw-dir"); vaeArgs.Add(rawDir); }
                if (options.ResolutionOverride > 0) { vaeArgs.Add("--resolution"); vaeArgs.Add(options.ResolutionOverride.ToString(CultureInfo.InvariantCulture)); }
                if (options.MaxStepsOverride > 0) { vaeArgs.Add("--max-steps"); vaeArgs.Add(options.MaxStepsOverride.ToString(CultureInfo.InvariantCulture)); }
                if (options.BatchSizeOverride > 0) { vaeArgs.Add("--batch-size"); vaeArgs.Add(options.BatchSizeOverride.ToString(CultureInfo.InvariantCulture)); }
                if (!useCalibration) vaeArgs.Add("--no-calibration-priors");
                if (!useSmartAug) vaeArgs.Add("--no-smart-augment");
                if (!usePatchGan) vaeArgs.Add("--no-patch-gan");
                if (!useAspectBucket) vaeArgs.Add("--no-aspect-bucket");
                if (options.SyntheticSmokeTest) vaeArgs.Add("--synthetic");

                log?.Report($"[Train] Starting Phase 1 — Clean-Room KL-VAE ({profile.ModelName})...");
                var (rc, stoppedCleanly) = await RunProcessStreamingDetailedAsync(py, vaeArgs, dir, log, telemetry, ct).ConfigureAwait(false);
                if (rc != 0 || stoppedCleanly || phase == "vae") return rc;
            }
        }

        if (phase is "precache" or "all" && !options.SyntheticSmokeTest)
        {
            int res = options.ResolutionOverride > 0
                ? options.ResolutionOverride
                : (profile.Stages.Count > 0 ? profile.Stages[Math.Clamp(options.Stage - 1, 0, profile.Stages.Count - 1)].Resolution : 256);

            if (profile.Mode == FoundryMode.CleanRoomScratch)
            {
                string outDir = Path.Combine(dir, "out");
                string vaePath = Path.Combine(outDir, $"{profile.ModelName}_vae.safetensors");
                string cacheDir = NativeLatentCache.GetCacheDirectory(outDir, res, useAspectBucket);
                bool needCache = phase == "precache" ||
                    (useLatentCache && File.Exists(vaePath) && !NativeLatentCache.TryLoadValidManifest(cacheDir, vaePath, res, useAspectBucket, out _));
                if (needCache)
                {
                    var preArgs = new List<string> { "train_kernel.py", "--phase", "precache", "--config", "dit_config.json", "--shards-dir", shardsDir, "--output-dir", "out", "--resolution", res.ToString(CultureInfo.InvariantCulture) };
                    if (!string.IsNullOrWhiteSpace(rawDir)) { preArgs.Add("--raw-dir"); preArgs.Add(rawDir); }
                    if (options.BatchSizeOverride > 0) { preArgs.Add("--batch-size"); preArgs.Add(options.BatchSizeOverride.ToString(CultureInfo.InvariantCulture)); }
                    if (!useSmartAug) preArgs.Add("--no-smart-augment");
                    if (!useAspectBucket) preArgs.Add("--no-aspect-bucket");

                    log?.Report($"[Train] Pre-caching Clean-Room FP16 .dflat latents at {res}px...");
                    int rc = await RunProcessStreamingAsync(py, preArgs, dir, log, telemetry, ct).ConfigureAwait(false);
                    if (rc != 0 || phase == "precache") return rc;
                }
            }
            else if (profile.Mode == FoundryMode.HybridOpenLatent)
            {
                string latOut = $"latents_{res}";
                var preArgs = new List<string> { "train_kernel.py", "--phase", "precache", "--shards-dir", shardsDir, "--latents-dir", latOut, "--resolution", res.ToString(CultureInfo.InvariantCulture) };
                if (!string.IsNullOrWhiteSpace(rawDir)) { preArgs.Add("--raw-dir"); preArgs.Add(rawDir); }

                log?.Report($"[Train] Pre-caching Hybrid latents at {res}px...");
                int rc = await RunProcessStreamingAsync(py, preArgs, dir, log, telemetry, ct).ConfigureAwait(false);
                if (rc != 0 || phase == "precache") return rc;
            }
        }

        if (phase is "dit" or "all")
        {
            int stage = Math.Max(1, options.Stage);
            var ditArgs = new List<string>
            {
                "train_kernel.py",
                "--phase", "dit",
                "--config", "dit_config.json",
                "--shards-dir", shardsDir,
                "--output-dir", "out",
                "--backend", profile.Backend == ComputeTarget.CloudTpuXla ? "tpu" : "cuda",
                "--stage", stage.ToString(CultureInfo.InvariantCulture)
            };

            if (!string.IsNullOrWhiteSpace(rawDir)) { ditArgs.Add("--raw-dir"); ditArgs.Add(rawDir); }
            if (profile.Mode == FoundryMode.HybridOpenLatent && !options.SyntheticSmokeTest)
            {
                int res = options.ResolutionOverride > 0
                    ? options.ResolutionOverride
                    : (profile.Stages.Count > 0 ? profile.Stages[Math.Clamp(stage - 1, 0, profile.Stages.Count - 1)].Resolution : 256);
                ditArgs.Add("--latents-dir");
                ditArgs.Add($"latents_{res}");
            }
            if (stage > 1)
            {
                string prev = Path.Combine(dir, "out", $"{profile.ModelName}_stage{stage - 1}_ema.safetensors");
                if (File.Exists(prev)) { ditArgs.Add("--resume-from"); ditArgs.Add(prev); }
            }
            if (options.ResolutionOverride > 0) { ditArgs.Add("--resolution"); ditArgs.Add(options.ResolutionOverride.ToString(CultureInfo.InvariantCulture)); }
            if (options.MaxStepsOverride > 0) { ditArgs.Add("--max-steps"); ditArgs.Add(options.MaxStepsOverride.ToString(CultureInfo.InvariantCulture)); }
            if (options.BatchSizeOverride > 0) { ditArgs.Add("--batch-size"); ditArgs.Add(options.BatchSizeOverride.ToString(CultureInfo.InvariantCulture)); }
            if (!string.IsNullOrWhiteSpace(options.ValidationPrompt)) { ditArgs.Add("--val-prompt"); ditArgs.Add(options.ValidationPrompt.Trim()); }
            if (!useCalibration) ditArgs.Add("--no-calibration-priors");
            if (!useSmartAug) ditArgs.Add("--no-smart-augment");
            if (!useAspectBucket) ditArgs.Add("--no-aspect-bucket");
            if (!useLatentCache) ditArgs.Add("--no-latent-cache");
            if (options.SyntheticSmokeTest) ditArgs.Add("--synthetic");

            log?.Report($"[Train] Starting Phase 2 — Rectified Flow HavenDiT Stage {stage} ({profile.ModelName})...");
            return await RunProcessStreamingAsync(py, ditArgs, dir, log, telemetry, ct).ConfigureAwait(false);
        }

        return 0;
    }

    /// <summary>
    /// Generates a brand-new PNG image from your trained model.
    /// Clean-Room models & HavenBundle files run 100% natively in .NET 10 C# (ZERO Python required!).
    /// Only Hybrid Open-Latent models (requiring external HuggingFace FLUX/SDXL VAE + T5) fall back to train_kernel.py.
    /// </summary>
    public static async Task<string> RunGenerateAsync(
        GenerateImageOptions options,
        IProgress<string>? log = null,
        CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(options);
        var resolved = await Task.Run(() =>
        {
            string targetPath = FoundryPaths.ExpandPath(options.ProjectDirectory);
            string? ckptPath = string.IsNullOrWhiteSpace(options.DitCheckpointPath) ? null : FoundryPaths.ExpandPath(options.DitCheckpointPath);
            bool directFileBundle = File.Exists(targetPath) && targetPath.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase);
            bool explicitBundle = ckptPath is not null &&
                                  File.Exists(ckptPath) &&
                                  (ckptPath.EndsWith("_bundle.safetensors", StringComparison.OrdinalIgnoreCase) ||
                                   CheckpointInspector.Inspect(ckptPath).DetectedArchitecture == DiffusionArch.HavenBundle);
            return (TargetPath: targetPath, DirectOrExplicitBundle: directFileBundle || explicitBundle);
        }, ct).ConfigureAwait(false);

        if (resolved.DirectOrExplicitBundle)
        {
            var nativeResult = await NativeImageGenerator.GenerateAsync(options, log, ct).ConfigureAwait(false);
            return nativeResult.OutputImagePath;
        }

        string dir = resolved.TargetPath;
        var profile = await Task.Run(() => DitBlueprint.LoadProject(dir), ct).ConfigureAwait(false);

        if (profile.Mode == FoundryMode.CleanRoomScratch)
        {
            var nativeResult = await NativeImageGenerator.GenerateAsync(options, log, ct).ConfigureAwait(false);
            return nativeResult.OutputImagePath;
        }

        string py = await Task.Run(() => ResolvePythonExecutable(dir, options.PythonExecutable), ct).ConfigureAwait(false)
                    ?? throw new InvalidOperationException("Hybrid open-VAE generation requires Python + diffusers. Clean-Room models run 100% natively in C# with zero Python.");

        string outImg = string.IsNullOrWhiteSpace(options.OutputImagePath)
            ? Path.Combine(dir, "out", "generated", $"gen_{DateTime.Now:yyyyMMdd_HHmmss}_s{options.Seed}.png")
            : Path.GetFullPath(options.OutputImagePath);

        var args = new List<string>
        {
            "train_kernel.py",
            "--phase", "generate",
            "--config", "dit_config.json",
            "--output-dir", "out",
            "--prompt", options.Prompt,
            "--out", outImg,
            "--steps", Math.Clamp(options.Steps, 1, 200).ToString(CultureInfo.InvariantCulture),
            "--cfg", options.CfgScale.ToString("0.##", CultureInfo.InvariantCulture),
            "--seed", options.Seed.ToString(CultureInfo.InvariantCulture)
        };
        if (!string.IsNullOrWhiteSpace(options.NegativePrompt)) { args.Add("--negative"); args.Add(options.NegativePrompt); }
        if (!string.IsNullOrWhiteSpace(options.DitCheckpointPath)) { args.Add("--dit-path"); args.Add(options.DitCheckpointPath); }
        if (options.Resolution > 0) { args.Add("--resolution"); args.Add(options.Resolution.ToString(CultureInfo.InvariantCulture)); }
        if (options.Width > 0) { args.Add("--width"); args.Add(options.Width.ToString(CultureInfo.InvariantCulture)); }
        if (options.Height > 0) { args.Add("--height"); args.Add(options.Height.ToString(CultureInfo.InvariantCulture)); }

        int rc = await RunProcessStreamingAsync(py, args, dir, log, null, ct).ConfigureAwait(false);
        if (rc != 0) throw new InvalidOperationException($"Image generation failed with exit code {rc}.");
        return outImg;
    }

    /// <summary>Parses a structured @@FORGE_JSON telemetry line emitted by training scripts, resolving relative artifact paths against baseDir.</summary>
    public static TrainingTelemetryEvent? TryParseTelemetryLine(string? line, string? baseDir = null)
    {
        if (string.IsNullOrWhiteSpace(line) || !line.StartsWith(ForgeJsonPrefix, StringComparison.Ordinal))
            return null;

        return TryParseTelemetryJson(line.AsSpan(ForgeJsonPrefix.Length).ToString(), baseDir);
    }

    /// <summary>Parses a raw telemetry JSON object (shared by live @@FORGE_JSON stdout and persisted out/metrics.jsonl).</summary>
    public static TrainingTelemetryEvent? TryParseTelemetryJson(string? json, string? baseDir = null)
    {
        if (string.IsNullOrWhiteSpace(json))
            return null;

        try
        {
            using var doc = JsonDocument.Parse(json);
            var r = doc.RootElement;
            string sampleImg = r.TryGetProperty("sample_image", out var si) ? si.GetString() ?? "" : "";
            string ckpt = r.TryGetProperty("checkpoint", out var ck) ? ck.GetString() ?? "" : "";
            if (!string.IsNullOrWhiteSpace(baseDir))
            {
                if (!string.IsNullOrWhiteSpace(sampleImg) && !Path.IsPathRooted(sampleImg))
                    sampleImg = Path.GetFullPath(Path.Combine(baseDir, sampleImg));
                if (!string.IsNullOrWhiteSpace(ckpt) && !Path.IsPathRooted(ckpt))
                    ckpt = Path.GetFullPath(Path.Combine(baseDir, ckpt));
            }

            ColorScopeTelemetry? color = null;
            if (r.TryGetProperty("color", out var ce) && ce.ValueKind == JsonValueKind.Object)
            {
                color = new ColorScopeTelemetry
                {
                    HueTarget = ReadDoubleArray(ce, "hue_t"),
                    HueRecon = ReadDoubleArray(ce, "hue_r"),
                    SpecRTarget = ReadDoubleArray(ce, "spec_r_t"),
                    SpecGTarget = ReadDoubleArray(ce, "spec_g_t"),
                    SpecBTarget = ReadDoubleArray(ce, "spec_b_t"),
                    SpecRRecon = ReadDoubleArray(ce, "spec_r_r"),
                    SpecGRecon = ReadDoubleArray(ce, "spec_g_r"),
                    SpecBRecon = ReadDoubleArray(ce, "spec_b_r"),
                    WhiteBalanceCb = ce.TryGetProperty("wb_cb", out var wcb) && wcb.TryGetDouble(out double cbv) ? cbv : 0.0,
                    WhiteBalanceCr = ce.TryGetProperty("wb_cr", out var wcr) && wcr.TryGetDouble(out double crv) ? crv : 0.0,
                    RgbDelta = ReadDoubleArray(ce, "rgb_delta"),
                    ColorAccuracyPct = ce.TryGetProperty("color_acc", out var ca) && ca.TryGetDouble(out double cav) ? cav : -1.0
                };
            }

            return new TrainingTelemetryEvent
            {
                EventType = r.TryGetProperty("event", out var ev) ? ev.GetString() ?? "step" : "step",
                Phase = r.TryGetProperty("phase", out var ph) ? ph.GetString() ?? "dit" : "dit",
                Stage = r.TryGetProperty("stage", out var st) && st.TryGetInt32(out int sv) ? sv : 0,
                Step = r.TryGetProperty("step", out var sp) && sp.TryGetInt32(out int spv) ? spv : 0,
                TotalSteps = r.TryGetProperty("total_steps", out var ts) && ts.TryGetInt32(out int tsv) ? tsv : 0,
                Loss = r.TryGetProperty("loss", out var ls) && ls.TryGetDouble(out double lsv) ? lsv : 0.0,
                LearningRate = r.TryGetProperty("lr", out var lr) && lr.TryGetDouble(out double lrv) ? lrv : 0.0,
                StepsPerSec = r.TryGetProperty("steps_per_sec", out var sps) && sps.TryGetDouble(out double spsv) ? spsv : 0.0,
                SampleImagePath = sampleImg,
                CheckpointPath = ckpt,
                Parameters = r.TryGetProperty("params", out var pr) && pr.TryGetInt64(out long prv) ? prv : 0,
                Color = color
            };
        }
        catch
        {
            return null;
        }
    }

    private static double[] ReadDoubleArray(JsonElement obj, string propName)
    {
        if (!obj.TryGetProperty(propName, out var arr) || arr.ValueKind != JsonValueKind.Array)
            return [];
        var list = new double[arr.GetArrayLength()];
        int i = 0;
        foreach (var el in arr.EnumerateArray())
        {
            list[i++] = el.TryGetDouble(out double d) && double.IsFinite(d) ? d : 0.0;
        }
        return list;
    }

    /// <summary>Loads persisted training telemetry history from out/metrics.jsonl so loss curves & color scopes survive stops and reboots.</summary>
    public static List<TrainingTelemetryEvent> LoadMetricsHistory(string projectDir, string? phaseFilter = null, int? stageFilter = null)
    {
        var result = new List<TrainingTelemetryEvent>();
        if (string.IsNullOrWhiteSpace(projectDir)) return result;
        try
        {
            string resolved = FoundryPaths.ExpandPath(projectDir);
            string metricsPath = Path.Combine(resolved, "out", "metrics.jsonl");
            if (!File.Exists(metricsPath)) return result;

            using var fs = new FileStream(metricsPath, FileMode.Open, FileAccess.Read, FileShare.ReadWrite);
            using var sr = new StreamReader(fs, Encoding.UTF8);
            while (sr.ReadLine() is string line)
            {
                var ev = TryParseTelemetryJson(line, resolved);
                if (ev is null || ev.EventType != "step") continue;
                if (!string.IsNullOrWhiteSpace(phaseFilter) && !ev.Phase.Equals(phaseFilter, StringComparison.OrdinalIgnoreCase)) continue;
                if (stageFilter.HasValue && ev.Stage != stageFilter.Value) continue;
                result.Add(ev);
            }
        }
        catch { }
        return result;
    }

    private static async Task<int> RunProcessStreamingAsync(
        string executable,
        IReadOnlyList<string> args,
        string workingDir,
        IProgress<string>? log,
        IProgress<TrainingTelemetryEvent>? telemetry,
        CancellationToken ct)
    {
        var (rc, _) = await RunProcessStreamingDetailedAsync(executable, args, workingDir, log, telemetry, ct).ConfigureAwait(false);
        return rc;
    }

    private static async Task<(int ExitCode, bool StoppedCleanly)> RunProcessStreamingDetailedAsync(
        string executable,
        IReadOnlyList<string> args,
        string workingDir,
        IProgress<string>? log,
        IProgress<TrainingTelemetryEvent>? telemetry,
        CancellationToken ct)
    {
        var psi = new ProcessStartInfo(executable)
        {
            WorkingDirectory = workingDir,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            UseShellExecute = false,
            CreateNoWindow = true,
            StandardOutputEncoding = Encoding.UTF8,
            StandardErrorEncoding = Encoding.UTF8
        };
        psi.Environment["PYTHONUNBUFFERED"] = "1";
        foreach (string a in args) psi.ArgumentList.Add(a);

        using var proc = Process.Start(psi) ?? throw new InvalidOperationException($"Failed to start '{executable}'.");

        using var reg = ct.Register(() =>
        {
            try { if (!proc.HasExited) proc.Kill(entireProcessTree: true); } catch { }
        });

        bool stoppedCleanly = false;

        async Task PumpAsync(StreamReader reader, bool isErr)
        {
            while (await reader.ReadLineAsync().ConfigureAwait(false) is string line)
            {
                var ev = TryParseTelemetryLine(line, workingDir);
                if (ev is not null)
                {
                    telemetry?.Report(ev);
                    if (ev.EventType == "start")
                    {
                        log?.Report($"[{ev.Phase.ToUpperInvariant()}{(ev.Stage > 0 ? $" S{ev.Stage}" : "")}] Started ({ev.Parameters:N0} params | target={ev.TotalSteps:N0} steps)...");
                    }
                    else if (ev.EventType == "step")
                    {
                        string colorTag = ev.Color is { ColorAccuracyPct: >= 0 } ? $" | color={ev.Color.ColorAccuracyPct:0.0}%" : "";
                        log?.Report($"[{ev.Phase.ToUpperInvariant()}{(ev.Stage > 0 ? $" S{ev.Stage}" : "")}] step {ev.Step}/{ev.TotalSteps} | loss={ev.Loss:0.00000}{colorTag} | lr={ev.LearningRate:0.##E-0} | {ev.StepsPerSec:0.00} step/s");
                    }
                    else if (ev.EventType == "stopped")
                    {
                        stoppedCleanly = true;
                        log?.Report($"[{ev.Phase.ToUpperInvariant()}] Saved resumable stop checkpoint (step {ev.Step:N0}/{ev.TotalSteps:N0}) -> {ev.CheckpointPath}");
                    }
                    else if (ev.EventType == "done")
                    {
                        log?.Report($"[{ev.Phase.ToUpperInvariant()}] Complete -> {ev.CheckpointPath}");
                    }
                }
                else
                {
                    log?.Report(isErr ? $"[stderr] {line}" : line);
                }
            }
        }

        Task tOut = PumpAsync(proc.StandardOutput, false);
        Task tErr = PumpAsync(proc.StandardError, true);
        await Task.WhenAll(tOut, tErr, proc.WaitForExitAsync(ct)).ConfigureAwait(false);
        return (proc.ExitCode, stoppedCleanly);
    }
}
