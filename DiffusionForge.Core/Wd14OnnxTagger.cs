// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-DiffusionForge-Commercial

using System.Diagnostics;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;

namespace DiffusionForge.Core;

/// <summary>Configuration for fast local WD14 v3 ONNX image tagging (CPU / DirectML / CUDA).</summary>
public sealed record Wd14TaggerOptions
{
    public string ModelId { get; init; } = Wd14OnnxTagger.DefaultModelId;
    public double GeneralThreshold { get; init; } = 0.35;
    public double CharacterThreshold { get; init; } = 0.75;
    public int MaxTags { get; init; } = 45;
    public bool IncludeRating { get; init; } = false;
    public string? TriggerWord { get; init; }
    public string? ExcludeTags { get; init; }
    public bool OverwriteExisting { get; init; } = false;
    public int MaxImages { get; init; } = 0; // 0 = unlimited
}

/// <summary>Snapshot of local WD14 ONNX isolated environment availability.</summary>
public sealed record Wd14EnvironmentStatus
{
    public bool IsVenvPresent { get; init; }
    public bool ReusingLoraForgeVenv { get; init; }
    public required string VenvDirectory { get; init; }
    public required string PythonPath { get; init; }
    public required string Summary { get; init; }
}

/// <summary>
/// Zero-NuGet local WD14 Tagger v3 ONNX captioning engine.
/// Uses an isolated private Python venv (auto-reusing an existing LoraForge wd14-venv if present,
/// or provisioning a private DiffusionForge venv under LocalAppData / XDG_DATA_HOME), loads
/// SmilingWolf WD14 ONNX models once per batch for fast CPU/GPU literal visual tagging with zero
/// VLM refusals, low RAM (~400 MB), and NAS-safe recursive scanning via FoundryPaths.
/// </summary>
public static class Wd14OnnxTagger
{
    public const string DefaultModelId = "SmilingWolf/wd-swinv2-tagger-v3";

    private static readonly UTF8Encoding Utf8NoBom = new(encoderShouldEmitUTF8Identifier: false);

    public sealed record Wd14ModelPreset(string ShortKey, string RepoId, string Label);

    public static readonly IReadOnlyList<Wd14ModelPreset> Presets =
    [
        new("swinv2", "SmilingWolf/wd-swinv2-tagger-v3", "WD14 SwinV2 v3 (Balanced CPU, ~446 MB)"),
        new("vit", "SmilingWolf/wd-vit-tagger-v3", "WD14 ViT v3 (Fastest CPU, ~360 MB)"),
        new("convnext", "SmilingWolf/wd-convnext-tagger-v3", "WD14 ConvNeXt v3 (Fast CNN, ~370 MB)"),
        new("eva02", "SmilingWolf/wd-eva02-large-tagger-v3", "WD14 EVA02-Large v3 (Highest accuracy, ~1.2 GB)")
    ];

    private static readonly HashSet<string> KaomojiTags = new(StringComparer.OrdinalIgnoreCase)
    {
        "0_0", "(o)_(o)", "+_+", "+_-", "._.", "<o>_<o>", "<|>_<|>", "=_=", ">_<", "3_3",
        "6_9", ">_o", "@_@", "^_^", "o_o", "u_u", "x_x", "|_|", "||_||", "-_-", "t_t", "q_q"
    };

    /// <summary>Resolves shorthands (swinv2, vit, convnext, eva02), UI labels, or full Hugging Face repo IDs.</summary>
    public static string ResolveModelId(string? modelOrAlias)
    {
        if (string.IsNullOrWhiteSpace(modelOrAlias))
        {
            return DefaultModelId;
        }

        string trimmed = modelOrAlias.Trim();
        foreach (var p in Presets)
        {
            if (trimmed.Equals(p.ShortKey, StringComparison.OrdinalIgnoreCase) ||
                trimmed.Equals(p.RepoId, StringComparison.OrdinalIgnoreCase) ||
                trimmed.Equals(p.Label, StringComparison.OrdinalIgnoreCase))
            {
                return p.RepoId;
            }
        }
        return trimmed;
    }

    /// <summary>Formats a raw Danbooru tag from selected_tags.csv into clean natural-token syntax while preserving kaomoji.</summary>
    public static string FormatDanbooruTag(string rawTag)
    {
        if (string.IsNullOrWhiteSpace(rawTag)) return string.Empty;
        string t = rawTag.Trim();
        if (KaomojiTags.Contains(t)) return t;
        return t.Replace('_', ' ');
    }

    /// <summary>Returns the private Diffusion Forge data folder across Windows, Linux (XDG_DATA_HOME), and macOS.</summary>
    public static string GetAppDataRoot()
    {
        if (OperatingSystem.IsLinux())
        {
            string? xdgData = Environment.GetEnvironmentVariable("XDG_DATA_HOME");
            if (!string.IsNullOrWhiteSpace(xdgData))
            {
                return Path.Combine(xdgData.Trim(), "diffusion-forge");
            }
            string home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
            if (string.IsNullOrWhiteSpace(home)) home = Environment.GetEnvironmentVariable("HOME") ?? ".";
            return Path.Combine(home, ".local", "share", "diffusion-forge");
        }

        string baseDir = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
        if (string.IsNullOrWhiteSpace(baseDir))
        {
            baseDir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".local", "share");
        }
        return Path.Combine(baseDir, "DiffusionForge");
    }

    /// <summary>Returns the sibling LoraForge data root so an already-installed wd14-venv can be reused without duplicating downloads.</summary>
    public static string GetSiblingLoraForgeVenvDirectory()
    {
        string baseDir = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
        if (string.IsNullOrWhiteSpace(baseDir))
        {
            baseDir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".local", "share");
        }
        return Path.Combine(baseDir, "LoraForge", "wd14-venv");
    }

    public static string GetDefaultVenvDirectory() => Path.Combine(GetAppDataRoot(), "wd14-venv");

    /// <summary>Prefers DiffusionForge's own venv if present, else reuses an existing LoraForge wd14-venv, else returns DiffusionForge's default path.</summary>
    public static (string VenvDir, bool ReusingLoraForge) ResolvePreferredVenvDirectory()
    {
        string ownVenv = GetDefaultVenvDirectory();
        if (File.Exists(GetVenvPythonPath(ownVenv)))
        {
            return (ownVenv, false);
        }

        string loraVenv = GetSiblingLoraForgeVenvDirectory();
        if (File.Exists(GetVenvPythonPath(loraVenv)))
        {
            return (loraVenv, true);
        }

        return (ownVenv, false);
    }

    /// <summary>Fast, non-spawning check of whether native C# ONNX Runtime or isolated venv is ready locally.</summary>
    public static Wd14EnvironmentStatus GetEnvironmentStatus()
    {
        string? nativeOrt = NativeOnnxWd14.TryFindExistingOrtLibrary();
        if (!string.IsNullOrWhiteSpace(nativeOrt))
        {
            return new Wd14EnvironmentStatus
            {
                IsVenvPresent = true,
                ReusingLoraForgeVenv = false,
                VenvDirectory = Path.GetDirectoryName(nativeOrt) ?? NativeOnnxWd14.GetNativeOrtDirectory(),
                PythonPath = "(Native C# ONNX Runtime — Zero Python)",
                Summary = "WD14 ONNX ready (Native C# — Zero Python)"
            };
        }

        var (venvDir, reusing) = ResolvePreferredVenvDirectory();
        string py = GetVenvPythonPath(venvDir);
        bool exists = File.Exists(py);
        string summary = exists
            ? (reusing ? "WD14 ONNX ready (shared venv)" : "WD14 ONNX ready")
            : "WD14 ONNX Native C# (auto-downloads ~12 MB ORT on first run)";

        return new Wd14EnvironmentStatus
        {
            IsVenvPresent = exists,
            ReusingLoraForgeVenv = exists && reusing,
            VenvDirectory = venvDir,
            PythonPath = py,
            Summary = summary
        };
    }

    public static string GetVenvPythonPath(string? venvDir = null)
    {
        string root = venvDir ?? ResolvePreferredVenvDirectory().VenvDir;
        return RuntimeInformation.IsOSPlatform(OSPlatform.Windows)
            ? Path.Combine(root, "Scripts", "python.exe")
            : Path.Combine(root, "bin", "python");
    }

    public static string GetVenvPipPath(string? venvDir = null)
    {
        string root = venvDir ?? ResolvePreferredVenvDirectory().VenvDir;
        return RuntimeInformation.IsOSPlatform(OSPlatform.Windows)
            ? Path.Combine(root, "Scripts", "pip.exe")
            : Path.Combine(root, "bin", "pip");
    }

    public static string GetWorkerScriptPath() => Path.Combine(GetAppDataRoot(), "wd14_worker.py");

    /// <summary>Ensures an isolated private venv exists with onnxruntime, pillow, numpy, and huggingface_hub installed.</summary>
    public static async Task<string> EnsureEnvironmentAsync(
        IProgress<string>? status = null,
        CancellationToken ct = default,
        string? customVenvDir = null)
    {
        string appRoot = GetAppDataRoot();
        Directory.CreateDirectory(appRoot);

        string venvDir;
        bool reusingLora = false;
        if (!string.IsNullOrWhiteSpace(customVenvDir))
        {
            venvDir = FoundryPaths.ExpandPath(customVenvDir);
        }
        else
        {
            (venvDir, reusingLora) = ResolvePreferredVenvDirectory();
        }

        string venvPython = GetVenvPythonPath(venvDir);
        string venvPip = GetVenvPipPath(venvDir);

        if (reusingLora)
        {
            status?.Report($"[WD14] Reusing existing isolated ONNX venv: {venvDir}");
        }

        if (!File.Exists(venvPython))
        {
            var (hostExe, hostPrefixArgs) = await FindSystemPythonAsync(ct).ConfigureAwait(false);
            status?.Report($"[WD14] Creating isolated ONNX Python environment in {venvDir}...");
            var createArgs = new List<string>(hostPrefixArgs) { "-m", "venv", venvDir };
            var (code, _, stderr) = await RunCapturedProcessAsync(hostExe, createArgs, ct).ConfigureAwait(false);
            if (code != 0 || !File.Exists(venvPython))
            {
                throw new InvalidOperationException($"Failed to create Python venv at {venvDir}: {stderr.Trim()}");
            }
        }

        // Verify required packages inside the isolated venv in a single probe.
        var (probeCode, _, _) = await RunCapturedProcessAsync(
            venvPython,
            ["-c", "import onnxruntime, PIL, numpy, huggingface_hub"],
            ct).ConfigureAwait(false);

        if (probeCode != 0)
        {
            status?.Report("[WD14] Installing ONNX packages (onnxruntime, pillow, numpy, huggingface_hub) into isolated venv...");
            var (instCode, instOut, instErr) = await RunCapturedProcessAsync(
                venvPip,
                ["install", "--disable-pip-version-check", "onnxruntime", "pillow", "numpy", "huggingface_hub"],
                ct).ConfigureAwait(false);

            if (instCode != 0)
            {
                string detail = string.IsNullOrWhiteSpace(instErr) ? instOut : instErr;
                throw new InvalidOperationException(
                    $"Failed installing WD14 packages in isolated venv ({venvDir}). Ensure internet access and Python 3.10–3.14: {Truncate(detail, 400)}");
            }

            var (freezeCode, freezeOut, _) = await RunCapturedProcessAsync(venvPip, ["freeze"], ct).ConfigureAwait(false);
            if (freezeCode == 0 && !string.IsNullOrWhiteSpace(freezeOut))
            {
                await File.WriteAllTextAsync(Path.Combine(venvDir, "requirements.txt"), freezeOut, Utf8NoBom, ct).ConfigureAwait(false);
            }
        }

        // Always sync the latest worker script with pure Unix LF line endings.
        string workerPath = GetWorkerScriptPath();
        await File.WriteAllTextAsync(workerPath, EmitWorkerScript().Replace("\r\n", "\n"), Utf8NoBom, ct).ConfigureAwait(false);
        return venvPython;
    }

    /// <summary>Runs a non-destructive 1-image WD14 ONNX preview showing detected tags, rating scores, provider, and latency.</summary>
    public static async Task<VisionCaptionPreview> TestSingleImageAsync(
        string imagePath,
        Wd14TaggerOptions options,
        IProgress<string>? status = null,
        CancellationToken ct = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(imagePath);
        ArgumentNullException.ThrowIfNull(options);

        string fullPath = await Task.Run(() => FoundryPaths.ExpandPath(imagePath), ct).ConfigureAwait(false);
        if (!await Task.Run(() => File.Exists(fullPath), ct).ConfigureAwait(false))
        {
            throw new FileNotFoundException($"Image file not found: {fullPath}");
        }

        string repoId = ResolveModelId(options.ModelId);

        // Primary path: 100% Native Zero-Python C# ONNX Runtime (fast C API P/Invoke, zero venv!)
        try
        {
            status?.Report($"[WD14 Native C#] Running {repoId} on {Path.GetFileName(fullPath)} (Zero Python)...");
            using var session = await NativeOnnxWd14.OpenSessionAsync(repoId, status, ct).ConfigureAwait(false);
            var res = await Task.Run(() => session.PredictImage(fullPath, options), ct).ConfigureAwait(false);
            var rawSb = new StringBuilder();
            if (!string.IsNullOrWhiteSpace(res.Rating)) rawSb.AppendLine($"Rating    : {res.Rating}");
            if (res.Characters.Count > 0)
                rawSb.AppendLine($"Character : {string.Join(", ", res.Characters.Take(8).Select(c => $"{c.Tag} ({c.Score:0.00})"))}");
            if (res.GeneralTags.Count > 0)
                rawSb.AppendLine($"Top Tags  : {string.Join(", ", res.GeneralTags.Take(12).Select(t => $"{t.Tag} ({t.Score:0.00})"))}");

            return new VisionCaptionPreview
            {
                ImagePath = fullPath,
                ResolvedModel = $"WD14 {repoId} [{res.ProviderLabel}]",
                RawOutput = rawSb.ToString().TrimEnd(),
                CleanedCaption = res.Caption,
                WasRefusal = false,
                ElapsedMs = res.ElapsedMs
            };
        }
        catch (OperationCanceledException) { throw; }
        catch (Exception nativeEx)
        {
            status?.Report($"[WD14] Native C# ORT unavailable ({Truncate(nativeEx.Message, 140)}) — falling back to Python worker...");
        }

        string pythonExe = await EnsureEnvironmentAsync(status, ct).ConfigureAwait(false);
        string workerPath = GetWorkerScriptPath();

        status?.Report($"[WD14] Running ONNX ({repoId}) on {Path.GetFileName(fullPath)}...");
        var args = new List<string>
        {
            workerPath,
            "--single", fullPath,
            "--repo", repoId,
            "--trigger", options.TriggerWord ?? "",
            "--threshold", Math.Clamp(options.GeneralThreshold, 0.05, 0.99).ToString("0.###", CultureInfo.InvariantCulture),
            "--char-threshold", Math.Clamp(options.CharacterThreshold, 0.05, 0.99).ToString("0.###", CultureInfo.InvariantCulture),
            "--max-tags", Math.Max(1, options.MaxTags).ToString(CultureInfo.InvariantCulture),
            "--exclude-tags", options.ExcludeTags ?? ""
        };
        if (options.IncludeRating)
        {
            args.Add("--include-rating");
        }

        var (code, stdout, stderr) = await RunCapturedProcessAsync(pythonExe, args, ct).ConfigureAwait(false);
        if (code != 0)
        {
            throw new InvalidOperationException($"WD14 worker failed (exit {code}): {Truncate(string.IsNullOrWhiteSpace(stderr) ? stdout : stderr, 500)}");
        }

        return ParseSingleTestJson(stdout, fullPath, repoId);
    }

    /// <summary>
    /// Runs resumable local WD14 ONNX batch tagging across a raw dataset directory in a single loaded ONNX session,
    /// using NAS-safe recursive enumeration (FoundryPaths.SafeEnumerateFiles), writing UTF-8 .txt sidecars.
    /// </summary>
    public static async Task<VisionCaptionBatchSummary> TagDirectoryAsync(
        string directory,
        Wd14TaggerOptions options,
        IProgress<string>? progress = null,
        CancellationToken ct = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(directory);
        ArgumentNullException.ThrowIfNull(options);

        string dir = await Task.Run(() => FoundryPaths.ExpandPath(directory), ct).ConfigureAwait(false);
        if (!await Task.Run(() => Directory.Exists(dir), ct).ConfigureAwait(false))
        {
            throw new DirectoryNotFoundException($"Dataset directory not found: {dir}");
        }

        string repoId = ResolveModelId(options.ModelId);

        progress?.Report($"[WD14] Scanning images in {dir}...");
        string[] allImages = await Task.Run(() => FoundryPaths.SafeEnumerateFiles(dir)
            .Where(p => Path.GetExtension(p).ToLowerInvariant() is ".png" or ".jpg" or ".jpeg" or ".webp" or ".bmp")
            .OrderBy(p => p, StringComparer.OrdinalIgnoreCase)
            .ToArray(), ct).ConfigureAwait(false);

        IEnumerable<string> targetSeq = options.MaxImages > 0 ? allImages.Take(options.MaxImages) : allImages;
        string[] targets = targetSeq.ToArray();

        int total = targets.Length;
        int skippedExisting = 0;
        var nativeJobs = new List<(string ImagePath, string TxtPath, string RelativePath)>(total);

        await Task.Run(() =>
        {
            foreach (string imgPath in targets)
            {
                ct.ThrowIfCancellationRequested();
                string txtPath = Path.ChangeExtension(imgPath, ".txt");
                if (!options.OverwriteExisting && File.Exists(txtPath) && new FileInfo(txtPath).Length > 0)
                {
                    skippedExisting++;
                    continue;
                }
                nativeJobs.Add((imgPath, txtPath, Path.GetRelativePath(dir, imgPath)));
            }
        }, ct).ConfigureAwait(false);

        if (nativeJobs.Count == 0)
        {
            progress?.Report($"[WD14] Nothing to tag — all {skippedExisting:N0} / {total:N0} images already have non-empty .txt captions.");
            return new VisionCaptionBatchSummary
            {
                Directory = dir,
                ResolvedModel = $"WD14 ({repoId})",
                TotalImages = total,
                Captioned = 0,
                SkippedExisting = skippedExisting,
                SkippedRefusals = 0,
                Failed = 0
            };
        }

        // Primary path: 100% Native Zero-Python C# ONNX Runtime batch tagging (1 persistent session for all images!)
        bool nativeFailedInit = false;
        try
        {
            progress?.Report($"[WD14 Native C#] Queued {nativeJobs.Count:N0} images ({skippedExisting:N0} already captioned). Loading native ONNX session (Zero Python)...");
            using var session = await NativeOnnxWd14.OpenSessionAsync(repoId, progress, ct).ConfigureAwait(false);
            int natCaptioned = 0, natFailed = 0;
            await Task.Run(() =>
            {
                foreach (var (imgPath, txtPath, rel) in nativeJobs)
                {
                    ct.ThrowIfCancellationRequested();
                    try
                    {
                        var res = session.PredictImage(imgPath, options);
                        File.WriteAllText(txtPath, res.Caption, Utf8NoBom);
                        natCaptioned++;
                        int done = skippedExisting + natCaptioned + natFailed;
                        if (natCaptioned <= 5 || done % 10 == 0 || done == total)
                        {
                            progress?.Report($"[WD14 Native {done:N0}/{total:N0}] {rel} -> {Truncate(res.Caption, 88)}");
                        }
                    }
                    catch (Exception ex)
                    {
                        natFailed++;
                        if (natFailed <= 20)
                            progress?.Report($"[WD14 Native FAIL] {rel}: {Truncate(ex.Message, 120)}");
                    }
                }
            }, ct).ConfigureAwait(false);

            return new VisionCaptionBatchSummary
            {
                Directory = dir,
                ResolvedModel = $"WD14 ({repoId} [{session.ProviderLabel}])",
                TotalImages = total,
                Captioned = natCaptioned,
                SkippedExisting = skippedExisting,
                SkippedRefusals = 0,
                Failed = natFailed
            };
        }
        catch (OperationCanceledException) { throw; }
        catch (Exception nativeEx)
        {
            nativeFailedInit = true;
            progress?.Report($"[WD14] Native C# ORT unavailable ({Truncate(nativeEx.Message, 140)}) — falling back to Python worker...");
        }

        if (!nativeFailedInit) { /* unreachable */ }
        string pythonExe = await EnsureEnvironmentAsync(progress, ct).ConfigureAwait(false);
        string workerPath = GetWorkerScriptPath();

        var jobs = nativeJobs.Select(j => (object)new { image_path = j.ImagePath, txt_path = j.TxtPath, relative_path = j.RelativePath }).ToList();
        progress?.Report($"[WD14] Queued {jobs.Count:N0} images ({skippedExisting:N0} already captioned). Loading Python ONNX session...");

        string tempManifest = Path.Combine(Path.GetTempPath(), $"diffusion_forge_wd14_{Guid.NewGuid():N}.json");
        await File.WriteAllTextAsync(tempManifest, JsonSerializer.Serialize(jobs), Utf8NoBom, ct).ConfigureAwait(false);

        int captioned = 0;
        int failed = 0;
        string? fatalError = null;
        string providerLabel = repoId;

        try
        {
            var psi = new ProcessStartInfo
            {
                FileName = pythonExe,
                UseShellExecute = false,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                CreateNoWindow = true,
                StandardOutputEncoding = Encoding.UTF8,
                StandardErrorEncoding = Encoding.UTF8
            };
            psi.Environment["PYTHONUNBUFFERED"] = "1";
            psi.Environment["HF_HUB_DISABLE_PROGRESS_BARS"] = "1";

            psi.ArgumentList.Add(workerPath);
            psi.ArgumentList.Add("--manifest");
            psi.ArgumentList.Add(tempManifest);
            psi.ArgumentList.Add("--repo");
            psi.ArgumentList.Add(repoId);
            psi.ArgumentList.Add("--trigger");
            psi.ArgumentList.Add(options.TriggerWord ?? "");
            psi.ArgumentList.Add("--threshold");
            psi.ArgumentList.Add(Math.Clamp(options.GeneralThreshold, 0.05, 0.99).ToString("0.###", CultureInfo.InvariantCulture));
            psi.ArgumentList.Add("--char-threshold");
            psi.ArgumentList.Add(Math.Clamp(options.CharacterThreshold, 0.05, 0.99).ToString("0.###", CultureInfo.InvariantCulture));
            psi.ArgumentList.Add("--max-tags");
            psi.ArgumentList.Add(Math.Max(1, options.MaxTags).ToString(CultureInfo.InvariantCulture));
            psi.ArgumentList.Add("--exclude-tags");
            psi.ArgumentList.Add(options.ExcludeTags ?? "");
            if (options.IncludeRating)
            {
                psi.ArgumentList.Add("--include-rating");
            }

            using var proc = Process.Start(psi) ?? throw new InvalidOperationException("Failed to start WD14 ONNX Python worker.");
            using var cancelReg = ct.Register(() =>
            {
                try { if (!proc.HasExited) proc.Kill(entireProcessTree: true); } catch { }
            });

            var stderrTask = proc.StandardError.ReadToEndAsync(CancellationToken.None);

            while (true)
            {
                string? line = await proc.StandardOutput.ReadLineAsync(ct).ConfigureAwait(false);
                if (line is null) break;
                if (string.IsNullOrWhiteSpace(line) || line[0] != '{') continue;

                try
                {
                    using var doc = JsonDocument.Parse(line);
                    string type = doc.RootElement.TryGetProperty("type", out var tEl) ? (tEl.GetString() ?? "") : "";
                    switch (type)
                    {
                        case "status":
                            if (doc.RootElement.TryGetProperty("provider", out var provEl) &&
                                provEl.GetString() is string p && !string.IsNullOrWhiteSpace(p))
                            {
                                providerLabel = $"{repoId} [{p}]";
                            }
                            if (doc.RootElement.TryGetProperty("message", out var msgEl) &&
                                msgEl.GetString() is string msg && !string.IsNullOrWhiteSpace(msg))
                            {
                                progress?.Report($"[WD14] {msg}");
                            }
                            break;

                        case "progress":
                            bool ok = !doc.RootElement.TryGetProperty("ok", out var okEl) || okEl.GetBoolean();
                            string rel = doc.RootElement.TryGetProperty("relative_path", out var relEl) ? (relEl.GetString() ?? "") : "";
                            string preview = doc.RootElement.TryGetProperty("preview", out var prevEl) ? (prevEl.GetString() ?? "") : "";
                            if (ok)
                            {
                                captioned++;
                                int done = skippedExisting + captioned + failed;
                                if (captioned <= 5 || done % 5 == 0 || done == total)
                                {
                                    progress?.Report($"[WD14] {done:N0}/{total:N0} | {rel} -> {preview}");
                                }
                            }
                            else
                            {
                                failed++;
                                string err = doc.RootElement.TryGetProperty("error", out var errEl) ? (errEl.GetString() ?? "Unknown error") : "Unknown error";
                                int done = skippedExisting + captioned + failed;
                                progress?.Report($"[WD14 ERR] {done:N0}/{total:N0} | {rel}: {err}");
                            }
                            break;

                        case "fatal":
                            fatalError = doc.RootElement.TryGetProperty("error", out var fatEl) ? fatEl.GetString() : "WD14 fatal error";
                            break;
                    }
                }
                catch
                {
                    // Ignore non-protocol chatter lines.
                }
            }

            await proc.WaitForExitAsync(ct).ConfigureAwait(false);
            string stderr = await stderrTask.ConfigureAwait(false);

            if (!string.IsNullOrWhiteSpace(fatalError))
            {
                throw new InvalidOperationException(fatalError);
            }
            if (proc.ExitCode != 0)
            {
                throw new InvalidOperationException($"WD14 worker exited with code {proc.ExitCode}: {Truncate(stderr, 350)}");
            }
        }
        finally
        {
            try { if (File.Exists(tempManifest)) File.Delete(tempManifest); } catch { }
        }

        return new VisionCaptionBatchSummary
        {
            Directory = dir,
            ResolvedModel = $"WD14 ({providerLabel})",
            TotalImages = total,
            Captioned = captioned,
            SkippedExisting = skippedExisting,
            SkippedRefusals = 0,
            Failed = failed
        };
    }

    /// <summary>Parses JSON stdout from wd14_worker.py --single into a VisionCaptionPreview.</summary>
    public static VisionCaptionPreview ParseSingleTestJson(string stdout, string imagePath, string repoId)
    {
        string? jsonLine = stdout
            .Split(['\r', '\n'], StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
            .LastOrDefault(l => l.StartsWith('{') && l.EndsWith('}'));

        if (string.IsNullOrWhiteSpace(jsonLine))
        {
            throw new InvalidDataException($"WD14 worker did not return valid JSON output: {Truncate(stdout, 300)}");
        }

        using var doc = JsonDocument.Parse(jsonLine);
        var root = doc.RootElement;

        string caption = root.TryGetProperty("caption", out var capEl) ? (capEl.GetString() ?? "") : "";
        string provider = root.TryGetProperty("provider", out var pEl) ? (pEl.GetString() ?? "CPU") : "CPU";
        long elapsedMs = root.TryGetProperty("elapsed_ms", out var msEl) && msEl.TryGetInt64(out long ms) ? ms : 0;

        var rawSb = new StringBuilder();
        if (root.TryGetProperty("rating", out var rEl) && rEl.GetString() is string rStr && !string.IsNullOrWhiteSpace(rStr))
        {
            rawSb.AppendLine($"Rating    : {rStr}");
        }
        if (root.TryGetProperty("characters", out var charsEl) && charsEl.ValueKind == JsonValueKind.Array && charsEl.GetArrayLength() > 0)
        {
            var ch = charsEl.EnumerateArray().Select(c => $"{c.GetProperty("tag").GetString()} ({c.GetProperty("score").GetDouble():0.00})");
            rawSb.AppendLine($"Character : {string.Join(", ", ch)}");
        }
        if (root.TryGetProperty("general_tags", out var genEl) && genEl.ValueKind == JsonValueKind.Array)
        {
            var gt = genEl.EnumerateArray().Select(g => $"{g.GetProperty("tag").GetString()} ({g.GetProperty("score").GetDouble():0.00})");
            rawSb.AppendLine($"Tags      : {string.Join(", ", gt)}");
        }

        return new VisionCaptionPreview
        {
            ImagePath = imagePath,
            ResolvedModel = $"WD14 ({repoId} [{provider}])",
            RawOutput = rawSb.ToString().Trim(),
            CleanedCaption = caption,
            WasRefusal = false,
            ElapsedMs = elapsedMs
        };
    }

    /// <summary>Emits the self-contained local WD14 ONNX worker Python script.</summary>
    public static string EmitWorkerScript() => """
        #!/usr/bin/env python3
        # Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
        # SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-DiffusionForge-Commercial
        import argparse
        import csv
        import json
        import os
        import sys
        import time
        from pathlib import Path

        import numpy as np
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from PIL import Image, ImageOps

        KAOMOJI = {
            "0_0", "(o)_(o)", "+_+", "+_-", "._.", "<o>_<o>", "<|>_<|>", "=_=", ">_<", "3_3",
            "6_9", ">_o", "@_@", "^_^", "o_o", "u_u", "x_x", "|_|", "||_||", "-_-", "t_t", "q_q"
        }


        def emit(obj: dict):
            sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
            sys.stdout.flush()


        def fmt_tag(raw: str) -> str:
            t = raw.strip()
            return t if t in KAOMOJI else t.replace("_", " ")


        def load_wd14(repo_id: str):
            ort.set_default_logger_severity(3)
            model_path = hf_hub_download(repo_id=repo_id, filename="model.onnx")
            tags_path = hf_hub_download(repo_id=repo_id, filename="selected_tags.csv")

            tag_names = []
            rating_indices = []
            general_indices = []
            char_indices = []
            with open(tags_path, "r", encoding="utf-8") as f:
                for idx, row in enumerate(csv.DictReader(f)):
                    tag_names.append(row["name"])
                    cat = int(row["category"])
                    if cat == 9:
                        rating_indices.append(idx)
                    elif cat == 0:
                        general_indices.append(idx)
                    elif cat == 4:
                        char_indices.append(idx)

            avail = ort.get_available_providers()
            preferred = [p for p in ["CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"] if p in avail]
            if not preferred:
                preferred = avail

            so = ort.SessionOptions()
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            so.intra_op_num_threads = max(1, min(os.cpu_count() or 4, 8))
            so.inter_op_num_threads = 1

            sess = ort.InferenceSession(model_path, sess_options=so, providers=preferred)
            active_provider = sess.get_providers()[0] if sess.get_providers() else "CPUExecutionProvider"
            inp = sess.get_inputs()[0]
            target_size = int(inp.shape[1]) if isinstance(inp.shape[1], int) and inp.shape[1] > 0 else 448
            return sess, inp.name, target_size, tag_names, rating_indices, char_indices, general_indices, active_provider


        def preprocess_image(image_path: str, target_size: int) -> np.ndarray:
            with Image.open(image_path) as raw_img:
                img = ImageOps.exif_transpose(raw_img)
                if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
                    rgba = img.convert("RGBA")
                    bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                    img = Image.alpha_composite(bg, rgba).convert("RGB")
                else:
                    img = img.convert("RGB")

                w, h = img.size
                side = max(w, h)
                canvas = Image.new("RGB", (side, side), (255, 255, 255))
                canvas.paste(img, ((side - w) // 2, (side - h) // 2))
                if side != target_size:
                    canvas = canvas.resize((target_size, target_size), Image.BICUBIC)

                arr = np.asarray(canvas, dtype=np.float32)
                arr = arr[:, :, ::-1]  # RGB -> BGR per SmilingWolf WD14 spec
                return np.expand_dims(arr, axis=0)


        def infer_one(sess, input_name, target_size, tag_names, rating_indices, char_indices, general_indices,
                      image_path: str, trigger: str, threshold: float, char_threshold: float,
                      include_rating: bool, exclude_set: set, max_tags: int):
            arr = preprocess_image(image_path, target_size)
            probs = sess.run(None, {input_name: arr})[0][0]

            ratings = [(fmt_tag(tag_names[i]), float(probs[i])) for i in rating_indices]
            ratings.sort(key=lambda x: x[1], reverse=True)
            top_rating = f"{ratings[0][0]} ({ratings[0][1]:.2f})" if ratings else ""

            chars = [(fmt_tag(tag_names[i]), float(probs[i])) for i in char_indices if float(probs[i]) >= char_threshold]
            chars.sort(key=lambda x: x[1], reverse=True)

            generals = [(fmt_tag(tag_names[i]), float(probs[i])) for i in general_indices if float(probs[i]) >= threshold]
            generals.sort(key=lambda x: x[1], reverse=True)

            seen = set()
            final_tags = []

            def try_add(tok: str):
                t = tok.strip()
                if not t:
                    return
                low = t.lower()
                if low in exclude_set or low in seen:
                    return
                seen.add(low)
                final_tags.append(t)

            if trigger:
                try_add(trigger)
            if include_rating and ratings:
                try_add(f"rating {ratings[0][0]}")
            for tag, _ in chars:
                if len(final_tags) >= max_tags:
                    break
                try_add(tag)
            for tag, _ in generals:
                if len(final_tags) >= max_tags:
                    break
                try_add(tag)

            return ", ".join(final_tags), top_rating, chars, generals


        def main():
            ap = argparse.ArgumentParser()
            ap.add_argument("--repo", default="SmilingWolf/wd-swinv2-tagger-v3")
            ap.add_argument("--single", default="")
            ap.add_argument("--manifest", default="")
            ap.add_argument("--trigger", default="")
            ap.add_argument("--threshold", type=float, default=0.35)
            ap.add_argument("--char-threshold", type=float, default=0.75)
            ap.add_argument("--include-rating", action="store_true")
            ap.add_argument("--exclude-tags", default="")
            ap.add_argument("--max-tags", type=int, default=45)
            args = ap.parse_args()

            exclude_set = {t.strip().lower().replace("_", " ") for t in args.exclude_tags.split(",") if t.strip()}

            try:
                if args.manifest:
                    emit({"type": "status", "message": f"Loading WD14 ONNX model {args.repo} (cached after first download)..."})
                sess, input_name, target_size, tag_names, rating_indices, char_indices, general_indices, provider = load_wd14(args.repo)
            except Exception as ex:
                if args.manifest:
                    emit({"type": "fatal", "error": f"Failed to load {args.repo}: {ex}"})
                else:
                    sys.stderr.write(f"Failed to load {args.repo}: {ex}\n")
                sys.exit(1)

            if args.single:
                t0 = time.perf_counter()
                caption, top_rating, chars, generals = infer_one(
                    sess, input_name, target_size, tag_names, rating_indices, char_indices, general_indices,
                    args.single, args.trigger, args.threshold, args.char_threshold,
                    args.include_rating, exclude_set, args.max_tags
                )
                ms = int((time.perf_counter() - t0) * 1000)
                emit({
                    "caption": caption,
                    "rating": top_rating,
                    "characters": [{"tag": t, "score": round(s, 4)} for t, s in chars],
                    "general_tags": [{"tag": t, "score": round(s, 4)} for t, s in generals[:args.max_tags]],
                    "elapsed_ms": ms,
                    "provider": provider
                })
                return

            if args.manifest:
                emit({"type": "status", "message": f"Loaded {args.repo} on {provider} ({target_size}x{target_size}). Tagging batch...", "provider": provider})
                jobs = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
                for job in jobs:
                    img_path = job["image_path"]
                    txt_path = job["txt_path"]
                    rel = job["relative_path"]
                    try:
                        caption, _, _, _ = infer_one(
                            sess, input_name, target_size, tag_names, rating_indices, char_indices, general_indices,
                            img_path, args.trigger, args.threshold, args.char_threshold,
                            args.include_rating, exclude_set, args.max_tags
                        )
                        Path(txt_path).write_text(caption, encoding="utf-8", newline="\n")
                        preview = caption if len(caption) <= 84 else caption[:81] + "..."
                        emit({
                            "type": "progress",
                            "ok": True,
                            "relative_path": rel,
                            "stem": Path(img_path).stem,
                            "caption": caption,
                            "preview": preview
                        })
                    except Exception as ex:
                        emit({"type": "progress", "ok": False, "relative_path": rel, "error": str(ex)})
                emit({"type": "summary", "done": True})


        if __name__ == "__main__":
            main()
        """;

    private static async Task<(string Exe, string[] PrefixArgs)> FindSystemPythonAsync(CancellationToken ct)
    {
        var candidates = RuntimeInformation.IsOSPlatform(OSPlatform.Windows)
            ? new (string Exe, string[] Args)[] { ("python", []), ("py", ["-3"]), ("python3", []) }
            : new (string Exe, string[] Args)[] { ("python3", []), ("python", []) };

        foreach (var (exe, prefix) in candidates)
        {
            try
            {
                var args = new List<string>(prefix) { "--version" };
                var (code, _, _) = await RunCapturedProcessAsync(exe, args, ct).ConfigureAwait(false);
                if (code == 0)
                {
                    return (exe, prefix);
                }
            }
            catch
            {
                // Try next Python launcher.
            }
        }

        throw new InvalidOperationException("Python 3 was not found on PATH. Install Python 3.10+ to use the Local WD14 ONNX Tagger.");
    }

    private static async Task<(int ExitCode, string Stdout, string Stderr)> RunCapturedProcessAsync(
        string fileName,
        IEnumerable<string> arguments,
        CancellationToken ct)
    {
        var psi = new ProcessStartInfo
        {
            FileName = fileName,
            UseShellExecute = false,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            CreateNoWindow = true,
            StandardOutputEncoding = Encoding.UTF8,
            StandardErrorEncoding = Encoding.UTF8
        };
        psi.Environment["HF_HUB_DISABLE_PROGRESS_BARS"] = "1";
        foreach (string arg in arguments)
        {
            psi.ArgumentList.Add(arg);
        }

        using var proc = Process.Start(psi) ?? throw new InvalidOperationException($"Failed to launch '{fileName}'.");
        using var cancelReg = ct.Register(() =>
        {
            try { if (!proc.HasExited) proc.Kill(entireProcessTree: true); } catch { }
        });

        var outTask = proc.StandardOutput.ReadToEndAsync(CancellationToken.None);
        var errTask = proc.StandardError.ReadToEndAsync(CancellationToken.None);
        await proc.WaitForExitAsync(ct).ConfigureAwait(false);
        return (proc.ExitCode, await outTask.ConfigureAwait(false), await errTask.ConfigureAwait(false));
    }

    private static string Truncate(string s, int max) => s.Length <= max ? s : s[..max] + "...";
}
