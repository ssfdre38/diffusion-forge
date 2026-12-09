// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-DiffusionForge-Commercial

using System.Collections.Concurrent;
using System.Globalization;
using System.Net;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;

namespace DiffusionForge.Core;

/// <summary>Configuration for the zero-NuGet native .NET 10 Diffusion Forge HTTP/REST API Server.</summary>
public sealed record DiffusionForgeApiOptions
{
    /// <summary>Project directory, workspace directory, or direct path to a portable HavenBundle .safetensors file.</summary>
    public required string TargetPath { get; init; }
    public string Host { get; init; } = "127.0.0.1";
    public int Port { get; init; } = 18810;
    /// <summary>Optional Bearer / X-API-Key secret. Strongly recommended whenever Host is non-loopback.</summary>
    public string? ApiKey { get; init; }
    /// <summary>When true, exposes /v1/forge/* endpoints (blueprint, doctor, init, curate, tokenize, train, package, jobs).</summary>
    public bool EnableForgeEndpoints { get; init; } = true;
    /// <summary>When true, emits permissive CORS headers for browser-based UIs.</summary>
    public bool EnableCors { get; init; } = true;
    /// <summary>Optional explicit checkpoint or HavenBundle .safetensors to preload hot into RAM at startup.</summary>
    public string? DefaultModelPath { get; init; }
}

/// <summary>Live status snapshot of an asynchronous background job (curate, train, package) exposed over /v1/forge/jobs.</summary>
public sealed class ForgeApiJob
{
    private readonly object _sync = new();
    private readonly List<string> _logs = new();

    public required string Id { get; init; }
    public required string Kind { get; init; }
    public DateTime StartedUtc { get; init; } = DateTime.UtcNow;
    public DateTime? CompletedUtc { get; private set; }
    public string Status { get; private set; } = "running"; // running | completed | failed | cancelled
    public string? Error { get; private set; }
    public object? Result { get; private set; }
    public TrainingTelemetryEvent? LatestTelemetry { get; private set; }
    internal CancellationTokenSource Cts { get; } = new();

    internal void AppendLog(string line)
    {
        lock (_sync)
        {
            _logs.Add(line);
            if (_logs.Count > 250) _logs.RemoveAt(0);
        }
    }

    internal void UpdateTelemetry(TrainingTelemetryEvent ev)
    {
        lock (_sync) { LatestTelemetry = ev; }
    }

    internal void MarkCompleted(object? result)
    {
        lock (_sync)
        {
            Status = "completed";
            Result = result;
            CompletedUtc = DateTime.UtcNow;
        }
    }

    internal void MarkFailed(string error)
    {
        lock (_sync)
        {
            Status = "failed";
            Error = error;
            CompletedUtc = DateTime.UtcNow;
        }
    }

    internal void MarkCancelled()
    {
        lock (_sync)
        {
            Status = "cancelled";
            CompletedUtc = DateTime.UtcNow;
        }
    }

    public object ToDto()
    {
        lock (_sync)
        {
            return new
            {
                id = Id,
                kind = Kind,
                status = Status,
                started_utc = StartedUtc,
                completed_utc = CompletedUtc,
                error = Error,
                telemetry = LatestTelemetry,
                result = Result,
                logs = _logs.ToArray()
            };
        }
    }
}

/// <summary>
/// 100% Native zero-NuGet .NET 10 HTTP/REST API server built on BCL HttpListener.
/// Serves OpenAI-compatible /v1/images/generations & /v1/models using hot-loaded NativeImageGenerator RAM weights
/// (ZERO Python required for Clean-Room / HavenBundle serving!) plus optional /v1/forge/* studio automation APIs.
/// </summary>
public sealed class DiffusionForgeApiServer : IAsyncDisposable
{
    private const int MaxRequestBodyBytes = 2 * 1024 * 1024;
    private static readonly JsonSerializerOptions JsonOpts = new()
    {
        PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower,
        WriteIndented = true
    };

    private readonly DiffusionForgeApiOptions _options;
    private readonly IProgress<string>? _log;
    private readonly string _workspaceRoot;
    private readonly string? _standaloneBundlePath;
    private readonly HttpListener _listener = new();
    private readonly CancellationTokenSource _shutdownCts = new();
    private readonly SemaphoreSlim _inferLock = new(1, 1);
    private readonly ConcurrentDictionary<string, ForgeApiJob> _jobs = new(StringComparer.OrdinalIgnoreCase);
    private readonly ConcurrentDictionary<string, string> _generatedFiles = new(StringComparer.OrdinalIgnoreCase);

    private LoadedCleanRoomModel? _cachedModel;
    private Task? _acceptLoop;
    private bool _disposed;

    public string BaseUrl { get; }
    public bool IsRunning => _listener.IsListening && !_disposed;
    public string? ActiveModelId => _cachedModel?.ModelId;

    public DiffusionForgeApiServer(DiffusionForgeApiOptions options, IProgress<string>? log = null)
    {
        _options = options ?? throw new ArgumentNullException(nameof(options));
        _log = log;

        string fullTarget = FoundryPaths.ExpandPath(options.TargetPath);
        if (File.Exists(fullTarget) && fullTarget.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase))
        {
            _standaloneBundlePath = fullTarget;
            _workspaceRoot = Path.GetDirectoryName(fullTarget) ?? Environment.CurrentDirectory;
        }
        else
        {
            _workspaceRoot = fullTarget;
            _standaloneBundlePath = !string.IsNullOrWhiteSpace(options.DefaultModelPath) && File.Exists(FoundryPaths.ExpandPath(options.DefaultModelPath))
                ? FoundryPaths.ExpandPath(options.DefaultModelPath)
                : null;
        }

        string host = string.IsNullOrWhiteSpace(options.Host) ? "127.0.0.1" : options.Host.Trim();
        int port = options.Port is > 0 and <= 65535 ? options.Port : 18810;
        string prefixHost = host is "0.0.0.0" or "*" or "+" ? "+" : host;
        string displayHost = host is "0.0.0.0" or "*" or "+" ? "127.0.0.1" : host;
        BaseUrl = $"http://{displayHost}:{port}";
        _listener.Prefixes.Add($"http://{prefixHost}:{port}/");
    }

    public void Start()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_listener.IsListening) return;

        bool isLoopback = _options.Host is "127.0.0.1" or "localhost" or "::1";
        if (!isLoopback && string.IsNullOrWhiteSpace(_options.ApiKey))
        {
            _log?.Report("[API WARN] Listening on non-loopback interface without --api-key! Consider setting --api-key for security.");
        }

        _listener.Start();
        _log?.Report($"[API] Diffusion Forge Native .NET 10 HTTP API listening at {BaseUrl} (Zero-Python Clean-Room Engine)");
        if (!string.IsNullOrWhiteSpace(_options.ApiKey))
        {
            _log?.Report("[API] Bearer / X-API-Key authentication ENABLED.");
        }

        // Best-effort hot preload if a trained model or HavenBundle is already present
        TryWarmupDefaultModel();
        _acceptLoop = Task.Run(() => AcceptLoopAsync(_shutdownCts.Token));
    }

    private void TryWarmupDefaultModel()
    {
        try
        {
            string? resolved = ResolveModelCheckpointPath(null);
            if (resolved is not null && File.Exists(resolved))
            {
                _cachedModel = NativeImageGenerator.LoadModel(_workspaceRoot, resolved, _log);
                _log?.Report($"[API] Hot-loaded Clean-Room model into RAM: {_cachedModel.ModelId} (default {_cachedModel.DefaultResolution}px)");
            }
        }
        catch (Exception ex)
        {
            _log?.Report($"[API] Deferring model load until weights exist: {ex.Message}");
        }
    }

    private async Task AcceptLoopAsync(CancellationToken ct)
    {
        while (!ct.IsCancellationRequested && _listener.IsListening)
        {
            HttpListenerContext ctx;
            try
            {
                ctx = await _listener.GetContextAsync().ConfigureAwait(false);
            }
            catch (HttpListenerException) { break; }
            catch (ObjectDisposedException) { break; }
            catch (Exception ex)
            {
                _log?.Report($"[API] Listener error: {ex.Message}");
                continue;
            }

            _ = Task.Run(() => HandleContextAsync(ctx, ct), ct);
        }
    }

    private async Task HandleContextAsync(HttpListenerContext ctx, CancellationToken ct)
    {
        var req = ctx.Request;
        var resp = ctx.Response;
        string path = (req.Url?.AbsolutePath ?? "/").TrimEnd('/');
        if (string.IsNullOrEmpty(path)) path = "/";
        string method = req.HttpMethod.ToUpperInvariant();

        try
        {
            resp.Headers["X-DiffusionForge-Engine"] = "Native-DotNet10-SIMD";
            resp.Headers["X-DiffusionForge-License"] = "AGPL-3.0-only OR Commercial";
            if (_options.EnableCors)
            {
                resp.Headers["Access-Control-Allow-Origin"] = "*";
                resp.Headers["Access-Control-Allow-Headers"] = "Authorization, Content-Type, X-API-Key, Accept";
                resp.Headers["Access-Control-Allow-Methods"] = "GET, POST, DELETE, OPTIONS";
            }

            if (method == "OPTIONS")
            {
                resp.StatusCode = 204;
                resp.Close();
                return;
            }

            // Public liveness endpoint (never exposes secrets)
            if (method == "GET" && path == "/health")
            {
                await WriteJsonAsync(resp, 200, new
                {
                    status = "ok",
                    service = "diffusion-forge",
                    version = "0.1.0",
                    zero_python_inference = true,
                    auth_required = !string.IsNullOrWhiteSpace(_options.ApiKey),
                    forge_endpoints_enabled = _options.EnableForgeEndpoints,
                    loaded_model = _cachedModel?.ModelId,
                    active_jobs = _jobs.Values.Count(j => j.Status == "running"),
                    license = "AGPL-3.0-only OR LicenseRef-DiffusionForge-Commercial"
                }).ConfigureAwait(false);
                return;
            }

            if (!IsAuthorized(req))
            {
                await WriteJsonAsync(resp, 401, new { error = new { message = "Unauthorized. Supply Authorization: Bearer <api_key> or X-API-Key header.", type = "auth_error" } }).ConfigureAwait(false);
                return;
            }

            // Discovery index
            if (method == "GET" && path == "/")
            {
                await WriteJsonAsync(resp, 200, new
                {
                    service = "Diffusion Forge Native .NET 10 HTTP API",
                    base_url = BaseUrl,
                    endpoints = new[]
                    {
                        "GET  /health",
                        "GET  /v1/models",
                        "POST /v1/images/generations",
                        "GET  /v1/images/files/{filename}",
                        "GET  /v1/forge/blueprint?mode=clean-room&preset=micro&backend=local",
                        "GET  /v1/forge/doctor",
                        "POST /v1/forge/init",
                        "POST /v1/forge/caption",
                        "POST /v1/forge/curate",
                        "POST /v1/forge/tokenize",
                        "POST /v1/forge/train",
                        "POST /v1/forge/package",
                        "GET  /v1/forge/inspect?path=...",
                        "GET  /v1/forge/jobs",
                        "GET  /v1/forge/jobs/{id}",
                        "DELETE /v1/forge/jobs/{id}"
                    }
                }).ConfigureAwait(false);
                return;
            }

            if (method == "GET" && path == "/v1/models")
            {
                await HandleListModelsAsync(resp).ConfigureAwait(false);
                return;
            }

            if (method == "POST" && path == "/v1/images/generations")
            {
                await HandleImageGenerationAsync(req, resp, ct).ConfigureAwait(false);
                return;
            }

            if (method == "GET" && path.StartsWith("/v1/images/files/", StringComparison.OrdinalIgnoreCase))
            {
                await HandleGetGeneratedImageFileAsync(path["/v1/images/files/".Length..], resp).ConfigureAwait(false);
                return;
            }

            // Forge Studio Control Endpoints
            if (path.StartsWith("/v1/forge/", StringComparison.OrdinalIgnoreCase))
            {
                if (!_options.EnableForgeEndpoints)
                {
                    await WriteJsonAsync(resp, 403, new { error = new { message = "Forge management endpoints are disabled (server running in --inference-only mode)." } }).ConfigureAwait(false);
                    return;
                }

                if (method == "GET" && path == "/v1/forge/blueprint")
                {
                    await HandleBlueprintAsync(req, resp).ConfigureAwait(false);
                    return;
                }
                if (method == "GET" && path == "/v1/forge/doctor")
                {
                    var rep = await FoundryRuntime.ProbeEnvironmentAsync(_workspaceRoot, null, ct).ConfigureAwait(false);
                    await WriteJsonAsync(resp, 200, rep).ConfigureAwait(false);
                    return;
                }
                if (method == "POST" && path == "/v1/forge/init")
                {
                    await HandleForgeInitAsync(req, resp).ConfigureAwait(false);
                    return;
                }
                if (method == "POST" && path == "/v1/forge/caption")
                {
                    await HandleForgeCaptionAsync(req, resp).ConfigureAwait(false);
                    return;
                }
                if (method == "POST" && path == "/v1/forge/tokenize")
                {
                    await HandleForgeTokenizeAsync(req, resp).ConfigureAwait(false);
                    return;
                }
                if (method == "POST" && path == "/v1/forge/curate")
                {
                    await HandleForgeCurateAsync(req, resp).ConfigureAwait(false);
                    return;
                }
                if (method == "POST" && path == "/v1/forge/train")
                {
                    await HandleForgeTrainAsync(req, resp).ConfigureAwait(false);
                    return;
                }
                if (method == "POST" && path == "/v1/forge/package")
                {
                    await HandleForgePackageAsync(req, resp).ConfigureAwait(false);
                    return;
                }
                if (method == "GET" && path == "/v1/forge/inspect")
                {
                    await HandleForgeInspectAsync(req, resp).ConfigureAwait(false);
                    return;
                }
                if (method == "GET" && path == "/v1/forge/jobs")
                {
                    var list = _jobs.Values.OrderByDescending(j => j.StartedUtc).Select(j => j.ToDto()).ToArray();
                    await WriteJsonAsync(resp, 200, new { jobs = list }).ConfigureAwait(false);
                    return;
                }
                if (path.StartsWith("/v1/forge/jobs/", StringComparison.OrdinalIgnoreCase))
                {
                    string jobId = path["/v1/forge/jobs/".Length..];
                    if (!_jobs.TryGetValue(jobId, out var job))
                    {
                        await WriteJsonAsync(resp, 404, new { error = new { message = $"Job '{jobId}' not found." } }).ConfigureAwait(false);
                        return;
                    }
                    if (method == "GET")
                    {
                        await WriteJsonAsync(resp, 200, job.ToDto()).ConfigureAwait(false);
                        return;
                    }
                    if (method == "DELETE")
                    {
                        job.Cts.Cancel();
                        job.MarkCancelled();
                        await WriteJsonAsync(resp, 200, job.ToDto()).ConfigureAwait(false);
                        return;
                    }
                }
            }

            await WriteJsonAsync(resp, 404, new { error = new { message = $"Route not found: {method} {path}" } }).ConfigureAwait(false);
        }
        catch (InvalidOperationException ex) when (ex.Message.Contains("too large", StringComparison.OrdinalIgnoreCase))
        {
            await TryWriteErrorAsync(resp, 413, ex.Message).ConfigureAwait(false);
        }
        catch (UnauthorizedAccessException ex)
        {
            await TryWriteErrorAsync(resp, 403, ex.Message).ConfigureAwait(false);
        }
        catch (FileNotFoundException ex)
        {
            await TryWriteErrorAsync(resp, 404, ex.Message).ConfigureAwait(false);
        }
        catch (ArgumentException ex)
        {
            await TryWriteErrorAsync(resp, 400, ex.Message).ConfigureAwait(false);
        }
        catch (JsonException ex)
        {
            await TryWriteErrorAsync(resp, 400, $"Invalid JSON request body: {ex.Message}").ConfigureAwait(false);
        }
        catch (OperationCanceledException)
        {
            await TryWriteErrorAsync(resp, 499, "Request cancelled.").ConfigureAwait(false);
        }
        catch (Exception ex)
        {
            _log?.Report($"[API Error] {method} {path}: {ex.Message}");
            await TryWriteErrorAsync(resp, 500, ex.Message).ConfigureAwait(false);
        }
    }

    // ==================== OPENAI-COMPATIBLE MODELS & IMAGE GENERATION ====================

    private Task HandleListModelsAsync(HttpListenerResponse resp)
    {
        var discovered = DiscoverAvailableModels();
        long now = DateTimeOffset.UtcNow.ToUnixTimeSeconds();
        var data = discovered.Select(m => new
        {
            id = m.Id,
            @object = "model",
            created = now,
            owned_by = "diffusion-forge",
            architecture = m.Architecture,
            loaded_in_ram = string.Equals(_cachedModel?.SourcePath, m.FullPath, StringComparison.OrdinalIgnoreCase)
        }).ToArray();

        return WriteJsonAsync(resp, 200, new { @object = "list", data });
    }

    private async Task HandleImageGenerationAsync(HttpListenerRequest req, HttpListenerResponse resp, CancellationToken ct)
    {
        using var doc = await ReadJsonBodyAsync(req, ct).ConfigureAwait(false);
        var root = doc.RootElement;

        string prompt = GetJsonString(root, "prompt", "").Trim();
        if (string.IsNullOrWhiteSpace(prompt))
            throw new ArgumentException("Missing required 'prompt' field.");

        string negative = GetJsonString(root, "negative_prompt", "");
        string? requestedModel = GetJsonStringOrNull(root, "model");
        int n = Math.Clamp(GetJsonInt(root, "n", 1), 1, 4);
        int steps = Math.Clamp(GetJsonInt(root, "steps", 28), 1, 150);
        double cfg = Math.Clamp(GetJsonDouble(root, "cfg_scale", GetJsonDouble(root, "cfg", 5.0)), 1.0, 20.0);
        int baseSeed = GetJsonInt(root, "seed", Random.Shared.Next(1, 999999));
        var (resolution, reqWidth, reqHeight) = ParseRequestedDimensions(root);
        string responseFormat = GetJsonString(root, "response_format", "b64_json").ToLowerInvariant();
        if (responseFormat == "b64_json" && (req.Headers["Accept"]?.Contains("image/png", StringComparison.OrdinalIgnoreCase) ?? false) && n == 1)
        {
            responseFormat = "png";
        }

        string ckptPath = ResolveModelCheckpointPath(requestedModel)
                          ?? throw new FileNotFoundException($"No trained Clean-Room model or HavenBundle found for '{requestedModel ?? "default"}'.");

        await _inferLock.WaitAsync(ct).ConfigureAwait(false);
        try
        {
            var loaded = EnsureModelLoaded(ckptPath);
            var results = new List<NativeGenerateBytesResult>(n);
            for (int i = 0; i < n; i++)
            {
                int seed = baseSeed + i;
                var imgRes = await Task.Run(() => NativeImageGenerator.GeneratePngBytes(
                    loaded, prompt, negative, steps, cfg, resolution, seed, _log, ct, width: reqWidth, height: reqHeight), ct).ConfigureAwait(false);
                results.Add(imgRes);
            }

            if (responseFormat == "png" && results.Count == 1)
            {
                var r0 = results[0];
                resp.StatusCode = 200;
                resp.ContentType = "image/png";
                resp.Headers["X-Image-Width"] = r0.Width.ToString(CultureInfo.InvariantCulture);
                resp.Headers["X-Image-Height"] = r0.Height.ToString(CultureInfo.InvariantCulture);
                resp.Headers["X-Image-Seed"] = r0.Seed.ToString(CultureInfo.InvariantCulture);
                resp.Headers["X-Elapsed-Ms"] = r0.ElapsedMs.ToString(CultureInfo.InvariantCulture);
                resp.ContentLength64 = r0.PngBytes.Length;
                await resp.OutputStream.WriteAsync(r0.PngBytes, ct).ConfigureAwait(false);
                resp.Close();
                return;
            }

            var dataList = new List<object>(results.Count);
            foreach (var r in results)
            {
                if (responseFormat == "url")
                {
                    string fileName = $"api_{DateTime.UtcNow:yyyyMMdd_HHmmss}_{Guid.NewGuid():N}.png";
                    string saveDir = Path.Combine(_workspaceRoot, "out", "api_generated");
                    Directory.CreateDirectory(saveDir);
                    string fullOut = Path.Combine(saveDir, fileName);
                    await File.WriteAllBytesAsync(fullOut, r.PngBytes, ct).ConfigureAwait(false);
                    _generatedFiles[fileName] = fullOut;
                    dataList.Add(new
                    {
                        url = $"{BaseUrl}/v1/images/files/{fileName}",
                        seed = r.Seed,
                        width = r.Width,
                        height = r.Height,
                        revised_prompt = prompt
                    });
                }
                else
                {
                    dataList.Add(new
                    {
                        b64_json = Convert.ToBase64String(r.PngBytes),
                        seed = r.Seed,
                        width = r.Width,
                        height = r.Height,
                        revised_prompt = prompt
                    });
                }
            }

            await WriteJsonAsync(resp, 200, new
            {
                created = DateTimeOffset.UtcNow.ToUnixTimeSeconds(),
                model = loaded.ModelId,
                engine = "native-csharp-simd",
                elapsed_ms = results.Sum(r => r.ElapsedMs),
                data = dataList
            }).ConfigureAwait(false);
        }
        finally
        {
            _inferLock.Release();
        }
    }

    private async Task HandleGetGeneratedImageFileAsync(string rawName, HttpListenerResponse resp)
    {
        if (string.IsNullOrWhiteSpace(rawName) || rawName.Contains('/') || rawName.Contains('\\') || rawName.Contains(".."))
            throw new ArgumentException("Invalid image filename.");

        if (!_generatedFiles.TryGetValue(rawName, out string? fullPath) || !File.Exists(fullPath))
        {
            await WriteJsonAsync(resp, 404, new { error = new { message = "Generated image not found." } }).ConfigureAwait(false);
            return;
        }

        byte[] bytes = await File.ReadAllBytesAsync(fullPath).ConfigureAwait(false);
        resp.StatusCode = 200;
        resp.ContentType = "image/png";
        resp.ContentLength64 = bytes.Length;
        await resp.OutputStream.WriteAsync(bytes).ConfigureAwait(false);
        resp.Close();
    }

    // ==================== FORGE STUDIO AUTOMATION ENDPOINTS ====================

    private Task HandleBlueprintAsync(HttpListenerRequest req, HttpListenerResponse resp)
    {
        var q = req.QueryString;
        var profile = BuildProfileFromParams(
            q["name"] ?? "my_image_model",
            q["mode"] ?? "clean-room",
            q["preset"] ?? "micro",
            q["backend"] ?? "local",
            int.TryParse(q["vae_channels"], out int vc) ? vc : null);
        var est = DitBlueprint.Estimate(profile);
        return WriteJsonAsync(resp, 200, new { profile, estimate = est });
    }

    private async Task HandleForgeInitAsync(HttpListenerRequest req, HttpListenerResponse resp)
    {
        using var doc = await ReadJsonBodyAsync(req, CancellationToken.None).ConfigureAwait(false);
        var r = doc.RootElement;
        string name = GetJsonString(r, "name", "my_image_model");
        string subDir = GetJsonString(r, "project_dir", "");
        string targetDir = string.IsNullOrWhiteSpace(subDir) ? _workspaceRoot : ResolvePathInsideRoot(subDir);

        var profile = BuildProfileFromParams(
            name,
            GetJsonString(r, "mode", "clean-room"),
            GetJsonString(r, "preset", "micro"),
            GetJsonString(r, "backend", "local"),
            GetJsonInt(r, "vae_channels", 0) is int vc and > 0 ? vc : null) with
        {
            ProjectDir = targetDir
        };

        var bundle = ScratchDitEmitter.Emit(profile, targetDir);
        await WriteJsonAsync(resp, 200, new
        {
            project_dir = bundle.OutputDirectory,
            model_name = bundle.Profile.ModelName,
            files = bundle.Files.Keys.ToArray(),
            estimate = bundle.Estimate
        }).ConfigureAwait(false);
    }

    private async Task HandleForgeTokenizeAsync(HttpListenerRequest req, HttpListenerResponse resp)
    {
        using var doc = await ReadJsonBodyAsync(req, CancellationToken.None).ConfigureAwait(false);
        var r = doc.RootElement;
        string shardsDir = ResolvePathInsideRoot(GetJsonString(r, "shards_dir", "shards"));
        string? rawDir = GetJsonStringOrNull(r, "raw_dir") is string rd ? ResolvePathInsideRoot(rd) : null;
        string outPath = ResolvePathInsideRoot(GetJsonString(r, "output_path", Path.Combine("out", "tokenizer.json")));
        int vocabSize = Math.Clamp(GetJsonInt(r, "vocab_size", 4096), 64, 65536);

        var tok = CleanRoomTokenizer.TrainFromDataset(shardsDir, rawDir, vocabSize);
        tok.Save(outPath);
        await WriteJsonAsync(resp, 200, new { output_path = outPath, vocab_size = tok.Vocab.Count }).ConfigureAwait(false);
    }

    private async Task HandleForgeCaptionAsync(HttpListenerRequest req, HttpListenerResponse resp)
    {
        using var doc = await ReadJsonBodyAsync(req, CancellationToken.None).ConfigureAwait(false);
        var r = doc.RootElement;
        string rawDir = ResolvePathInsideRoot(GetJsonString(r, "input_dir", ""));
        string backend = GetJsonString(r, "backend", "wd14").Trim().ToLowerInvariant();
        bool overwrite = GetJsonBool(r, "overwrite", false);

        if (backend is "filenames" or "fallback")
        {
            var job = StartBackgroundJob("caption", async (_, ct) =>
            {
                var (written, skipped) = await DatasetFoundry.GenerateFallbackCaptionsAsync(rawDir, overwrite, ct).ConfigureAwait(false);
                return new { backend = "filenames", directory = rawDir, written, skipped };
            });
            await WriteJsonAsync(resp, 202, job.ToDto()).ConfigureAwait(false);
            return;
        }

        if (backend is "wd14" or "onnx")
        {
            var wdOpts = new Wd14TaggerOptions
            {
                ModelId = Wd14OnnxTagger.ResolveModelId(GetJsonString(r, "model", "swinv2")),
                GeneralThreshold = GetJsonDouble(r, "threshold", 0.35),
                CharacterThreshold = GetJsonDouble(r, "char_threshold", 0.75),
                MaxTags = GetJsonInt(r, "max_tags", 45),
                IncludeRating = GetJsonBool(r, "include_rating", false),
                TriggerWord = GetJsonStringOrNull(r, "trigger"),
                ExcludeTags = GetJsonStringOrNull(r, "exclude_tags"),
                OverwriteExisting = overwrite,
                MaxImages = GetJsonInt(r, "max_images", 0)
            };

            var job = StartBackgroundJob("caption", async (j, ct) =>
            {
                var prog = new Progress<string>(j.AppendLog);
                return await Wd14OnnxTagger.TagDirectoryAsync(rawDir, wdOpts, prog, ct).ConfigureAwait(false);
            });
            await WriteJsonAsync(resp, 202, job.ToDto()).ConfigureAwait(false);
            return;
        }

        var vlmOpts = new VisionCaptionOptions
        {
            EndpointUrl = GetJsonString(r, "endpoint", "http://127.0.0.1:11434"),
            ModelName = GetJsonString(r, "model", "auto"),
            Style = GetJsonString(r, "style", "dense").Equals("tags", StringComparison.OrdinalIgnoreCase)
                ? FoundryCaptionStyle.ShortTags
                : FoundryCaptionStyle.DenseProse,
            Concurrency = GetJsonInt(r, "concurrency", 1),
            OverwriteExisting = overwrite
        };

        var vlmJob = StartBackgroundJob("caption", async (j, ct) =>
        {
            var prog = new Progress<string>(j.AppendLog);
            return await VisionShardCaptioner.CaptionDirectoryAsync(rawDir, vlmOpts, prog, ct).ConfigureAwait(false);
        });
        await WriteJsonAsync(resp, 202, vlmJob.ToDto()).ConfigureAwait(false);
    }

    private async Task HandleForgeCurateAsync(HttpListenerRequest req, HttpListenerResponse resp)
    {
        using var doc = await ReadJsonBodyAsync(req, CancellationToken.None).ConfigureAwait(false);
        var r = doc.RootElement;
        string rawDir = ResolvePathInsideRoot(GetJsonString(r, "input_dir", ""));
        string shardsDir = ResolvePathInsideRoot(GetJsonString(r, "output_shards_dir", "shards"));

        var opts = new DatasetFoundryOptions
        {
            InputDirectory = rawDir,
            OutputShardsDirectory = shardsDir,
            TargetResolution = GetJsonInt(r, "resolution", 256),
            MinShortSide = GetJsonInt(r, "min_side", 128),
            SamplesPerShard = GetJsonInt(r, "shard_size", 1000),
            DeduplicateSha256 = GetJsonBool(r, "deduplicate", true),
            RequireCaption = GetJsonBool(r, "require_caption", false)
        };

        var job = StartBackgroundJob("curate", async (j, ct) =>
        {
            var prog = new Progress<string>(j.AppendLog);
            return await DatasetFoundry.CurateAndShardAsync(opts, prog, ct).ConfigureAwait(false);
        });

        await WriteJsonAsync(resp, 202, job.ToDto()).ConfigureAwait(false);
    }

    private async Task HandleForgeTrainAsync(HttpListenerRequest req, HttpListenerResponse resp)
    {
        using var doc = await ReadJsonBodyAsync(req, CancellationToken.None).ConfigureAwait(false);
        var r = doc.RootElement;
        string projDir = GetJsonStringOrNull(r, "project_dir") is string pd ? ResolvePathInsideRoot(pd) : _workspaceRoot;
        string? shardsDir = GetJsonStringOrNull(r, "shards_dir") is string sd ? ResolvePathInsideRoot(sd) : null;
        string? rawDir = GetJsonStringOrNull(r, "raw_dir") is string rd ? ResolvePathInsideRoot(rd) : null;

        TrainingEnginePreference engine = GetJsonString(r, "engine", "auto").ToLowerInvariant() switch
        {
            "native" or "csharp" or "c#" or "simd" => TrainingEnginePreference.NativeCSharp,
            "pytorch" or "python" or "torch" or "cuda" => TrainingEnginePreference.PyTorchKernel,
            _ => TrainingEnginePreference.Auto
        };

        var opts = new TrainingRunOptions
        {
            ProjectDirectory = projDir,
            Phase = GetJsonString(r, "phase", "all"),
            Stage = GetJsonInt(r, "stage", 1),
            Engine = engine,
            SyntheticSmokeTest = GetJsonBool(r, "synthetic", false),
            MaxStepsOverride = GetJsonInt(r, "max_steps", 0),
            ResolutionOverride = GetJsonInt(r, "resolution", 0),
            BatchSizeOverride = GetJsonInt(r, "batch_size", 0),
            ShardsDirOverride = shardsDir,
            RawImagesDirOverride = rawDir,
            ValidationPrompt = GetJsonStringOrNull(r, "val_prompt"),
            EnableVaePatchGanOverride = r.TryGetProperty("enable_patch_gan", out var pg) && (pg.ValueKind == JsonValueKind.True || pg.ValueKind == JsonValueKind.False) ? pg.GetBoolean() : null,
            EnableAspectBucketingOverride = r.TryGetProperty("enable_aspect_bucketing", out var ab) && (ab.ValueKind == JsonValueKind.True || ab.ValueKind == JsonValueKind.False) ? ab.GetBoolean() : null,
            UseLatentCacheOverride = r.TryGetProperty("use_latent_cache", out var lc) && (lc.ValueKind == JsonValueKind.True || lc.ValueKind == JsonValueKind.False) ? lc.GetBoolean() : null
        };

        var job = StartBackgroundJob("train", async (j, ct) =>
        {
            var logProg = new Progress<string>(j.AppendLog);
            var telProg = new Progress<TrainingTelemetryEvent>(j.UpdateTelemetry);
            int rc = await FoundryRuntime.RunTrainingAsync(opts, logProg, telProg, ct).ConfigureAwait(false);
            if (rc != 0) throw new InvalidOperationException($"Training exited with code {rc}.");
            return new { exit_code = rc, project_dir = projDir };
        });

        await WriteJsonAsync(resp, 202, job.ToDto()).ConfigureAwait(false);
    }

    private async Task HandleForgePackageAsync(HttpListenerRequest req, HttpListenerResponse resp)
    {
        using var doc = await ReadJsonBodyAsync(req, CancellationToken.None).ConfigureAwait(false);
        var r = doc.RootElement;
        string projDir = GetJsonStringOrNull(r, "project_dir") is string pd ? ResolvePathInsideRoot(pd) : _workspaceRoot;
        string outSt = ResolvePathInsideRoot(GetJsonString(r, "output_safetensors", Path.Combine("out", "model_bundle.safetensors")));
        string? outGguf = GetJsonStringOrNull(r, "output_gguf") is string g ? ResolvePathInsideRoot(g) : null;

        ScalarPrecision prec = GetJsonString(r, "precision", "bf16").ToLowerInvariant() switch
        {
            "fp32" or "f32" => ScalarPrecision.Fp32,
            "fp16" or "f16" => ScalarPrecision.Fp16,
            "preserve" => ScalarPrecision.Preserve,
            _ => ScalarPrecision.Bf16
        };
        GgufQuantType qt = GetJsonString(r, "quant", "q8_0").ToLowerInvariant() switch
        {
            "f32" or "fp32" => GgufQuantType.F32,
            "f16" or "fp16" => GgufQuantType.F16,
            "bf16" => GgufQuantType.BF16,
            _ => GgufQuantType.Q8_0
        };

        var opts = new ModelPackageOptions
        {
            ProjectDirectory = projDir,
            OutputSafeTensorsPath = outSt,
            BackbonePrecision = prec,
            KeepVaeAndTextFp32 = true,
            OutputGgufPath = outGguf,
            GgufQuant = qt
        };

        var job = StartBackgroundJob("package", (j, ct) =>
        {
            var prog = new Progress<string>(j.AppendLog);
            return Task.Run<object>(() => ModelPackager.PackageProject(opts, prog, ct), ct);
        });

        await WriteJsonAsync(resp, 202, job.ToDto()).ConfigureAwait(false);
    }

    private Task HandleForgeInspectAsync(HttpListenerRequest req, HttpListenerResponse resp)
    {
        string? rawPath = req.QueryString["path"];
        string full = string.IsNullOrWhiteSpace(rawPath)
            ? (ResolveModelCheckpointPath(null) ?? throw new FileNotFoundException("No model path specified or found."))
            : ResolvePathInsideRoot(rawPath);
        var rep = CheckpointInspector.Inspect(full);
        return WriteJsonAsync(resp, 200, new
        {
            rep.FilePath,
            rep.Format,
            rep.DetectedArchitecture,
            rep.DetectedPrediction,
            rep.TensorCount,
            rep.TotalParameters,
            rep.FileSizeBytes,
            rep.HasBackbone,
            rep.HasVae,
            rep.HasTextEncoder,
            rep.ComponentBreakdown,
            rep.Warnings
        });
    }

    // ==================== HELPERS ====================

    private ForgeApiJob StartBackgroundJob(string kind, Func<ForgeApiJob, CancellationToken, Task<object>> work)
    {
        var job = new ForgeApiJob
        {
            Id = $"{kind}_{DateTime.UtcNow:yyyyMMddHHmmss}_{Guid.NewGuid().ToString("N")[..8]}",
            Kind = kind
        };
        _jobs[job.Id] = job;

        _ = Task.Run(async () =>
        {
            using var linked = CancellationTokenSource.CreateLinkedTokenSource(_shutdownCts.Token, job.Cts.Token);
            try
            {
                object res = await work(job, linked.Token).ConfigureAwait(false);
                job.MarkCompleted(res);
            }
            catch (OperationCanceledException)
            {
                job.MarkCancelled();
            }
            catch (Exception ex)
            {
                job.AppendLog($"[Error] {ex.Message}");
                job.MarkFailed(ex.Message);
            }
        });

        return job;
    }

    private LoadedCleanRoomModel EnsureModelLoaded(string checkpointPath)
    {
        string full = Path.GetFullPath(checkpointPath);
        DateTime mtime = File.Exists(full) ? File.GetLastWriteTimeUtc(full) : DateTime.MinValue;
        if (_cachedModel is not null &&
            string.Equals(_cachedModel.SourcePath, full, StringComparison.OrdinalIgnoreCase) &&
            _cachedModel.SourceLastWriteUtc == mtime)
        {
            return _cachedModel;
        }

        _cachedModel = NativeImageGenerator.LoadModel(_workspaceRoot, full, _log);
        return _cachedModel;
    }

    private sealed record DiscoveredModel(string Id, string FullPath, string Architecture);

    private List<DiscoveredModel> DiscoverAvailableModels()
    {
        var list = new List<DiscoveredModel>();
        var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

        void TryAdd(string path, string archHint)
        {
            string full = Path.GetFullPath(path);
            if (!File.Exists(full) || !seen.Add(full)) return;
            list.Add(new DiscoveredModel(Path.GetFileNameWithoutExtension(full), full, archHint));
        }

        if (_standaloneBundlePath is not null) TryAdd(_standaloneBundlePath, "HavenBundle");

        string outDir = Path.Combine(_workspaceRoot, "out");
        string searchRoot = Directory.Exists(outDir) ? outDir : _workspaceRoot;
        if (Directory.Exists(searchRoot))
        {
            foreach (string f in Directory.EnumerateFiles(searchRoot, "*.safetensors", SearchOption.AllDirectories)
                         .OrderByDescending(File.GetLastWriteTimeUtc))
            {
                if (f.EndsWith("_bundle.safetensors", StringComparison.OrdinalIgnoreCase))
                    TryAdd(f, "HavenBundle");
                else if (f.EndsWith("_ema.safetensors", StringComparison.OrdinalIgnoreCase) &&
                         !f.EndsWith("_text_ema.safetensors", StringComparison.OrdinalIgnoreCase))
                    TryAdd(f, "HavenDit");
            }
        }
        return list;
    }

    private string? ResolveModelCheckpointPath(string? requestedModel)
    {
        var models = DiscoverAvailableModels();
        if (string.IsNullOrWhiteSpace(requestedModel) || requestedModel.Equals("default", StringComparison.OrdinalIgnoreCase))
        {
            return _standaloneBundlePath ?? models.FirstOrDefault()?.FullPath;
        }

        var match = models.FirstOrDefault(m =>
            m.Id.Equals(requestedModel, StringComparison.OrdinalIgnoreCase) ||
            Path.GetFileName(m.FullPath).Equals(requestedModel, StringComparison.OrdinalIgnoreCase));
        if (match is not null) return match.FullPath;

        string candidate = ResolvePathInsideRoot(requestedModel);
        return File.Exists(candidate) ? candidate : null;
    }

    private string ResolvePathInsideRoot(string userPath)
    {
        if (string.IsNullOrWhiteSpace(userPath)) return _workspaceRoot;
        string trimmed = userPath.Trim();
        string full = (trimmed.StartsWith('~') || trimmed.StartsWith("$HOME", StringComparison.Ordinal) || Path.IsPathRooted(trimmed))
            ? FoundryPaths.ExpandPath(trimmed)
            : Path.GetFullPath(Path.Combine(_workspaceRoot, trimmed));

        string rootNorm = _workspaceRoot.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar) + Path.DirectorySeparatorChar;
        string fullWithSep = full.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar) + Path.DirectorySeparatorChar;
        if (!fullWithSep.StartsWith(rootNorm, FoundryPaths.PathComparison))
        {
            throw new UnauthorizedAccessException($"Path '{userPath}' escapes configured API workspace root.");
        }
        return full;
    }

    private bool IsAuthorized(HttpListenerRequest req)
    {
        if (string.IsNullOrWhiteSpace(_options.ApiKey)) return true;

        string? supplied = null;
        string? auth = req.Headers["Authorization"];
        if (!string.IsNullOrWhiteSpace(auth) && auth.StartsWith("Bearer ", StringComparison.OrdinalIgnoreCase))
        {
            supplied = auth[7..].Trim();
        }
        else if (!string.IsNullOrWhiteSpace(req.Headers["X-API-Key"]))
        {
            supplied = req.Headers["X-API-Key"]!.Trim();
        }

        if (string.IsNullOrEmpty(supplied)) return false;
        byte[] expectedBytes = Encoding.UTF8.GetBytes(_options.ApiKey);
        byte[] suppliedBytes = Encoding.UTF8.GetBytes(supplied);
        return expectedBytes.Length == suppliedBytes.Length &&
               CryptographicOperations.FixedTimeEquals(expectedBytes, suppliedBytes);
    }

    private static ScratchDitProfile BuildProfileFromParams(string name, string modeRaw, string presetRaw, string backendRaw, int? vaeChannels = null)
    {
        FoundryMode mode = modeRaw.ToLowerInvariant() is "hybrid" or "open-latent"
            ? FoundryMode.HybridOpenLatent
            : FoundryMode.CleanRoomScratch;
        DitPreset preset = presetRaw.ToLowerInvariant() switch
        {
            "tiny" => DitPreset.Tiny,
            "s" or "small" => DitPreset.Small,
            "b" or "base" => DitPreset.Base,
            "l" or "large" => DitPreset.Large,
            "xl" => DitPreset.Xl,
            _ => DitPreset.Micro
        };
        ComputeTarget backend = backendRaw.Equals("tpu", StringComparison.OrdinalIgnoreCase)
            ? ComputeTarget.CloudTpuXla
            : ComputeTarget.LocalGpuOrCpu;

        return DitBlueprint.CreatePreset(preset, mode, backend, name, cleanRoomVaeChannels: vaeChannels);
    }

    private static (int Resolution, int Width, int Height) ParseRequestedDimensions(JsonElement root)
    {
        int explicitW = GetJsonInt(root, "width", 0);
        int explicitH = GetJsonInt(root, "height", 0);
        int explicitRes = GetJsonInt(root, "resolution", 0);

        string? size = GetJsonStringOrNull(root, "size");
        if (!string.IsNullOrWhiteSpace(size))
        {
            string[] parts = size.Split(['x', 'X'], StringSplitOptions.RemoveEmptyEntries);
            if (parts.Length >= 2 &&
                int.TryParse(parts[0], CultureInfo.InvariantCulture, out int sw) && sw > 0 &&
                int.TryParse(parts[1], CultureInfo.InvariantCulture, out int sh) && sh > 0)
            {
                return (explicitRes, explicitW > 0 ? explicitW : sw, explicitH > 0 ? explicitH : sh);
            }
            if (parts.Length == 1 && int.TryParse(parts[0], CultureInfo.InvariantCulture, out int s1) && s1 > 0)
            {
                return (explicitRes > 0 ? explicitRes : s1, explicitW, explicitH);
            }
        }
        return (explicitRes, explicitW, explicitH);
    }

    private static async Task<JsonDocument> ReadJsonBodyAsync(HttpListenerRequest req, CancellationToken ct)
    {
        if (req.ContentLength64 > MaxRequestBodyBytes)
            throw new InvalidOperationException($"Request body too large (max {MaxRequestBodyBytes:N0} bytes).");

        using var ms = new MemoryStream();
        byte[] buf = new byte[16384];
        int total = 0;
        while (true)
        {
            int n = await req.InputStream.ReadAsync(buf, ct).ConfigureAwait(false);
            if (n <= 0) break;
            total += n;
            if (total > MaxRequestBodyBytes)
                throw new InvalidOperationException($"Request body too large (max {MaxRequestBodyBytes:N0} bytes).");
            ms.Write(buf, 0, n);
        }

        if (ms.Length == 0) return JsonDocument.Parse("{}");
        return JsonDocument.Parse(ms.ToArray());
    }

    private static async Task WriteJsonAsync(HttpListenerResponse resp, int statusCode, object payload)
    {
        byte[] bytes = Encoding.UTF8.GetBytes(JsonSerializer.Serialize(payload, JsonOpts));
        resp.StatusCode = statusCode;
        resp.ContentType = "application/json; charset=utf-8";
        resp.ContentLength64 = bytes.Length;
        await resp.OutputStream.WriteAsync(bytes).ConfigureAwait(false);
        resp.Close();
    }

    private static async Task TryWriteErrorAsync(HttpListenerResponse resp, int statusCode, string message)
    {
        try
        {
            await WriteJsonAsync(resp, statusCode, new { error = new { message } }).ConfigureAwait(false);
        }
        catch { }
    }

    private static string GetJsonString(JsonElement el, string key, string fallback) =>
        el.TryGetProperty(key, out var v) && v.ValueKind == JsonValueKind.String ? v.GetString() ?? fallback : fallback;

    private static string? GetJsonStringOrNull(JsonElement el, string key) =>
        el.TryGetProperty(key, out var v) && v.ValueKind == JsonValueKind.String ? v.GetString() : null;

    private static int GetJsonInt(JsonElement el, string key, int fallback) =>
        el.TryGetProperty(key, out var v) && v.TryGetInt32(out int res) ? res : fallback;

    private static double GetJsonDouble(JsonElement el, string key, double fallback) =>
        el.TryGetProperty(key, out var v) && v.TryGetDouble(out double res) ? res : fallback;

    private static bool GetJsonBool(JsonElement el, string key, bool fallback) =>
        el.TryGetProperty(key, out var v) && (v.ValueKind == JsonValueKind.True || v.ValueKind == JsonValueKind.False) ? v.GetBoolean() : fallback;

    public async ValueTask DisposeAsync()
    {
        if (_disposed) return;
        _disposed = true;
        _shutdownCts.Cancel();
        foreach (var j in _jobs.Values)
        {
            try { j.Cts.Cancel(); } catch { }
        }
        try { if (_listener.IsListening) _listener.Stop(); } catch { }
        try { _listener.Close(); } catch { }

        if (_acceptLoop is not null)
        {
            try { await _acceptLoop.ConfigureAwait(false); } catch { }
        }

        _inferLock.Dispose();
        _shutdownCts.Dispose();
    }
}
