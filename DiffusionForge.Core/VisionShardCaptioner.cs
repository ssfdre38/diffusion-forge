// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-DiffusionForge-Commercial

using System.Diagnostics;
using System.Net.Http.Headers;
using System.Text;
using System.Text.Json;

namespace DiffusionForge.Core;

/// <summary>Caption style for foundation-model image training datasets.</summary>
public enum FoundryCaptionStyle
{
    DenseProse,
    ShortTags
}

/// <summary>Configuration for VisionShardCaptioner (supports haven-server native SigLIP, Ollama, and OpenAI Vision).</summary>
public sealed record VisionCaptionOptions
{
    public string EndpointUrl { get; init; } = "http://127.0.0.1:11436";
    public string ModelName { get; init; } = "auto";
    public string? ApiKey { get; init; }
    public FoundryCaptionStyle Style { get; init; } = FoundryCaptionStyle.DenseProse;
    public string? CustomPrompt { get; init; }
    public int MaxTokens { get; init; } = 180;
    public int Concurrency { get; init; } = 1;
    public bool OverwriteExisting { get; init; } = false;
    public int TimeoutSeconds { get; init; } = 300;
    public string ImageDetail { get; init; } = "low"; // 140 soft tokens on haven-server Gemma 4 SigLIP
}

/// <summary>Result of testing vision captioning on a single sample image.</summary>
public sealed record VisionCaptionPreview
{
    public required string ImagePath { get; init; }
    public required string ResolvedModel { get; init; }
    public required string RawOutput { get; init; }
    public required string CleanedCaption { get; init; }
    public bool WasRefusal { get; init; }
    public long ElapsedMs { get; init; }
}

/// <summary>Batch captioning summary across a raw or curated dataset directory.</summary>
public sealed record VisionCaptionBatchSummary
{
    public required string Directory { get; init; }
    public required string ResolvedModel { get; init; }
    public int TotalImages { get; init; }
    public int Captioned { get; init; }
    public int SkippedExisting { get; init; }
    public int SkippedRefusals { get; init; }
    public int Failed { get; init; }
}

/// <summary>
/// Zero-dependency Vision LLM batch captioner engineered to speak natively with haven-server
/// (Gemma 4 / Ava 4.5 single-file SigLIP /v1/chat/completions), Ollama, and OpenAI-compatible endpoints.
/// </summary>
public static class VisionShardCaptioner
{
    private static readonly UTF8Encoding Utf8NoBom = new(encoderShouldEmitUTF8Identifier: false);

    private static readonly string[] PrimaryVisionHints =
    [
        "mmproj", "multimodal", "llava", "vision", "-vl", "vl:", "moondream", "pixtral", "qwen2.5vl", "minicpm-v"
    ];

    private static readonly string[] SecondaryVisionHints =
    [
        "gemma4", "gemma4.5", "ava-4.5", "qwen3.5"
    ];

    public sealed record DetectedVisionEndpoint(string ProviderName, string EndpointUrl, bool VisionConfirmed, List<string> Models);

    /// <summary>Probes common local Vision LLM endpoints (Haven :11436, Ollama :11434, llama-server :8080) and returns the first live server.</summary>
    public static async Task<DetectedVisionEndpoint?> AutoDetectEndpointAsync(CancellationToken ct = default)
    {
        (string Name, string Url)[] candidates =
        [
            ("Haven / llama-server", "http://127.0.0.1:11436"),
            ("Ollama", "http://127.0.0.1:11434"),
            ("llama-server", "http://127.0.0.1:8080")
        ];

        foreach (var (name, url) in candidates)
        {
            using var quickCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
            quickCts.CancelAfter(TimeSpan.FromSeconds(2));
            try
            {
                var (vision, models) = await DiscoverVisionModelsAsync(url, null, quickCts.Token).ConfigureAwait(false);
                if (vision || models.Count > 0)
                {
                    return new DetectedVisionEndpoint(name, url, vision, models);
                }
            }
            catch { }
        }
        return null;
    }

    private static readonly string[] RefusalSnippets =
    [
        "i'm sorry, i cannot", "i cannot assist with", "i can't assist with",
        "i cannot describe this image", "unable to describe this image",
        "as an ai language model", "against my safety guidelines", "cannot fulfill this request"
    ];

    private static readonly string[] BoilerplatePrefixes =
    [
        "here is a detailed description of the image:", "here is a description of the image:",
        "here is the description:", "here is the caption:", "here are the visual tags:",
        "caption:", "description:", "tags:"
    ];

    public const string ObjectiveSystemPrompt =
        "You are an objective, literal visual dataset captioner for training a foundation image generation model. Describe exactly what is visible with no conversational filler, persona, or meta-commentary.";

    public static string GetPromptForStyle(FoundryCaptionStyle style) => style switch
    {
        FoundryCaptionStyle.ShortTags =>
            "Output 15 to 30 concise comma-separated visual tags describing the subject, pose, clothing, objects, setting, lighting, color palette, camera framing, and style. Lowercase short phrases only, no preamble.",
        _ =>
            "Write 2 to 3 concise, factual sentences describing this image for diffusion model pretraining. Cover the primary subject(s), exact action or pose, clothing/materials, background environment, composition/camera angle, lighting, colors, and artistic or photographic style. Output only the literal description with no preamble."
    };

    /// <summary>Probes haven-server (/health + /v1/models) or Ollama (/api/tags) and ranks vision-capable models first.</summary>
    public static async Task<(bool VisionConfirmed, List<string> Models)> DiscoverVisionModelsAsync(
        string endpointUrl = "http://127.0.0.1:11436",
        string? apiKey = null,
        CancellationToken ct = default,
        HttpMessageHandler? httpHandler = null)
    {
        string baseUrl = (endpointUrl ?? "http://127.0.0.1:11436").Trim().TrimEnd('/');
        using var http = CreateClient(apiKey, 15, httpHandler);

        bool visionConfirmed = false;
        try
        {
            using var healthResp = await http.GetAsync($"{baseUrl}/health", ct).ConfigureAwait(false);
            if (healthResp.IsSuccessStatusCode)
            {
                string htxt = await healthResp.Content.ReadAsStringAsync(ct).ConfigureAwait(false);
                using var doc = JsonDocument.Parse(htxt);
                if (doc.RootElement.TryGetProperty("vision", out var v) && v.ValueKind == JsonValueKind.True)
                {
                    visionConfirmed = true;
                }
            }
        }
        catch { }

        var found = new List<string>();
        // 1. OpenAI-compatible /v1/models (haven-server, llama-server, vLLM)
        try
        {
            using var resp = await http.GetAsync($"{baseUrl}/v1/models", ct).ConfigureAwait(false);
            if (resp.IsSuccessStatusCode)
            {
                string txt = await resp.Content.ReadAsStringAsync(ct).ConfigureAwait(false);
                using var doc = JsonDocument.Parse(txt);
                if (doc.RootElement.TryGetProperty("data", out var arr) && arr.ValueKind == JsonValueKind.Array)
                {
                    foreach (var el in arr.EnumerateArray())
                    {
                        if (el.TryGetProperty("id", out var id) && id.GetString() is string s && !string.IsNullOrWhiteSpace(s))
                        {
                            found.Add(s);
                        }
                    }
                }
            }
        }
        catch { }

        // 2. Fallback: Ollama /api/tags
        if (found.Count == 0)
        {
            try
            {
                using var resp = await http.GetAsync($"{baseUrl}/api/tags", ct).ConfigureAwait(false);
                if (resp.IsSuccessStatusCode)
                {
                    string txt = await resp.Content.ReadAsStringAsync(ct).ConfigureAwait(false);
                    using var doc = JsonDocument.Parse(txt);
                    if (doc.RootElement.TryGetProperty("models", out var arr) && arr.ValueKind == JsonValueKind.Array)
                    {
                        foreach (var el in arr.EnumerateArray())
                        {
                            if (el.TryGetProperty("name", out var nm) && nm.GetString() is string s && !string.IsNullOrWhiteSpace(s))
                            {
                                found.Add(s);
                            }
                        }
                    }
                }
            }
            catch { }
        }

        // Rank explicit multimodal/vision models (llava, mmproj, multimodal, vision) highest, then multimodal-capable families
        static int VisionRank(string name)
        {
            if (PrimaryVisionHints.Any(h => name.Contains(h, StringComparison.OrdinalIgnoreCase))) return 2;
            if (SecondaryVisionHints.Any(h => name.Contains(h, StringComparison.OrdinalIgnoreCase))) return 1;
            return 0;
        }

        var ranked = found
            .Distinct(StringComparer.OrdinalIgnoreCase)
            .OrderByDescending(VisionRank)
            .ToList();

        return (visionConfirmed, ranked);
    }

    /// <summary>Runs a non-destructive 1-image vision caption test.</summary>
    public static async Task<VisionCaptionPreview> TestSingleImageAsync(
        string imagePath,
        VisionCaptionOptions options,
        CancellationToken ct = default,
        HttpMessageHandler? httpHandler = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(imagePath);
        ArgumentNullException.ThrowIfNull(options);
        string full = FoundryPaths.ExpandPath(imagePath);
        if (!File.Exists(full)) throw new FileNotFoundException($"Image not found: {full}");

        string model = await ResolveModelAsync(options, ct, httpHandler).ConfigureAwait(false);
        using var http = CreateClient(options.ApiKey, options.TimeoutSeconds, httpHandler);

        var sw = Stopwatch.StartNew();
        string raw = await RequestOpenAiVisionAsync(http, full, model, options, ct).ConfigureAwait(false);
        sw.Stop();

        bool refused = LooksLikeRefusal(raw);
        string cleaned = refused ? string.Empty : CleanCaption(raw);

        return new VisionCaptionPreview
        {
            ImagePath = full,
            ResolvedModel = model,
            RawOutput = raw.Trim(),
            CleanedCaption = cleaned,
            WasRefusal = refused,
            ElapsedMs = sw.ElapsedMilliseconds
        };
    }

    /// <summary>Batch-captions static images in a directory, writing clean UTF-8 .txt sidecars (resumable).</summary>
    public static async Task<VisionCaptionBatchSummary> CaptionDirectoryAsync(
        string directory,
        VisionCaptionOptions options,
        IProgress<string>? progress = null,
        CancellationToken ct = default,
        HttpMessageHandler? httpHandler = null)
    {
        string dir = await Task.Run(() => FoundryPaths.ExpandPath(directory), ct).ConfigureAwait(false);
        if (!await Task.Run(() => Directory.Exists(dir), ct).ConfigureAwait(false))
            throw new DirectoryNotFoundException($"Directory not found: {dir}");

        string model = await ResolveModelAsync(options, ct, httpHandler).ConfigureAwait(false);
        string[] images = await Task.Run(() => FoundryPaths.SafeEnumerateFiles(dir)
            .Where(p => Path.GetExtension(p).ToLowerInvariant() is ".png" or ".jpg" or ".jpeg" or ".webp" or ".bmp")
            .OrderBy(p => p, StringComparer.OrdinalIgnoreCase)
            .ToArray(), ct).ConfigureAwait(false);

        using var http = CreateClient(options.ApiKey, options.TimeoutSeconds, httpHandler);

        int captioned = 0, skipped = 0, refused = 0, failed = 0, done = 0;

        await Parallel.ForEachAsync(images, new ParallelOptions
        {
            MaxDegreeOfParallelism = Math.Clamp(options.Concurrency, 1, 8),
            CancellationToken = ct
        }, async (imgPath, token) =>
        {
            string txtPath = Path.ChangeExtension(imgPath, ".txt");
            if (!options.OverwriteExisting && File.Exists(txtPath) && new FileInfo(txtPath).Length > 0)
            {
                Interlocked.Increment(ref skipped);
                Interlocked.Increment(ref done);
                return;
            }

            try
            {
                string raw = await RequestOpenAiVisionAsync(http, imgPath, model, options, token).ConfigureAwait(false);
                if (LooksLikeRefusal(raw))
                {
                    Interlocked.Increment(ref refused);
                }
                else
                {
                    string clean = CleanCaption(raw);
                    if (!string.IsNullOrWhiteSpace(clean))
                    {
                        await File.WriteAllTextAsync(txtPath, clean, Utf8NoBom, token).ConfigureAwait(false);
                        Interlocked.Increment(ref captioned);
                    }
                    else
                    {
                        Interlocked.Increment(ref failed);
                    }
                }
            }
            catch
            {
                Interlocked.Increment(ref failed);
            }

            int cur = Interlocked.Increment(ref done);
            if (cur % 5 == 0 || cur == images.Length)
            {
                progress?.Report($"[Caption] {cur:N0}/{images.Length:N0} | written={captioned} skipped={skipped} refused={refused} failed={failed}");
            }
        }).ConfigureAwait(false);

        return new VisionCaptionBatchSummary
        {
            Directory = dir,
            ResolvedModel = model,
            TotalImages = images.Length,
            Captioned = captioned,
            SkippedExisting = skipped,
            SkippedRefusals = refused,
            Failed = failed
        };
    }

    public static bool LooksLikeRefusal(string? raw)
    {
        if (string.IsNullOrWhiteSpace(raw)) return false;
        foreach (string s in RefusalSnippets)
        {
            if (raw.Contains(s, StringComparison.OrdinalIgnoreCase)) return true;
        }
        return false;
    }

    public static string CleanCaption(string raw)
    {
        if (string.IsNullOrWhiteSpace(raw)) return string.Empty;
        string s = raw.Trim();
        // Strip any stray Gemma 4 thought tags if a non-haven server didn't strip them
        int closeChan = s.IndexOf("<channel|>", StringComparison.Ordinal);
        if (s.StartsWith("<|channel>", StringComparison.Ordinal) && closeChan >= 0)
        {
            s = s[(closeChan + "<channel|>".Length)..].Trim();
        }
        foreach (string prefix in BoilerplatePrefixes)
        {
            if (s.StartsWith(prefix, StringComparison.OrdinalIgnoreCase))
            {
                s = s[prefix.Length..].Trim();
                break;
            }
        }
        s = s.Trim('"', '\'', ' ', '\r', '\n');
        return string.Join(' ', s.Split(['\r', '\n'], StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries));
    }

    private static async Task<string> ResolveModelAsync(VisionCaptionOptions options, CancellationToken ct, HttpMessageHandler? handler)
    {
        if (!string.IsNullOrWhiteSpace(options.ModelName) &&
            !options.ModelName.Equals("auto", StringComparison.OrdinalIgnoreCase))
        {
            return options.ModelName.Trim();
        }

        var (_, models) = await DiscoverVisionModelsAsync(options.EndpointUrl, options.ApiKey, ct, handler).ConfigureAwait(false);
        return models.Count > 0 ? models[0] : "default";
    }

    private static async Task<string> RequestOpenAiVisionAsync(
        HttpClient http,
        string imagePath,
        string model,
        VisionCaptionOptions options,
        CancellationToken ct)
    {
        string baseUrl = options.EndpointUrl.Trim().TrimEnd('/');
        byte[] imgBytes = await File.ReadAllBytesAsync(imagePath, ct).ConfigureAwait(false);
        string prompt = string.IsNullOrWhiteSpace(options.CustomPrompt)
            ? GetPromptForStyle(options.Style)
            : options.CustomPrompt.Trim();

        // Ollama's OpenAI /v1/chat/completions ignores num_ctx and can allocate 128K-token (30+ GB) CPU compute buffers on VLMs like qwen2.5vl!
        // Use Ollama's native /api/chat FIRST whenever talking to Ollama so num_ctx=4096 caps RAM cleanly (~1-2 GB instead of 37+ GB).
        bool looksLikeOllama = baseUrl.Contains(":11434", StringComparison.OrdinalIgnoreCase) &&
                               !baseUrl.EndsWith("/v1/chat/completions", StringComparison.OrdinalIgnoreCase);
        if (looksLikeOllama)
        {
            string? ollamaNative = await TryRequestOllamaNativeVisionAsync(http, baseUrl, model, prompt, imgBytes, options, ct, throwOnError: true).ConfigureAwait(false);
            if (ollamaNative is not null) return ollamaNative;
        }

        string uri = baseUrl.EndsWith("/v1/chat/completions", StringComparison.OrdinalIgnoreCase)
            ? baseUrl
            : $"{baseUrl}/v1/chat/completions";

        string mime = Path.GetExtension(imagePath).ToLowerInvariant() switch
        {
            ".jpg" or ".jpeg" => "image/jpeg",
            ".webp" => "image/webp",
            ".bmp" => "image/bmp",
            _ => "image/png"
        };
        string dataUri = $"data:{mime};base64,{Convert.ToBase64String(imgBytes)}";

        var payload = new
        {
            model,
            stream = false,
            think = false,
            temperature = 0.2,
            max_tokens = Math.Clamp(options.MaxTokens, 32, 1024),
            messages = new object[]
            {
                new { role = "system", content = ObjectiveSystemPrompt },
                new
                {
                    role = "user",
                    content = new object[]
                    {
                        new { type = "image_url", image_url = new { url = dataUri, detail = options.ImageDetail } },
                        new { type = "text", text = prompt }
                    }
                }
            }
        };

        using var body = new StringContent(JsonSerializer.Serialize(payload), Utf8NoBom, "application/json");
        using var resp = await http.PostAsync(uri, body, ct).ConfigureAwait(false);
        string respText = await resp.Content.ReadAsStringAsync(ct).ConfigureAwait(false);

        // Fallback to native Ollama /api/chat if a custom-port Ollama instance rejected OpenAI fields
        if (!resp.IsSuccessStatusCode && ((int)resp.StatusCode is 400 or 404 or 422 or 500) && !baseUrl.EndsWith("/v1/chat/completions", StringComparison.OrdinalIgnoreCase))
        {
            string? ollamaText = await TryRequestOllamaNativeVisionAsync(http, baseUrl, model, prompt, imgBytes, options, ct, throwOnError: false).ConfigureAwait(false);
            if (ollamaText is not null) return ollamaText;
        }

        if (!resp.IsSuccessStatusCode)
        {
            throw new HttpRequestException($"Vision caption HTTP {(int)resp.StatusCode}: {respText}");
        }

        using var doc = JsonDocument.Parse(respText);
        if (doc.RootElement.TryGetProperty("choices", out var choices) &&
            choices.ValueKind == JsonValueKind.Array &&
            choices.GetArrayLength() > 0 &&
            choices[0].TryGetProperty("message", out var msg) &&
            msg.TryGetProperty("content", out var content) &&
            content.GetString() is string text)
        {
            return text;
        }
        return string.Empty;
    }

    private static async Task<string?> TryRequestOllamaNativeVisionAsync(
        HttpClient http,
        string baseUrl,
        string model,
        string prompt,
        byte[] imgBytes,
        VisionCaptionOptions options,
        CancellationToken ct,
        bool throwOnError)
    {
        var payload = new
        {
            model,
            stream = false,
            keep_alive = "5m",
            options = new
            {
                num_ctx = 4096,
                temperature = 0.2,
                num_predict = Math.Clamp(options.MaxTokens, 32, 1024)
            },
            messages = new object[]
            {
                new { role = "system", content = ObjectiveSystemPrompt },
                new { role = "user", content = prompt, images = new[] { Convert.ToBase64String(imgBytes) } }
            }
        };

        using var body = new StringContent(JsonSerializer.Serialize(payload), Utf8NoBom, "application/json");
        using var resp = await http.PostAsync($"{baseUrl}/api/chat", body, ct).ConfigureAwait(false);
        string txt = await resp.Content.ReadAsStringAsync(ct).ConfigureAwait(false);
        if (!resp.IsSuccessStatusCode)
        {
            if (throwOnError)
                throw new HttpRequestException($"Ollama /api/chat HTTP {(int)resp.StatusCode}: {txt}");
            return null;
        }

        using var doc = JsonDocument.Parse(txt);
        if (doc.RootElement.TryGetProperty("message", out var msg) &&
            msg.TryGetProperty("content", out var content) &&
            content.GetString() is string reply)
        {
            return reply;
        }
        return string.Empty;
    }

    private static HttpClient CreateClient(string? apiKey, int timeoutSec, HttpMessageHandler? handler)
    {
        var http = handler is null ? new HttpClient() : new HttpClient(handler, disposeHandler: false);
        http.Timeout = TimeSpan.FromSeconds(Math.Clamp(timeoutSec, 10, 600));
        if (!string.IsNullOrWhiteSpace(apiKey))
        {
            http.DefaultRequestHeaders.Authorization = new AuthenticationHeaderValue("Bearer", apiKey.Trim());
        }
        return http;
    }
}
