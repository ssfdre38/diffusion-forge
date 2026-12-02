using System.Net.Http.Headers;
using System.Text;
using System.Text.Json;

namespace DiffusionForge.Core;

/// <summary>
/// HTTP bridge for validating newly forged checkpoints and GGUFs against a running
/// Haven Diffusion / sd-server instance (/v1/models + /v1/images/generations smoke render).
/// </summary>
public static class HavenDiffusionClient
{
    public static async Task<HavenDiffusionTelemetry> ProbeAsync(
        string serverUrl,
        CancellationToken ct = default,
        HttpMessageHandler? httpHandler = null)
    {
        string baseUrl = string.IsNullOrWhiteSpace(serverUrl) ? "http://127.0.0.1:1234" : serverUrl.Trim().TrimEnd('/');
        using var http = httpHandler is null ? new HttpClient() : new HttpClient(httpHandler, disposeHandler: false);
        http.Timeout = TimeSpan.FromSeconds(10);

        try
        {
            using var resp = await http.GetAsync($"{baseUrl}/v1/models", ct).ConfigureAwait(false);
            string body = await resp.Content.ReadAsStringAsync(ct).ConfigureAwait(false);
            if (!resp.IsSuccessStatusCode)
            {
                return new HavenDiffusionTelemetry
                {
                    ServerUrl = baseUrl,
                    IsReachable = false,
                    ErrorMessage = $"HTTP {(int)resp.StatusCode}: {resp.ReasonPhrase}"
                };
            }

            var models = new List<string>();
            using var doc = JsonDocument.Parse(body);
            if (doc.RootElement.TryGetProperty("data", out var dataEl) && dataEl.ValueKind == JsonValueKind.Array)
            {
                foreach (var item in dataEl.EnumerateArray())
                {
                    if (item.TryGetProperty("id", out var idEl) && idEl.GetString() is string id && !string.IsNullOrWhiteSpace(id))
                    {
                        models.Add(id);
                    }
                }
            }

            return new HavenDiffusionTelemetry
            {
                ServerUrl = baseUrl,
                IsReachable = true,
                ActiveModel = models.FirstOrDefault(),
                Models = models
            };
        }
        catch (Exception ex)
        {
            return new HavenDiffusionTelemetry
            {
                ServerUrl = baseUrl,
                IsReachable = false,
                ErrorMessage = ex.Message
            };
        }
    }

    public static async Task<byte[]> SmokeRenderAsync(
        string serverUrl,
        string prompt,
        string? model = null,
        int width = 512,
        int height = 512,
        int steps = 12,
        CancellationToken ct = default,
        HttpMessageHandler? httpHandler = null)
    {
        string baseUrl = string.IsNullOrWhiteSpace(serverUrl) ? "http://127.0.0.1:1234" : serverUrl.Trim().TrimEnd('/');
        using var http = httpHandler is null ? new HttpClient() : new HttpClient(httpHandler, disposeHandler: false);
        http.Timeout = TimeSpan.FromSeconds(120);

        var payload = new Dictionary<string, object>
        {
            ["prompt"] = prompt,
            ["size"] = $"{width}x{height}",
            ["steps"] = steps,
            ["response_format"] = "b64_json"
        };
        if (!string.IsNullOrWhiteSpace(model)) payload["model"] = model;

        string json = JsonSerializer.Serialize(payload);
        using var content = new StringContent(json, Encoding.UTF8, "application/json");
        using var resp = await http.PostAsync($"{baseUrl}/v1/images/generations", content, ct).ConfigureAwait(false);
        string body = await resp.Content.ReadAsStringAsync(ct).ConfigureAwait(false);
        resp.EnsureSuccessStatusCode();

        using var doc = JsonDocument.Parse(body);
        if (doc.RootElement.TryGetProperty("data", out var arr) && arr.GetArrayLength() > 0 &&
            arr[0].TryGetProperty("b64_json", out var b64El))
        {
            return Convert.FromBase64String(b64El.GetString() ?? string.Empty);
        }

        throw new InvalidOperationException("Haven Diffusion returned no image payload.");
    }
}
