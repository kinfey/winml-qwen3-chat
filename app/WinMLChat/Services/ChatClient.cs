using System;
using System.Collections.Generic;
using System.IO;
using System.Net.Http;
using System.Runtime.CompilerServices;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using System.Threading;
using System.Threading.Tasks;

namespace WinMLChat.Services;

/// <summary>
/// Minimal OpenAI-compatible client for the local WinML Qwen3 backend.
/// Streams a completion from <c>POST /v1/chat/completions</c> (SSE).
/// </summary>
public sealed class ChatClient
{
    private readonly HttpClient _http;

    public ChatClient(string baseUrl = "http://127.0.0.1:8000")
    {
        _http = new HttpClient
        {
            BaseAddress = new Uri(baseUrl),
            // Generation can take a while on first prompt; allow long responses.
            Timeout = Timeout.InfiniteTimeSpan,
        };
    }

    public async Task<HealthInfo?> GetHealthAsync(CancellationToken ct = default)
    {
        try
        {
            using var resp = await _http.GetAsync("/v1/health", ct).ConfigureAwait(false);
            resp.EnsureSuccessStatusCode();
            var json = await resp.Content.ReadAsStringAsync(ct).ConfigureAwait(false);
            return JsonSerializer.Deserialize<HealthInfo>(json, JsonOpts);
        }
        catch
        {
            return null;
        }
    }

    /// <summary>
    /// Request a full, non-streamed completion for the given conversation and
    /// return the assistant message text.
    /// </summary>
    /// <remarks>
    /// Generation parameters are sent explicitly and kept in lockstep with the
    /// backend defaults (see <c>backend/server.py</c> request model and
    /// <c>backend/qwen_engine.py</c> GenerationSettings): temperature 0.3,
    /// top_p 0.8, repetition_penalty 1.1, max_tokens 256, non-streamed. If these
    /// backend defaults change, update <see cref="BackendParams"/> to match.
    /// </remarks>
    public async Task<string> CompleteChatAsync(
        IEnumerable<ChatTurn> messages,
        CancellationToken ct = default)
    {
        var payload = new ChatRequest
        {
            Messages = new List<ChatTurn>(messages),
            Stream = false,
            MaxTokens = BackendParams.MaxTokens,
            Temperature = BackendParams.Temperature,
            TopP = BackendParams.TopP,
            RepetitionPenalty = BackendParams.RepetitionPenalty,
            EnableThinking = BackendParams.EnableThinking,
        };

        using var request = new HttpRequestMessage(HttpMethod.Post, "/v1/chat/completions")
        {
            Content = new StringContent(
                JsonSerializer.Serialize(payload, JsonOpts), Encoding.UTF8, "application/json"),
        };

        using var resp = await _http.SendAsync(request, ct).ConfigureAwait(false);
        resp.EnsureSuccessStatusCode();

        var json = await resp.Content.ReadAsStringAsync(ct).ConfigureAwait(false);
        return ParseContent(json);
    }

    /// <summary>
    /// Stream a completion for the given conversation as Server-Sent Events,
    /// yielding assistant text deltas as they arrive.
    /// </summary>
    /// <remarks>
    /// Generation parameters are sent explicitly and kept in lockstep with the
    /// backend defaults (see <see cref="BackendParams"/>): temperature 0.3,
    /// top_p 0.8, repetition_penalty 1.1, max_tokens 256.
    /// </remarks>
    public async IAsyncEnumerable<string> StreamChatAsync(
        IEnumerable<ChatTurn> messages,
        [EnumeratorCancellation] CancellationToken ct = default)
    {
        var payload = new ChatRequest
        {
            Messages = new List<ChatTurn>(messages),
            Stream = true,
            MaxTokens = BackendParams.MaxTokens,
            Temperature = BackendParams.Temperature,
            TopP = BackendParams.TopP,
            RepetitionPenalty = BackendParams.RepetitionPenalty,
            EnableThinking = BackendParams.EnableThinking,
        };

        using var request = new HttpRequestMessage(HttpMethod.Post, "/v1/chat/completions")
        {
            Content = new StringContent(
                JsonSerializer.Serialize(payload, JsonOpts), Encoding.UTF8, "application/json"),
        };

        using var resp = await _http
            .SendAsync(request, HttpCompletionOption.ResponseHeadersRead, ct)
            .ConfigureAwait(false);
        resp.EnsureSuccessStatusCode();

        await using var stream = await resp.Content.ReadAsStreamAsync(ct).ConfigureAwait(false);
        using var reader = new StreamReader(stream, Encoding.UTF8);

        while (true)
        {
            ct.ThrowIfCancellationRequested();
            var line = await reader.ReadLineAsync(ct).ConfigureAwait(false);
            if (line is null)
            {
                yield break;
            }
            if (line.Length == 0 || !line.StartsWith("data:", StringComparison.Ordinal))
            {
                continue;
            }

            var data = line.Substring(5).Trim();
            if (data.Length == 0)
            {
                continue;
            }
            if (data == "[DONE]")
            {
                yield break;
            }

            var piece = ParseDelta(data);
            if (piece.Length > 0)
            {
                yield return piece;
            }
        }
    }

    private static string ParseDelta(string json)
    {
        try
        {
            using var doc = JsonDocument.Parse(json);
            var root = doc.RootElement;
            if (!root.TryGetProperty("choices", out var choices) || choices.GetArrayLength() == 0)
            {
                return string.Empty;
            }

            var delta = choices[0].GetProperty("delta");
            return delta.TryGetProperty("content", out var content)
                ? content.GetString() ?? string.Empty
                : string.Empty;
        }
        catch (JsonException)
        {
            return string.Empty;
        }
    }

    private static string ParseContent(string json)
    {
        try
        {
            using var doc = JsonDocument.Parse(json);
            var root = doc.RootElement;
            if (!root.TryGetProperty("choices", out var choices) || choices.GetArrayLength() == 0)
            {
                return string.Empty;
            }

            var message = choices[0].GetProperty("message");
            return message.TryGetProperty("content", out var content)
                ? content.GetString() ?? string.Empty
                : string.Empty;
        }
        catch (JsonException)
        {
            return string.Empty;
        }
    }

    private static readonly JsonSerializerOptions JsonOpts = new()
    {
        PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower,
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
    };
}

public sealed record ChatTurn(
    [property: JsonPropertyName("role")] string Role,
    [property: JsonPropertyName("content")] string Content);

/// <summary>
/// Default generation parameters, kept in lockstep with the backend defaults
/// (backend/server.py request model + backend/qwen_engine.py GenerationSettings).
/// The app sends these explicitly so the app and the service produce identical
/// output. Update here whenever the backend defaults change.
/// </summary>
public static class BackendParams
{
    public const int MaxTokens = 256;
    public const double Temperature = 0.3;
    public const double TopP = 0.8;
    public const double RepetitionPenalty = 1.1;
    public const bool EnableThinking = false;
}

public sealed class ChatRequest
{
    [JsonPropertyName("messages")] public List<ChatTurn> Messages { get; set; } = new();
    [JsonPropertyName("stream")] public bool Stream { get; set; }

    // Generation parameters: sent explicitly so the app stays in lockstep with
    // the backend defaults (see BackendParams). Null values are omitted from the
    // request body (DefaultIgnoreCondition.WhenWritingNull).
    [JsonPropertyName("max_tokens")] public int? MaxTokens { get; set; }
    [JsonPropertyName("temperature")] public double? Temperature { get; set; }
    [JsonPropertyName("top_p")] public double? TopP { get; set; }
    [JsonPropertyName("repetition_penalty")] public double? RepetitionPenalty { get; set; }
    [JsonPropertyName("enable_thinking")] public bool? EnableThinking { get; set; }
}

public sealed class HealthInfo
{
    [JsonPropertyName("status")] public string? Status { get; set; }
    [JsonPropertyName("model")] public string? Model { get; set; }
    [JsonPropertyName("device")] public string? Device { get; set; }
    [JsonPropertyName("execution_provider")] public string? ExecutionProvider { get; set; }
    [JsonPropertyName("error")] public string? Error { get; set; }
}
