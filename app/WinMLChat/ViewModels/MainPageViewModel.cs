using System;
using System.Collections.Generic;
using System.Collections.ObjectModel;
using System.Threading;
using System.Threading.Tasks;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using Microsoft.UI.Dispatching;
using WinMLChat.Models;
using WinMLChat.Services;

namespace WinMLChat.ViewModels;

/// <summary>
/// Chat ViewModel: holds the conversation, sends prompts to the local WinML
/// Qwen3 backend, and appends streamed assistant tokens to the UI.
/// </summary>
public partial class MainPageViewModel : ObservableObject
{
    private const string SystemPrompt =
        "You are a helpful assistant running locally on a Windows ML NPU.";

    private readonly ChatClient _client = new();
    private CancellationTokenSource? _cts;

    public ObservableCollection<ChatMessage> Messages { get; } = new();

    /// <summary>Raised after a message is added so the view can scroll to the end.</summary>
    public event EventHandler? ScrollToEndRequested;

    [ObservableProperty]
    public partial string InputText { get; set; } = string.Empty;

    [ObservableProperty]
    public partial string StatusText { get; set; } = "Connecting to backend…";

    [ObservableProperty]
    public partial bool IsBackendReady { get; set; }

    [ObservableProperty]
    public partial bool IsGenerating { get; set; }

    public MainPageViewModel()
    {
        _ = PollHealthAsync();
    }

    private bool CanSend => IsBackendReady && !IsGenerating && !string.IsNullOrWhiteSpace(InputText);

    partial void OnInputTextChanged(string value) => SendCommand.NotifyCanExecuteChanged();
    partial void OnIsBackendReadyChanged(bool value) => SendCommand.NotifyCanExecuteChanged();

    partial void OnIsGeneratingChanged(bool value)
    {
        SendCommand.NotifyCanExecuteChanged();
        CancelCommand.NotifyCanExecuteChanged();
    }

    private async Task PollHealthAsync()
    {
        while (!IsBackendReady)
        {
            var health = await _client.GetHealthAsync().ConfigureAwait(true);
            if (health is null)
            {
                StatusText = "Waiting for backend at http://127.0.0.1:8000 …";
            }
            else if (health.Status == "ready")
            {
                IsBackendReady = true;
                StatusText = $"Ready · {health.Model} · {health.ExecutionProvider ?? health.Device}";
                return;
            }
            else if (health.Status == "error")
            {
                StatusText = $"Backend error: {health.Error}";
                return;
            }
            else
            {
                StatusText = "Model is loading (first build can take ~20–40 min)…";
            }

            await Task.Delay(2000).ConfigureAwait(true);
        }
    }

    [RelayCommand(CanExecute = nameof(CanSend))]
    private async Task SendAsync()
    {
        var prompt = InputText.Trim();
        if (prompt.Length == 0)
        {
            return;
        }

        InputText = string.Empty;
        Messages.Add(new ChatMessage("user", prompt));
        ScrollToEndRequested?.Invoke(this, EventArgs.Empty);

        var assistant = new ChatMessage("assistant", string.Empty);
        Messages.Add(assistant);

        IsGenerating = true;
        _cts = new CancellationTokenSource();
        try
        {
            var turns = BuildTurns();
            var any = false;
            await foreach (var piece in _client
                .StreamChatAsync(turns, _cts.Token)
                .ConfigureAwait(true))
            {
                if (piece.Length == 0)
                {
                    continue;
                }

                assistant.Text += piece;
                any = true;
                ScrollToEndRequested?.Invoke(this, EventArgs.Empty);
            }

            if (!any)
            {
                assistant.Text = "(no response)";
            }

            ScrollToEndRequested?.Invoke(this, EventArgs.Empty);
        }
        catch (OperationCanceledException)
        {
            assistant.Text += assistant.Text.Length > 0 ? " …(stopped)" : "(stopped)";
        }
        catch (Exception ex)
        {
            assistant.Text = $"⚠️ Request failed: {ex.Message}";
        }
        finally
        {
            IsGenerating = false;
            _cts?.Dispose();
            _cts = null;
            ScrollToEndRequested?.Invoke(this, EventArgs.Empty);
        }
    }

    private bool CanCancel => IsGenerating;

    [RelayCommand(CanExecute = nameof(CanCancel))]
    private void Cancel() => _cts?.Cancel();

    [RelayCommand]
    private void Clear()
    {
        if (IsGenerating)
        {
            return;
        }

        Messages.Clear();
    }

    private List<ChatTurn> BuildTurns()
    {
        // Single-turn only: send just the system prompt and the most recent user
        // message, without prior conversation history. This keeps each request
        // short (the small Qwen3-0.6B is most reliable on single-turn prompts).
        var turns = new List<ChatTurn> { new("system", SystemPrompt) };

        for (var i = Messages.Count - 1; i >= 0; i--)
        {
            var m = Messages[i];
            if (m.Role == "user" && m.Text.Length > 0)
            {
                turns.Add(new ChatTurn("user", m.Text));
                break;
            }
        }

        return turns;
    }
}
