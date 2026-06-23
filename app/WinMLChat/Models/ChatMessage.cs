using CommunityToolkit.Mvvm.ComponentModel;

namespace WinMLChat.Models;

/// <summary>
/// A single chat message. <see cref="Text"/> is observable so the assistant
/// bubble can be updated incrementally while tokens stream in.
/// </summary>
public partial class ChatMessage : ObservableObject
{
    public ChatMessage(string role, string text)
    {
        Role = role;
        Text = text;
    }

    /// <summary>"user", "assistant", or "system".</summary>
    public string Role { get; }

    public bool IsUser => Role == "user";

    [ObservableProperty]
    public partial string Text { get; set; }
}
