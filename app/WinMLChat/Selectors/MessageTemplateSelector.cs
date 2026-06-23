using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using WinMLChat.Models;

namespace WinMLChat.Selectors;

/// <summary>
/// Picks a left-aligned (assistant) or right-aligned (user) bubble template
/// for each <see cref="ChatMessage"/>.
/// </summary>
public sealed partial class MessageTemplateSelector : DataTemplateSelector
{
    public DataTemplate? UserTemplate { get; set; }

    public DataTemplate? AssistantTemplate { get; set; }

    protected override DataTemplate? SelectTemplateCore(object item)
    {
        return item is ChatMessage { IsUser: true } ? UserTemplate : AssistantTemplate;
    }

    protected override DataTemplate? SelectTemplateCore(object item, DependencyObject container)
        => SelectTemplateCore(item);
}
