// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-DiffusionForge-Commercial

using System.IO;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Media;
using DiffusionForge.Core;
using Path = System.IO.Path;

namespace DiffusionForge.App;

/// <summary>
/// Zero-COM, 100% async dark WPF folder browser for mapped NAS shares (HKCU\Network) and UNC paths.
/// Completely eliminates Windows Shell IFileOpenDialog elevated cross-process hangs (AppHangXProcB1)
/// while showing mapped NAS drives like N: (\\nas.ash-forge.com\storage) directly even from elevated terminals.
/// </summary>
public sealed class NasFolderPickerWindow : Window
{
    private sealed record FolderItem(string DisplayName, string FullPath, bool IsParent);

    private readonly TextBox _pathBox;
    private readonly ListBox _folderList;
    private readonly TextBlock _statusLbl;
    private readonly Button _selectBtn;
    private readonly WrapPanel _rootsPanel;
    private CancellationTokenSource? _loadCts;
    private string _currentPath = "";

    public string SelectedPath { get; private set; } = "";

    public NasFolderPickerWindow(string title, string? initialPath = null)
    {
        Title = title;
        Width = 680;
        Height = 520;
        MinWidth = 520;
        MinHeight = 380;
        WindowStartupLocation = WindowStartupLocation.CenterOwner;
        Background = BrushFrom("#0B0D14");
        Foreground = BrushFrom("#F8FAFC");
        ResizeMode = ResizeMode.CanResize;

        var rootGrid = new Grid { Margin = new Thickness(14) };
        rootGrid.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
        rootGrid.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
        rootGrid.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
        rootGrid.RowDefinitions.Add(new RowDefinition { Height = new GridLength(1, GridUnitType.Star) });
        rootGrid.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });

        // Header
        var header = new TextBlock
        {
            Text = title.ToUpperInvariant(),
            FontSize = 11,
            FontWeight = FontWeights.Bold,
            Foreground = BrushFrom("#06B6D4"),
            Margin = new Thickness(0, 0, 0, 8)
        };
        Grid.SetRow(header, 0);
        rootGrid.Children.Add(header);

        // Quick-Jump NAS & Local Drive Chips
        _rootsPanel = new WrapPanel { Margin = new Thickness(0, 0, 0, 8) };
        PopulateDriveChips();
        Grid.SetRow(_rootsPanel, 1);
        rootGrid.Children.Add(_rootsPanel);

        // Path Bar (Up + UNC/Drive TextBox + Go)
        var bar = new Grid { Margin = new Thickness(0, 0, 0, 8) };
        bar.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        bar.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        bar.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

        var upBtn = MakeButton("Up", "#1A2130", "#2E374A", "#E2E8F0");
        upBtn.Margin = new Thickness(0, 0, 6, 0);
        upBtn.Click += (_, _) => NavigateUp();
        Grid.SetColumn(upBtn, 0);
        bar.Children.Add(upBtn);

        _pathBox = new TextBox
        {
            Background = BrushFrom("#0F131C"),
            Foreground = BrushFrom("#F8FAFC"),
            BorderBrush = BrushFrom("#2A3244"),
            BorderThickness = new Thickness(1),
            Padding = new Thickness(8, 6, 8, 6),
            CaretBrush = BrushFrom("#06B6D4"),
            VerticalContentAlignment = VerticalAlignment.Center,
            Margin = new Thickness(0, 0, 6, 0)
        };
        _pathBox.KeyDown += (_, e) =>
        {
            if (e.Key == Key.Enter) _ = NavigateAsync(_pathBox.Text);
        };
        Grid.SetColumn(_pathBox, 1);
        bar.Children.Add(_pathBox);

        var goBtn = MakeButton("Go", "#0E7490", "#06B6D4", "#FFFFFF");
        goBtn.Click += (_, _) => _ = NavigateAsync(_pathBox.Text);
        Grid.SetColumn(goBtn, 2);
        bar.Children.Add(goBtn);

        Grid.SetRow(bar, 2);
        rootGrid.Children.Add(bar);

        // Folder List
        _folderList = new ListBox
        {
            Background = BrushFrom("#141923"),
            Foreground = BrushFrom("#F8FAFC"),
            BorderBrush = BrushFrom("#262C3A"),
            BorderThickness = new Thickness(1),
            DisplayMemberPath = nameof(FolderItem.DisplayName),
            FontSize = 13,
            Padding = new Thickness(4)
        };
        _folderList.MouseDoubleClick += (_, _) =>
        {
            if (_folderList.SelectedItem is FolderItem item)
                _ = NavigateAsync(item.FullPath);
        };
        _folderList.KeyDown += (_, e) =>
        {
            if (e.Key == Key.Enter && _folderList.SelectedItem is FolderItem item)
                _ = NavigateAsync(item.FullPath);
            else if (e.Key == Key.Back)
                NavigateUp();
        };
        Grid.SetRow(_folderList, 3);
        rootGrid.Children.Add(_folderList);

        // Footer (Status + Cancel + Select)
        var footer = new DockPanel { Margin = new Thickness(0, 10, 0, 0) };
        var btns = new StackPanel { Orientation = Orientation.Horizontal, HorizontalAlignment = HorizontalAlignment.Right };
        DockPanel.SetDock(btns, Dock.Right);

        var cancelBtn = MakeButton("Cancel", "#1A2130", "#2E374A", "#E2E8F0");
        cancelBtn.Margin = new Thickness(0, 0, 8, 0);
        cancelBtn.Click += (_, _) => { DialogResult = false; Close(); };

        _selectBtn = MakeButton("Select Folder", "#7C3AED", "#8B5CF6", "#FFFFFF");
        _selectBtn.Click += (_, _) => ConfirmSelection();

        btns.Children.Add(cancelBtn);
        btns.Children.Add(_selectBtn);
        footer.Children.Add(btns);

        _statusLbl = new TextBlock
        {
            Text = "Ready — double-click a folder to open, or click Select Folder.",
            Foreground = BrushFrom("#94A3B8"),
            FontSize = 11.5,
            VerticalAlignment = VerticalAlignment.Center,
            TextTrimming = TextTrimming.CharacterEllipsis
        };
        footer.Children.Add(_statusLbl);

        Grid.SetRow(footer, 4);
        rootGrid.Children.Add(footer);

        Content = rootGrid;
        Closed += (_, _) => _loadCts?.Cancel();

        Loaded += (_, _) =>
        {
            string start = ResolveStartPath(initialPath);
            _ = NavigateAsync(start);
        };
    }

    private void PopulateDriveChips()
    {
        var mapped = FoundryPaths.EnumerateWindowsMappedNetworkDrives();
        foreach (var (letter, remote) in mapped)
        {
            var chip = MakeButton($"{letter}: ({remote})", "#132934", "#06B6D4", "#67E8F9");
            chip.FontSize = 11.5;
            chip.Padding = new Thickness(9, 4, 9, 4);
            chip.Margin = new Thickness(0, 0, 6, 4);
            string target = remote;
            chip.Click += (_, _) => _ = NavigateAsync(target);
            _rootsPanel.Children.Add(chip);
        }

        try
        {
            foreach (var drv in DriveInfo.GetDrives().Where(d => d.IsReady))
            {
                string root = drv.Name;
                var chip = MakeButton(root.TrimEnd('\\'), "#1A2130", "#2E374A", "#CBD5E1");
                chip.FontSize = 11.5;
                chip.Padding = new Thickness(8, 4, 8, 4);
                chip.Margin = new Thickness(0, 0, 6, 4);
                chip.Click += (_, _) => _ = NavigateAsync(root);
                _rootsPanel.Children.Add(chip);
            }
        }
        catch { }
    }

    private static string ResolveStartPath(string? initialPath)
    {
        if (!string.IsNullOrWhiteSpace(initialPath))
        {
            try
            {
                string expanded = FoundryPaths.ExpandPath(initialPath);
                if (expanded.StartsWith(@"\\", StringComparison.Ordinal))
                    return expanded;
            }
            catch { }
        }
        var mapped = FoundryPaths.EnumerateWindowsMappedNetworkDrives();
        if (mapped.Count > 0) return mapped[0].RemotePath;
        return !string.IsNullOrWhiteSpace(initialPath) ? FoundryPaths.ExpandPath(initialPath) : FoundryPaths.GetDefaultProjectsRoot();
    }

    private void NavigateUp()
    {
        if (string.IsNullOrWhiteSpace(_currentPath)) return;
        try
        {
            var parent = Directory.GetParent(_currentPath.TrimEnd('\\', '/'));
            if (parent is not null) _ = NavigateAsync(parent.FullName);
        }
        catch { }
    }

    private void ConfirmSelection()
    {
        string chosen = _folderList.SelectedItem is FolderItem item && !item.IsParent
            ? item.FullPath
            : (!string.IsNullOrWhiteSpace(_currentPath) ? _currentPath : _pathBox.Text.Trim());

        if (string.IsNullOrWhiteSpace(chosen)) return;
        SelectedPath = FoundryPaths.ExpandPath(chosen);
        DialogResult = true;
        Close();
    }

    private async Task NavigateAsync(string rawPath)
    {
        _loadCts?.Cancel();
        _loadCts = new CancellationTokenSource();
        var ct = _loadCts.Token;

        string target;
        try
        {
            target = FoundryPaths.ExpandPath(rawPath);
        }
        catch (Exception ex)
        {
            _statusLbl.Text = $"Invalid path: {ex.Message}";
            return;
        }

        _currentPath = target;
        _pathBox.Text = target;
        _statusLbl.Text = $"Loading {target} ...";
        _folderList.ItemsSource = null;

        try
        {
            var (exists, items, error) = await Task.Run(() =>
            {
                if (!Directory.Exists(target))
                    return (false, new List<FolderItem>(), $"Folder not found or unreachable: {target}");

                var list = new List<FolderItem>();
                try
                {
                    var parent = Directory.GetParent(target.TrimEnd('\\', '/'));
                    if (parent is not null)
                        list.Add(new FolderItem("..  (Parent Folder)", parent.FullName, IsParent: true));
                }
                catch { }

                var opts = new EnumerationOptions
                {
                    RecurseSubdirectories = false,
                    IgnoreInaccessible = true,
                    ReturnSpecialDirectories = false,
                    AttributesToSkip = FileAttributes.System
                };

                var subDirs = Directory.EnumerateDirectories(target, "*", opts)
                    .Where(d => !FoundryPaths.IsInsideIgnoredFolder(d))
                    .OrderBy(d => Path.GetFileName(d), StringComparer.OrdinalIgnoreCase);

                foreach (string d in subDirs)
                {
                    if (ct.IsCancellationRequested) break;
                    list.Add(new FolderItem($"\U0001F4C1  {Path.GetFileName(d)}", d, IsParent: false));
                }
                return (true, list, (string?)null);
            }, ct);

            if (ct.IsCancellationRequested) return;
            if (!exists)
            {
                _statusLbl.Text = error ?? "Folder not found.";
                return;
            }

            _folderList.ItemsSource = items;
            int subCount = items.Count(i => !i.IsParent);
            _statusLbl.Text = $"{subCount:N0} subfolders in {target} — double-click to open, or click Select Folder.";
        }
        catch (OperationCanceledException) { }
        catch (Exception ex)
        {
            if (!ct.IsCancellationRequested)
                _statusLbl.Text = $"Could not list folder: {ex.Message}";
        }
    }

    private static Button MakeButton(string text, string bgHex, string borderHex, string fgHex) => new()
    {
        Content = text,
        Background = BrushFrom(bgHex),
        BorderBrush = BrushFrom(borderHex),
        Foreground = BrushFrom(fgHex),
        BorderThickness = new Thickness(1),
        Padding = new Thickness(12, 6, 12, 6),
        FontWeight = FontWeights.SemiBold,
        Cursor = Cursors.Hand
    };

    private static SolidColorBrush BrushFrom(string hex) =>
        new((Color)ColorConverter.ConvertFromString(hex));
}
