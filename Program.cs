// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-DiffusionForge-Commercial

namespace DiffusionForge.Launcher;

/// <summary>
/// Unified root entrypoint:
/// - `dotnet run`               -> Launches WPF Workbench on Windows (or CLI help on Linux/macOS)
/// - `dotnet run -- test`       -> Runs full Diffusion Forge binary/math test suite
/// - `dotnet run -- <command>`  -> Delegates to DiffusionForge.Core CLI
/// </summary>
internal static class Program
{
    [STAThread]
    private static int Main(string[] args)
    {
        if (args.Length == 0)
        {
#if DIFFUSIONFORGE_WINDOWS_UI
            return LaunchWpfWorkbench();
#else
            return DiffusionForge.Core.Program.Main(["--help"]);
#endif
        }

        string cmd = args[0].ToLowerInvariant();
        return cmd switch
        {
            "ui" or "gui" or "workbench" => LaunchUiOrNotify(),
            "test" or "tests" => DiffusionForge.Tests.TestRunner.Main(),
            _ => DiffusionForge.Core.Program.Main(args)
        };
    }

    private static int LaunchUiOrNotify()
    {
#if DIFFUSIONFORGE_WINDOWS_UI
        return LaunchWpfWorkbench();
#else
        Console.Error.WriteLine("The Diffusion Forge WPF Workbench requires Windows. All CLI commands and `dotnet run -- test` run natively on Linux/macOS.");
        return 1;
#endif
    }

#if DIFFUSIONFORGE_WINDOWS_UI
    private static int LaunchWpfWorkbench()
    {
        var app = new System.Windows.Application
        {
            ShutdownMode = System.Windows.ShutdownMode.OnMainWindowClose
        };
        app.DispatcherUnhandledException += (_, e) =>
        {
            System.Windows.MessageBox.Show(
                $"Diffusion Forge caught an unexpected error:\n\n{e.Exception.Message}",
                "Diffusion Forge",
                System.Windows.MessageBoxButton.OK,
                System.Windows.MessageBoxImage.Warning);
            e.Handled = true;
        };
        var window = new DiffusionForge.App.MainWindow();
        app.Run(window);
        return 0;
    }
#endif
}
