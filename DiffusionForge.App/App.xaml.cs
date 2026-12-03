// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-DiffusionForge-Commercial

using System.Windows;

namespace DiffusionForge.App;

public partial class App : Application
{
    public App()
    {
        DispatcherUnhandledException += (_, e) =>
        {
            MessageBox.Show(
                $"Diffusion Forge caught an unexpected error:\n\n{e.Exception.Message}",
                "Diffusion Forge",
                MessageBoxButton.OK,
                MessageBoxImage.Warning);
            e.Handled = true;
        };
    }
}
