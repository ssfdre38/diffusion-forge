# Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-DiffusionForge-Commercial
<#
.SYNOPSIS
    Publishes standalone Release binaries for Diffusion Forge (WPF Studio + Headless CLI).
.EXAMPLE
    .\publish.ps1
    .\publish.ps1 -SelfContained
#>
[CmdletBinding()]
param(
    [string]$Runtime = "win-x64",
    [switch]$SelfContained,
    [string]$OutputDir = ""
)

$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
if ([string]::IsNullOrWhiteSpace($OutputDir)) {
    $OutputDir = Join-Path $repoRoot "dist\$Runtime"
}

$scFlag = if ($SelfContained) { "true" } else { "false" }
Write-Host "Publishing Diffusion Forge ($Runtime | SelfContained=$scFlag) -> $OutputDir" -ForegroundColor Cyan

New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null

# 1. Headless CLI + Native HTTP API Server (diffusion-forge.exe)
dotnet publish (Join-Path $repoRoot "DiffusionForge.Core\DiffusionForge.Core.csproj") `
    -c Release -r $Runtime -p:SelfContained=$scFlag `
    -p:PublishSingleFile=true -p:IncludeNativeLibrariesForSelfExtract=true `
    -o $OutputDir --nologo
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

# 2. WPF Desktop Studio (DiffusionForge.exe)
if ($Runtime.StartsWith("win-")) {
    dotnet publish (Join-Path $repoRoot "DiffusionForge.App\DiffusionForge.App.csproj") `
        -c Release -r $Runtime -p:SelfContained=$scFlag `
        -p:PublishSingleFile=true -p:IncludeNativeLibrariesForSelfExtract=true `
        -o $OutputDir --nologo
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

foreach ($doc in @("LICENSE", "NOTICE", "COMMERCIAL_LICENSE.md", "RESELL_COMMERCIAL_LICENSE.md", "README.md")) {
    $src = Join-Path $repoRoot $doc
    if (Test-Path $src) { Copy-Item $src $OutputDir -Force }
}

Write-Host "`nPublished Diffusion Forge cleanly to: $OutputDir" -ForegroundColor Green
Get-ChildItem $OutputDir | Format-Table Name, Length -AutoSize
