# Install or remove 知音 (Zhiyin) as a PIME input method on Windows.
#
# Prerequisites:
#   1. Install PIME (https://github.com/EasyIME/PIME/releases)
#   2. Create this repo's Python .venv with llama-cpp-python and run
#      ime\windows\agent.ps1 install so the ranking daemon runs at sign-in.
#
# Usage (run PowerShell as Administrator):
#   powershell -ExecutionPolicy Bypass -File ime\windows\pime\install.ps1 install|uninstall
param([Parameter(Mandatory = $true)][ValidateSet("install", "uninstall")][string]$Action)
$ErrorActionPreference = "Stop"

$repo = (Resolve-Path (Join-Path $PSScriptRoot "..\..\..")).Path
$pimeRoots = @(
    "C:\Program Files (x86)\PIME",
    "C:\Program Files\PIME"
)
$pime = $pimeRoots | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $pime) {
    throw "PIME not found in Program Files. Install PIME from https://github.com/EasyIME/PIME/releases first."
}

$dest = Join-Path $pime "python\input_methods\zhiyin"

if ($Action -eq "install") {
    New-Item -ItemType Directory -Force -Path $dest | Out-Null
    Copy-Item -Force (Join-Path $PSScriptRoot "ime.json") $dest
    Copy-Item -Force (Join-Path $PSScriptRoot "zhiyin_pime.py") $dest
    Copy-Item -Force (Join-Path $PSScriptRoot "zhiyin.ico") $dest
    [System.IO.File]::WriteAllText((Join-Path $dest "repo_path.txt"), $repo, (New-Object System.Text.UTF8Encoding($false)))
    foreach ($arch in @("x64", "x86")) {
        $dll = Join-Path $pime "$arch\PIMETextService.dll"
        if (Test-Path $dll) {
            Start-Process -FilePath "regsvr32.exe" -ArgumentList "/s", "`"$dll`"" -Wait -NoNewWindow
        }
    }
    Write-Output "Installed 知音 into $dest"
    Write-Output "Restart PIME (or sign out and back in), then add 知音 (Zhiyin) in Windows language settings."
} else {
    if (Test-Path $dest) {
        Remove-Item -Recurse -Force $dest
        Write-Output "Removed $dest"
    } else {
        Write-Output "知音 is not installed in $dest"
    }
}
