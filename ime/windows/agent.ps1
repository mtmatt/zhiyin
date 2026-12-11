# Start the ranking daemon at sign-in (and now), or stop doing so.
# It runs with pythonw.exe, so no console window opens.
#
# Usage: powershell -ExecutionPolicy Bypass -File ime\windows\agent.ps1 install|uninstall
param([Parameter(Mandatory = $true)][ValidateSet("install", "uninstall")][string]$Action)
$ErrorActionPreference = "Stop"

$repo = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$pythonw = Join-Path $repo ".venv\Scripts\pythonw.exe"
$server = Join-Path $repo "ime\server.py"
$runKey = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Run"
$name = "ZhiyinEngine"

if ($Action -eq "install") {
    if (-not (Test-Path $pythonw)) { throw "no $pythonw : create the virtual environment first" }
    Set-ItemProperty -Path $runKey -Name $name -Value "`"$pythonw`" `"$server`""
    Start-Process -FilePath $pythonw -ArgumentList "`"$server`"" -WindowStyle Hidden
    Write-Output "installed: the daemon starts at sign-in (and was started now)"
} else {
    Remove-ItemProperty -Path $runKey -Name $name -ErrorAction SilentlyContinue
    if (Test-Path $pythonw) {
        # Ask the running daemon to save and exit (it has no console to close).
        $python = Join-Path $repo ".venv\Scripts\python.exe"
        $zhiyin = Join-Path $repo "zhiyin"
        & $python -c "import sys; sys.path.insert(0, sys.argv[1]); import platforms
try: platforms.request({'op': 'shutdown'}); print('stopped the running daemon')
except (OSError, ValueError): pass" $zhiyin
    }
    Write-Output "removed: the daemon no longer starts at sign-in"
}
