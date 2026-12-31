# Assembles the standalone Windows x64 release archive of 知音 (Zhiyin):
#   build\dist\Zhiyin-<VERSION>-windows-x64.zip
#   build\dist\Zhiyin-<VERSION>-windows-x64.zip.sha256
#
# Layout inside Zhiyin-<VERSION>-windows-x64\:
#   python\                     CPython 3.12 (python-build-standalone) + llama-cpp-python
#   engine\zhiyin\              engine\, lm.py, llama_lm.py, collision_stats.py,
#                               char_ngram.py, platforms.py
#   engine\ime\                 server.py, sync.py, settings.py,
#                               windows\pime\{zhiyin_pime.py,ime.json,zhiyin.ico}
#   engine\packs\               the optional domain packs
#   engine\BUNDLED              marks a bundled run (user data -> %LOCALAPPDATA%\Zhiyin)
#   data\                       McBopomofo lexicon, PTT n-gram table, Qwen3-0.6B GGUF
#   install.bat / install.ps1   double-click installer (installs to C:\Program Files\Zhiyin)
#   uninstall.bat / uninstall.ps1
#   LICENSE, THIRD_PARTY_NOTICES.md
#
# Usage:
#   pwsh -File release\build_windows.ps1 [-Version 0.1.10] [-WheelDir C:\wheels]
param(
    [string]$Version = "",
    [string]$WheelDir = ""
)
$ErrorActionPreference = "Stop"

$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
$Root = (Resolve-Path (Join-Path $Here "..")).Path
if (-not $Version) {
    $Version = (Get-Content (Join-Path $Here "VERSION") -Raw).Trim()
}
if ($Version -notmatch '^[0-9]+(\.[0-9]+){1,2}$') {
    throw "Version '$Version' is not like 1.2 or 1.2.3"
}

$Dist = Join-Path $Root "build\dist"
$Cache = Join-Path $Root "build\cache"
$StageName = "Zhiyin-$Version-windows-x64"
$Stage = Join-Path $Dist $StageName
$ZipPath = Join-Path $Dist "$StageName.zip"

# CPython 3.12.16 from python-build-standalone (matches release/build_app.sh).
$PythonUrl = "https://github.com/astral-sh/python-build-standalone/releases/download/20261208/cpython-3.12.16%2B20261208-x86_64-pc-windows-msvc-install_only_stripped.tar.gz"
$PythonSha256 = "82436afd216d3c0b6475bca0a89303805e1f06078403daee00704f702759c7d8"
$GgufName = "zhiyin-2.1-motif-0.1b-q8_0.gguf"
$PleName = ($GgufName -replace '\.gguf$', '.ple_layer0.npz')

$DataFiles = @(
    "mcbopomofo\BPMFBase.txt",
    "mcbopomofo\BPMFMappings.txt",
    "mcbopomofo\phrase.occ",
    "corpora\ptt\lexicon.txt",
    "corpora\ptt\counts.occ",
    "corpora\ptt\char3.pkl",
    "corpora\domain\lexicon.txt",
    "corpora\domain\counts.occ",
    "models\v03\a0829_monotone_lgbm.txt",
    "models\v03\a0572_dirichlet_channel.npz"
)
foreach ($f in $DataFiles) {
    if (-not (Test-Path (Join-Path $Root "data\$f"))) {
        throw "data\$f is missing: run tools/fetch_data.sh"
    }
}
if (-not (Test-Path (Join-Path $Root "data\mcbopomofo\LICENSE.txt"))) {
    throw "data\mcbopomofo\LICENSE.txt is missing"
}
if (-not (Test-Path (Join-Path $Root "data\models\$GgufName"))) {
    throw "data\models\$GgufName is missing"
}

Write-Output "== 知音 $Version for Windows x64 -> $ZipPath"
New-Item -ItemType Directory -Force -Path $Dist, $Cache | Out-Null
if (Test-Path $Stage) { Remove-Item -Recurse -Force $Stage }
if (Test-Path $ZipPath) { Remove-Item -Force $ZipPath }
if (Test-Path "$ZipPath.sha256") { Remove-Item -Force "$ZipPath.sha256" }
New-Item -ItemType Directory -Force -Path $Stage | Out-Null

# --- Python ----------------------------------------------------------------
$TarballName = "cpython-3.12.16+20261208-x86_64-pc-windows-msvc-install_only_stripped.tar.gz"
$Tarball = Join-Path $Cache $TarballName
if (-not (Test-Path $Tarball)) {
    Write-Output "downloading $PythonUrl"
    Invoke-WebRequest -Uri $PythonUrl -OutFile "$Tarball.part"
    Move-Item -Force "$Tarball.part" $Tarball
}
$ActualHash = (Get-FileHash -Algorithm SHA256 -Path $Tarball).Hash.ToLowerInvariant()
if ($ActualHash -ne $PythonSha256) {
    throw "$Tarball SHA-256 mismatch ($ActualHash != $PythonSha256)"
}

$Work = Join-Path ([System.IO.Path]::GetTempPath()) ("zhiyin-build-" + [System.Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $Work | Out-Null
try {
    tar -xzf $Tarball -C $Work
    $ExtractedPy = Join-Path $Work "python"
    if (-not (Test-Path (Join-Path $ExtractedPy "python.exe"))) {
        throw "the tarball holds no python\python.exe"
    }
    Move-Item $ExtractedPy (Join-Path $Stage "python")
    $Py = Join-Path $Stage "python\python.exe"
    $Stdlib = Join-Path $Stage "python\Lib"
    $Site = Join-Path $Stdlib "site-packages"

    $ReqFile = Join-Path $Here "requirements-llama.txt"
    if ($WheelDir -and (Test-Path $WheelDir)) {
        & $Py -I -m pip install --no-cache-dir --find-links $WheelDir -r $ReqFile
    } else {
        & $Py -I -m pip install --no-cache-dir -r $ReqFile
    }
    if ($LASTEXITCODE -ne 0) { throw "pip install failed" }
    & $Py -I -m pip check
    if ($LASTEXITCODE -ne 0) { throw "pip check failed" }

    # Prune unneeded stdlib/build files.
    foreach ($dir in @("test", "idlelib", "tkinter", "turtledemo", "ensurepip", "lib2to3", "pydoc_data")) {
        $p = Join-Path $Stdlib $dir
        if (Test-Path $p) { Remove-Item -Recurse -Force $p }
    }
    foreach ($p in @(
        (Join-Path $Site "pip"),
        (Join-Path $Stage "python\include"),
        (Join-Path $Stage "python\tcl"),
        (Join-Path $Stage "python\Scripts")
    )) {
        if (Test-Path $p) { Remove-Item -Recurse -Force $p }
    }
    Get-ChildItem -Path $Site -Filter "pip-*.dist-info" -Directory -ErrorAction SilentlyContinue | Remove-Item -Recurse -Force
    Get-ChildItem -Path (Join-Path $Stage "python") -Recurse -Include "__pycache__" -Directory -ErrorAction SilentlyContinue | Remove-Item -Recurse -Force
    # The daemon runs as a copy of pythonw.exe named zhiyind.exe, so Task
    # Manager's Details tab names it instead of showing another pythonw.exe
    # (the Processes tab shows the file's description, still "Python").
    Copy-Item -Force (Join-Path $Stage "python\pythonw.exe") (Join-Path $Stage "python\zhiyind.exe")

    # --- Engine ------------------------------------------------------------
    $Engine = Join-Path $Stage "engine"
    New-Item -ItemType Directory -Force -Path `
        (Join-Path $Engine "zhiyin\engine"), `
        (Join-Path $Engine "ime\windows\pime") | Out-Null

    foreach ($f in @("lm.py", "llama_lm.py", "collision_stats.py", "char_ngram.py", "platforms.py")) {
        Copy-Item (Join-Path $Root "zhiyin\$f") (Join-Path $Engine "zhiyin\$f")
    }
    Copy-Item (Join-Path $Root "zhiyin\engine\*.py") (Join-Path $Engine "zhiyin\engine")
    foreach ($f in @("server.py", "sync.py", "settings.py")) {
        Copy-Item (Join-Path $Root "ime\$f") (Join-Path $Engine "ime\$f")
    }
    foreach ($f in @("zhiyin_pime.py", "ime.json", "zhiyin.ico")) {
        Copy-Item (Join-Path $Root "ime\windows\pime\$f") (Join-Path $Engine "ime\windows\pime\$f")
    }
    foreach ($pack in Get-ChildItem -Directory (Join-Path $Root "packs")) {
        $dst = Join-Path $Engine "packs\$($pack.Name)"
        New-Item -ItemType Directory -Force -Path $dst | Out-Null
        foreach ($f in @("pack.json", "lexicon.txt", "counts.occ")) {
            Copy-Item (Join-Path $pack.FullName $f) (Join-Path $dst $f)
        }
    }
    Set-Content -Path (Join-Path $Engine "BUNDLED") -Value "Zhiyin $Version" -Encoding UTF8 -NoNewline

    & $Py -I -m compileall -q --invalidation-mode unchecked-hash $Engine
    if ($LASTEXITCODE -ne 0) { throw "engine compileall failed" }

    # --- Data & Licenses ---------------------------------------------------
    foreach ($f in $DataFiles) {
        $dst = Join-Path $Stage "data\$f"
        New-Item -ItemType Directory -Force -Path (Split-Path -Parent $dst) | Out-Null
        Copy-Item (Join-Path $Root "data\$f") $dst
    }
    New-Item -ItemType Directory -Force -Path (Join-Path $Stage "data\models") | Out-Null
    Copy-Item (Join-Path $Root "data\models\$GgufName") (Join-Path $Stage "data\models\$GgufName")
    if (Test-Path (Join-Path $Root "data\models\$PleName")) {
        Copy-Item (Join-Path $Root "data\models\$PleName") (Join-Path $Stage "data\models\$PleName")
    }
    # The model's license, always from the repository (not a copy in data\).
    Copy-Item (Join-Path $Here "MODEL_LICENSE.txt") (Join-Path $Stage "data\models\LICENSE")
    Copy-Item (Join-Path $Root "LICENSE") (Join-Path $Stage "LICENSE")
    Copy-Item (Join-Path $Here "THIRD_PARTY_NOTICES.md") (Join-Path $Stage "THIRD_PARTY_NOTICES.md")
    Copy-Item (Join-Path $Root "data\mcbopomofo\LICENSE.txt") (Join-Path $Stage "data\mcbopomofo\LICENSE.txt")

    # --- One-click installer & uninstaller ---------------------------------
    $InstallPs1 = @'
# Install 知音 (Zhiyin) standalone bundle for Windows (PIME / TSF).
# Run via install.bat (double-click) or Administrator PowerShell.
param(
    [string]$InstallDir = "C:\Program Files\Zhiyin"
)
$ErrorActionPreference = "Stop"

# Auto-elevate if not running as Administrator (needed for Program Files & PIME).
$principal = New-Object Security.Principal.WindowsPrincipal([Security.Principal.WindowsIdentity]::GetCurrent())
if (-not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    Start-Process powershell -Verb RunAs -ArgumentList @(
        "-ExecutionPolicy", "Bypass", "-File", "`"$PSCommandPath`"", "-InstallDir", "`"$InstallDir`""
    )
    exit 0
}

$src = Split-Path -Parent $MyInvocation.MyCommand.Path
$pimeRoots = @("C:\Program Files (x86)\PIME", "C:\Program Files\PIME")
$pime = $pimeRoots | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $pime) {
    Write-Warning "尚未偵測到 PIME 輸入法框架。"
    Write-Output "請先安裝 PIME：https://github.com/EasyIME/PIME/releases"
    Write-Output "安裝完 PIME 後再重新執行 install.bat 即可。"
    Read-Host "按 Enter 結束"
    exit 1
}

# Stop an existing daemon cleanly if installed.
$oldPy = Join-Path $InstallDir "python\python.exe"
$oldZhiyin = Join-Path $InstallDir "engine\zhiyin"
if ((Test-Path $oldPy) -and (Test-Path $oldZhiyin)) {
    & $oldPy -I -B -c "import sys; sys.path.insert(0, sys.argv[1]); import platforms
try: platforms.request({'op': 'shutdown'}, timeout=2)
except Exception: pass" $oldZhiyin 2>$null
    Start-Sleep -Milliseconds 400
}

Write-Output "== 安裝檔案至 $InstallDir"
New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
foreach ($sub in @("python", "engine", "data")) {
    $dst = Join-Path $InstallDir $sub
    if (Test-Path $dst) { Remove-Item -Recurse -Force $dst }
    Copy-Item -Recurse -Force (Join-Path $src $sub) $dst
}
foreach ($f in @("LICENSE", "THIRD_PARTY_NOTICES.md", "uninstall.ps1", "uninstall.bat")) {
    Copy-Item -Force (Join-Path $src $f) (Join-Path $InstallDir $f)
}

Write-Output "== 註冊知音至 PIME ($pime)"
$pimeDest = Join-Path $pime "python\input_methods\zhiyin"
New-Item -ItemType Directory -Force -Path $pimeDest | Out-Null
Copy-Item -Force (Join-Path $InstallDir "engine\ime\windows\pime\ime.json") $pimeDest
Copy-Item -Force (Join-Path $InstallDir "engine\ime\windows\pime\zhiyin_pime.py") $pimeDest
Copy-Item -Force (Join-Path $InstallDir "engine\ime\windows\pime\zhiyin.ico") $pimeDest
[System.IO.File]::WriteAllText((Join-Path $pimeDest "repo_path.txt"), (Join-Path $InstallDir "engine"), (New-Object System.Text.UTF8Encoding($false)))
foreach ($arch in @("x64", "x86")) {
    $dll = Join-Path $pime "$arch\PIMETextService.dll"
    if (Test-Path $dll) {
        Start-Process -FilePath "regsvr32.exe" -ArgumentList "/s", "`"$dll`"" -Wait -NoNewWindow
    }
}

Write-Output "== 設定登入自動啟動並啟動背景排序引擎"
$zhiyind = Join-Path $InstallDir "python\zhiyind.exe"
$server = Join-Path $InstallDir "engine\ime\server.py"
$runKey = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Run"
Set-ItemProperty -Path $runKey -Name "ZhiyinEngine" -Value "`"$zhiyind`" -I -B -X utf8 `"$server`" --redirect-output"
Start-Process -FilePath $zhiyind -ArgumentList "-I", "-B", "-X", "utf8", "`"$server`"", "--redirect-output" -WindowStyle Hidden

Write-Output ""
Write-Output "安裝完成！請重新啟動 PIME（或重新登入 Windows），再到 Windows 語言設定加入「知音 (Zhiyin)」。"
Write-Output "如需移除：執行 $InstallDir\uninstall.bat。"
Read-Host "按 Enter 結束"
'@
    Set-Content -Path (Join-Path $Stage "install.ps1") -Value $InstallPs1 -Encoding utf8BOM

    $UninstallPs1 = @'
# Uninstall 知音 (Zhiyin) standalone bundle for Windows.
param(
    [string]$InstallDir = "C:\Program Files\Zhiyin",
    [switch]$Purge
)
$ErrorActionPreference = "Stop"

$principal = New-Object Security.Principal.WindowsPrincipal([Security.Principal.WindowsIdentity]::GetCurrent())
if (-not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    $argsList = @("-ExecutionPolicy", "Bypass", "-File", "`"$PSCommandPath`"", "-InstallDir", "`"$InstallDir`"")
    if ($Purge) { $argsList += "-Purge" }
    Start-Process powershell -Verb RunAs -ArgumentList $argsList
    exit 0
}

Remove-ItemProperty -Path "HKCU:\Software\Microsoft\Windows\CurrentVersion\Run" -Name "ZhiyinEngine" -ErrorAction SilentlyContinue

$py = Join-Path $InstallDir "python\python.exe"
$zhiyin = Join-Path $InstallDir "engine\zhiyin"
if ((Test-Path $py) -and (Test-Path $zhiyin)) {
    & $py -I -B -c "import sys; sys.path.insert(0, sys.argv[1]); import platforms
try: platforms.request({'op': 'shutdown'}, timeout=2)
except Exception: pass" $zhiyin 2>$null
    Start-Sleep -Milliseconds 400
}

foreach ($pime in @("C:\Program Files (x86)\PIME", "C:\Program Files\PIME")) {
    $pimeDest = Join-Path $pime "python\input_methods\zhiyin"
    if (Test-Path $pimeDest) {
        Remove-Item -Recurse -Force $pimeDest
        Write-Output "已移除 PIME 模組：$pimeDest"
    }
}

if (Test-Path $InstallDir) {
    Remove-Item -Recurse -Force $InstallDir
    Write-Output "已移除程式目錄：$InstallDir"
}

$userData = Join-Path $env:LOCALAPPDATA "Zhiyin"
if ($Purge -and (Test-Path $userData)) {
    Remove-Item -Recurse -Force $userData
    Write-Output "已刪除個人詞頻資料：$userData"
} else {
    Write-Output "個人詞頻保留於 $userData（加 -Purge 參數可一併刪除）。"
}
Read-Host "按 Enter 結束"
'@
    Set-Content -Path (Join-Path $Stage "uninstall.ps1") -Value $UninstallPs1 -Encoding utf8BOM

    Set-Content -Path (Join-Path $Stage "install.bat") -Value "@echo off`r`npowershell -ExecutionPolicy Bypass -File `"%~dp0install.ps1`"`r`n" -Encoding ASCII
    Set-Content -Path (Join-Path $Stage "uninstall.bat") -Value "@echo off`r`npowershell -ExecutionPolicy Bypass -File `"%~dp0uninstall.ps1`" %*`r`n" -Encoding ASCII

    # --- Privacy & Smoke Checks --------------------------------------------
    $BadFiles = Get-ChildItem -Path (Join-Path $Stage "data") -Recurse -File | Where-Object {
        $_.Name -like "model*.json" -or $_.Name -like "ime_log*.jsonl" -or $_.Name -eq "messages.jsonl"
    }
    if ($BadFiles) {
        throw "Personal files found inside bundle: $($BadFiles.FullName -join ', ')"
    }

    $SmokeLocal = Join-Path $Work "localappdata"
    New-Item -ItemType Directory -Force -Path $SmokeLocal | Out-Null
    $OldLocal = $env:LOCALAPPDATA
    try {
        $env:LOCALAPPDATA = $SmokeLocal
        $SmokeCode = @"
import os, sys
sys.path.insert(0, r'$Engine\zhiyin')
import engine, llama_lm, llama_cpp
assert engine.BUNDLED and os.path.samefile(engine.DATA, r'$Stage\data'), engine.DATA
assert engine.PERSONAL.startswith(r'$SmokeLocal'), engine.PERSONAL
assert set(engine.find_packs()) == {'acg', 'medical', 'taiwan_local'} and not engine.enabled_packs(), engine.find_packs()
assert os.path.isfile(engine.GGUF_MODEL) and os.path.isfile(engine.NGRAM)
from engine.v03_ranker import PureNumpyLGBM
assert os.path.isfile(os.path.join(engine.V03_MODELS, 'a0829_monotone_lgbm.txt'))
assert os.path.isfile(os.path.join(engine.V03_MODELS, 'a0572_dirichlet_channel.npz'))
assert PureNumpyLGBM(os.path.join(engine.V03_MODELS, 'a0829_monotone_lgbm.txt')).num_features == 20
assert hasattr(llama_cpp.llama_context_default_params(), 'kv_unified')
print('smoke test OK:', engine.DATA, '| llama-cpp-python', llama_cpp.__version__)
"@
        & $Py -I -B -X utf8 -c $SmokeCode
        if ($LASTEXITCODE -ne 0) { throw "smoke test failed" }
        foreach ($f in @("server.py", "sync.py", "settings.py")) {
            & $Py -I -B -X utf8 (Join-Path $Engine "ime\$f") --help | Out-Null
            if ($LASTEXITCODE -ne 0) { throw "bundled ime\$f failed --help" }
        }
    } finally {
        $env:LOCALAPPDATA = $OldLocal
    }

    # --- Zip Archive -------------------------------------------------------
    Compress-Archive -Path $Stage -DestinationPath $ZipPath -CompressionLevel Optimal
    $ZipHash = (Get-FileHash -Algorithm SHA256 -Path $ZipPath).Hash.ToLowerInvariant()
    Set-Content -Path "$ZipPath.sha256" -Value "$ZipHash  $(Split-Path -Leaf $ZipPath)" -Encoding ASCII
    Write-Output "built $ZipPath (SHA-256: $ZipHash)"
} finally {
    if (Test-Path $Work) { Remove-Item -Recurse -Force $Work }
}
