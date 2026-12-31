# Assembles the standalone zero-Python Windows x64 native release archive of 知音 (Zhiyin):
#   build\dist\Zhiyin-<VERSION>-windows-x64.zip
#   build\dist\Zhiyin-<VERSION>-windows-x64.zip.sha256
#
# Layout inside Zhiyin-<VERSION>-windows-x64\:
#   bin\zhiyin_tsf.dll          Native C++ Windows TSF COM text service (zero Python, zero PIME)
#   bin\zhiyin_core.dll         Native Rust engine C-ABI library
#   bin\zhiyin.ico              Input method profile icon
#   BUNDLED                     Marks a bundled run (user data -> %LOCALAPPDATA%\Zhiyin)
#   packs\                      Optional domain packs (acg, medical, taiwan_local)
#   data\                       Native mmap data (ZYLX0001 / ZYNG0001 when present,
#                               lexicon fallback files), GGUF, ZYPLE001, v03 ranker
#   install.bat / install.ps1   Double-click installer (C:\Program Files\Zhiyin + regsvr32)
#   uninstall.bat / uninstall.ps1
#   LICENSE, THIRD_PARTY_NOTICES.md
#
# Zero Python, zero PIME, and zero background daemon are bundled or required at runtime.
#
# Usage:
#   pwsh -File release\build_windows.ps1 [-Version 1.0.0] [-StaticLlamaDir C:\llama-static]
param(
    [string]$Version = "",
    [string]$StaticLlamaDir = ""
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
$StageName = "Zhiyin-$Version-windows-x64"
$Stage = Join-Path $Dist $StageName
$ZipPath = Join-Path $Dist "$StageName.zip"

$GgufName = if ($env:GGUF_NAME) { $env:GGUF_NAME } else { "zhiyin-2.1-motif-0.1b-q8_0.gguf" }
$ZypleName = if ($env:ZYPLE_NAME) { $env:ZYPLE_NAME } else { ($GgufName -replace '\.gguf$', '.ple_layer0.zyple') }

if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
    throw "cargo (Rust toolchain) is required to build zhiyin-core"
}
if (-not (Get-Command cmake -ErrorAction SilentlyContinue)) {
    throw "cmake is required to build ime\windows\native\zhiyin_tsf.dll"
}

# --- Validate runtime data -------------------------------------------------
if (-not (Test-Path (Join-Path $Root "data\models\$GgufName"))) {
    throw "data\models\$GgufName is missing: export it with tools/export_zhiyin2_gguf.py"
}
if (-not (Test-Path (Join-Path $Root "data\models\$ZypleName"))) {
    throw "data\models\$ZypleName (ZYPLE001) is missing: export it with tools/export_ple_native.py"
}
if (-not (Test-Path (Join-Path $Root "data\models\v03\a0829_monotone_lgbm.txt"))) {
    throw "data\models\v03\a0829_monotone_lgbm.txt is missing"
}

$HasZylx = Test-Path (Join-Path $Root "data\lexicon.zylx")
$TextLexiconFiles = @(
    "mcbopomofo\BPMFBase.txt",
    "mcbopomofo\BPMFMappings.txt",
    "mcbopomofo\phrase.occ",
    "corpora\ptt\lexicon.txt",
    "corpora\ptt\counts.occ",
    "corpora\domain\lexicon.txt",
    "corpora\domain\counts.occ"
)
if (-not $HasZylx) {
    foreach ($f in $TextLexiconFiles) {
        if (-not (Test-Path (Join-Path $Root "data\$f"))) {
            throw "data\lexicon.zylx not found and fallback data\$f is missing"
        }
    }
}

Write-Output "== 知音 $Version (Native v1.0, zero Python) for Windows x64 -> $ZipPath"
New-Item -ItemType Directory -Force -Path $Dist | Out-Null
if (Test-Path $Stage) { Remove-Item -Recurse -Force $Stage }
if (Test-Path $ZipPath) { Remove-Item -Force $ZipPath }
if (Test-Path "$ZipPath.sha256") { Remove-Item -Force "$ZipPath.sha256" }
New-Item -ItemType Directory -Force -Path `
    (Join-Path $Stage "bin"), `
    (Join-Path $Stage "packs"), `
    (Join-Path $Stage "data\models\v03") | Out-Null

$Work = Join-Path ([System.IO.Path]::GetTempPath()) ("zhiyin-win-build-" + [System.Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $Work | Out-Null

try {
    # --- Build Rust zhiyin-core (zhiyin_core.dll + zhiyin_core.dll.lib) ----
    Write-Output "== Building rust\zhiyin-core (release)"
    $CargoArgs = @("build", "--manifest-path", (Join-Path $Root "rust\Cargo.toml"), "--release", "-p", "zhiyin-core")
    if ($StaticLlamaDir) {
        $env:ZHIYIN_LLAMA_STATIC_DIR = $StaticLlamaDir
        $CargoArgs += @("--features", "zhiyin-lm/static-llama")
    }
    & cargo @CargoArgs
    if ($LASTEXITCODE -ne 0) { throw "cargo build zhiyin-core failed" }

    $RustRelease = Join-Path $Root "rust\target\release"
    $CoreDll = Join-Path $RustRelease "zhiyin_core.dll"
    if (-not (Test-Path $CoreDll)) {
        throw "expected $CoreDll after cargo build"
    }
    Copy-Item -Force $CoreDll (Join-Path $Stage "bin\zhiyin_core.dll")

    # --- Build Native C++ Windows TSF DLL (zhiyin_tsf.dll) -----------------
    Write-Output "== Building ime\windows\native (zhiyin_tsf.dll)"
    $TsfSrc = Join-Path $Root "ime\windows\native"
    $TsfBuild = Join-Path $Work "tsf-build"
    & cmake -S $TsfSrc -B $TsfBuild `
        -A x64 `
        "-DZHIYIN_CORE_INCLUDE_DIR=$(Join-Path $Root 'rust\zhiyin-core\include')" `
        "-DZHIYIN_CORE_LIB_DIR=$RustRelease"
    if ($LASTEXITCODE -ne 0) { throw "cmake configure for zhiyin_tsf failed" }
    & cmake --build $TsfBuild --config Release
    if ($LASTEXITCODE -ne 0) { throw "cmake build for zhiyin_tsf failed" }

    $TsfDll = Get-ChildItem -Path $TsfBuild -Recurse -Filter "zhiyin_tsf.dll" | Select-Object -First 1
    if (-not $TsfDll) {
        throw "expected zhiyin_tsf.dll under $TsfBuild"
    }
    Copy-Item -Force $TsfDll.FullName (Join-Path $Stage "bin\zhiyin_tsf.dll")
    Copy-Item -Force (Join-Path $Root "ime\windows\pime\zhiyin.ico") (Join-Path $Stage "bin\zhiyin.ico")
    Set-Content -Path (Join-Path $Stage "BUNDLED") -Value "Zhiyin $Version" -Encoding UTF8 -NoNewline

    # --- Domain Packs, Native mmap Data, GGUF, ZYPLE001, v03 ---------------
    foreach ($packDir in (Get-ChildItem -Path (Join-Path $Root "packs") -Directory)) {
        $dstPack = Join-Path $Stage ("packs\" + $packDir.Name)
        New-Item -ItemType Directory -Force -Path $dstPack | Out-Null
        foreach ($pf in @("pack.json", "lexicon.txt", "counts.occ")) {
            Copy-Item -Force (Join-Path $packDir.FullName $pf) (Join-Path $dstPack $pf)
        }
    }

    if ($HasZylx) {
        Copy-Item -Force (Join-Path $Root "data\lexicon.zylx") (Join-Path $Stage "data\lexicon.zylx")
    } else {
        foreach ($f in $TextLexiconFiles) {
            $dst = Join-Path $Stage "data\$f"
            New-Item -ItemType Directory -Force -Path (Split-Path -Parent $dst) | Out-Null
            Copy-Item -Force (Join-Path $Root "data\$f") $dst
        }
    }

    if (Test-Path (Join-Path $Root "data\corpora\ptt\char3.zyng")) {
        New-Item -ItemType Directory -Force -Path (Join-Path $Stage "data\corpora\ptt") | Out-Null
        Copy-Item -Force (Join-Path $Root "data\corpora\ptt\char3.zyng") (Join-Path $Stage "data\corpora\ptt\char3.zyng")
    } elseif (Test-Path (Join-Path $Root "data\ngram.zyng")) {
        Copy-Item -Force (Join-Path $Root "data\ngram.zyng") (Join-Path $Stage "data\ngram.zyng")
    }

    Copy-Item -Force (Join-Path $Root "data\models\$GgufName") (Join-Path $Stage "data\models\$GgufName")
    Copy-Item -Force (Join-Path $Root "data\models\$ZypleName") (Join-Path $Stage "data\models\$ZypleName")
    if (Test-Path (Join-Path $Root "data\models\tokenizer.json")) {
        Copy-Item -Force (Join-Path $Root "data\models\tokenizer.json") (Join-Path $Stage "data\models\tokenizer.json")
    }
    foreach ($v03f in (Get-ChildItem -Path (Join-Path $Root "data\models\v03") -File)) {
        Copy-Item -Force $v03f.FullName (Join-Path $Stage ("data\models\v03\" + $v03f.Name))
    }

    # Licenses
    Copy-Item -Force (Join-Path $Here "MODEL_LICENSE.txt") (Join-Path $Stage "data\models\LICENSE")
    Copy-Item -Force (Join-Path $Root "LICENSE") (Join-Path $Stage "LICENSE")
    Copy-Item -Force (Join-Path $Here "THIRD_PARTY_NOTICES.md") (Join-Path $Stage "THIRD_PARTY_NOTICES.md")
    if (Test-Path (Join-Path $Root "data\mcbopomofo\LICENSE.txt")) {
        New-Item -ItemType Directory -Force -Path (Join-Path $Stage "data\mcbopomofo") | Out-Null
        Copy-Item -Force (Join-Path $Root "data\mcbopomofo\LICENSE.txt") (Join-Path $Stage "data\mcbopomofo\LICENSE.txt")
    }

    # --- One-click native TSF installer & uninstaller (zero Python/PIME) ---
    $InstallPs1 = @'
# Install 知音 (Zhiyin v1.0) native TSF text service for Windows x64 (zero Python).
# Run via install.bat (double-click) or Administrator PowerShell.
param(
    [string]$InstallDir = "C:\Program Files\Zhiyin"
)
$ErrorActionPreference = "Stop"

$principal = New-Object Security.Principal.WindowsPrincipal([Security.Principal.WindowsIdentity]::GetCurrent())
if (-not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    Start-Process powershell -Verb RunAs -ArgumentList @(
        "-ExecutionPolicy", "Bypass", "-File", "`"$PSCommandPath`"", "-InstallDir", "`"$InstallDir`""
    )
    exit 0
}

$src = Split-Path -Parent $MyInvocation.MyCommand.Path

# Clean up any legacy 0.7.x Python daemon autorun entry or old TSF registration.
Remove-ItemProperty -Path "HKCU:\Software\Microsoft\Windows\CurrentVersion\Run" -Name "ZhiyinEngine" -ErrorAction SilentlyContinue
$oldTsf = Join-Path $InstallDir "bin\zhiyin_tsf.dll"
if (Test-Path $oldTsf) {
    Start-Process -FilePath "regsvr32.exe" -ArgumentList "/u", "/s", "`"$oldTsf`"" -Wait -NoNewWindow
}

Write-Output "== 安裝原生知音檔案至 $InstallDir"
New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
foreach ($legacy in @("python", "engine")) {
    $lp = Join-Path $InstallDir $legacy
    if (Test-Path $lp) { Remove-Item -Recurse -Force $lp }
}
foreach ($sub in @("bin", "data", "packs")) {
    $dst = Join-Path $InstallDir $sub
    if (Test-Path $dst) { Remove-Item -Recurse -Force $dst }
    Copy-Item -Recurse -Force (Join-Path $src $sub) $dst
}
foreach ($f in @("BUNDLED", "LICENSE", "THIRD_PARTY_NOTICES.md", "uninstall.ps1", "uninstall.bat")) {
    Copy-Item -Force (Join-Path $src $f) (Join-Path $InstallDir $f)
}

Write-Output "== 註冊原生 Windows TSF 輸入法服務 (zhiyin_tsf.dll)"
$tsfDll = Join-Path $InstallDir "bin\zhiyin_tsf.dll"
$proc = Start-Process -FilePath "regsvr32.exe" -ArgumentList "/s", "`"$tsfDll`"" -Wait -PassThru -NoNewWindow
if ($proc.ExitCode -ne 0) {
    throw "regsvr32 failed for $tsfDll (exit code $($proc.ExitCode))"
}

Write-Output ""
Write-Output "安裝完成！（純原生 TSF 零 Python 版本，無需 PIME 或背景服務）"
Write-Output "請到 Windows 語言設定 → 中文(繁體，台灣) → 鍵盤加入「知音 (Zhiyin)」。"
Write-Output "如需移除：執行 $InstallDir\uninstall.bat。"
Read-Host "按 Enter 結束"
'@
    Set-Content -Path (Join-Path $Stage "install.ps1") -Value $InstallPs1 -Encoding utf8BOM

    $UninstallPs1 = @'
# Uninstall 知音 (Zhiyin v1.0) native TSF text service for Windows.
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

$tsfDll = Join-Path $InstallDir "bin\zhiyin_tsf.dll"
if (Test-Path $tsfDll) {
    Start-Process -FilePath "regsvr32.exe" -ArgumentList "/u", "/s", "`"$tsfDll`"" -Wait -NoNewWindow
    Write-Output "已取消註冊 TSF 服務：$tsfDll"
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

    # --- Privacy & Zero-Python Checks --------------------------------------
    $BadFiles = Get-ChildItem -Path (Join-Path $Stage "data") -Recurse -File | Where-Object {
        $_.Name -like "model*.json" -or $_.Name -like "ime_log*.jsonl" -or $_.Name -eq "messages.jsonl"
    }
    if ($BadFiles) {
        throw "Personal files found inside bundle: $($BadFiles.FullName -join ', ')"
    }

    $PythonFiles = Get-ChildItem -Path $Stage -Recurse -File | Where-Object {
        $_.Extension -in @(".py", ".pyc", ".pyo") -or $_.Name -like "python*.exe" -or $_.Name -like "python*.dll"
    }
    if ($PythonFiles) {
        throw "Python runtime files must NOT be bundled in v1.0: $($PythonFiles.FullName -join ', ')"
    }

    # --- Zip Archive -------------------------------------------------------
    Compress-Archive -Path $Stage -DestinationPath $ZipPath -CompressionLevel Optimal
    $ZipHash = (Get-FileHash -Algorithm SHA256 -Path $ZipPath).Hash.ToLowerInvariant()
    Set-Content -Path "$ZipPath.sha256" -Value "$ZipHash  $(Split-Path -Leaf $ZipPath)" -Encoding ASCII
    Write-Output "built $ZipPath (zero Python, SHA-256: $ZipHash)"
} finally {
    if (Test-Path $Work) { Remove-Item -Recurse -Force $Work }
}
