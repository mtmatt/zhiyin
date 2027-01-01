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
#                               lexicon fallback files), GGUF, ZYPLE001, ZYTOK001, v03 ranker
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

function Test-FileMagic {
    param(
        [Parameter(Mandatory=$true)][string]$Path,
        [Parameter(Mandatory=$true)][string]$Expected
    )
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
        throw "Expected file missing: $Path"
    }
    $bytes = New-Object byte[] $Expected.Length
    $fs = [System.IO.File]::OpenRead($Path)
    try {
        $n = $fs.Read($bytes, 0, $bytes.Length)
    } finally {
        $fs.Dispose()
    }
    $actual = if ($n -gt 0) { [System.Text.Encoding]::ASCII.GetString($bytes, 0, $n) } else { "" }
    if ($actual -ne $Expected) {
        throw "${Path}: bad magic header (expected '$Expected', got '$actual')"
    }
}

function Find-FirstFile {
    param([string[]]$Candidates)
    foreach ($p in $Candidates) {
        if ($p -and (Test-Path -LiteralPath $p -PathType Leaf)) {
            return $p
        }
    }
    return $null
}

# --- Validate runtime data & magic headers ---------------------------------
$GgufSrc = if ($env:ZHIYIN_GGUF) { $env:ZHIYIN_GGUF } else { Join-Path $Root "data\models\$GgufName" }
if (-not (Test-Path -LiteralPath $GgufSrc -PathType Leaf)) {
    throw "$GgufSrc is missing: export it with tools/export_zhiyin2_gguf.py"
}
Test-FileMagic -Path $GgufSrc -Expected "GGUF"

$GgufBase = Split-Path -Leaf $GgufSrc
$GgufStem = $GgufBase -replace '\.gguf$', ''
$GgufNoQuant = $GgufStem -replace '-(q8_0|q4_0|q4_k_m|f16|bf16)$', ''

$PleSrc = Find-FirstFile @(
    $env:ZHIYIN_PLE,
    (Join-Path $Root "data\models\$ZypleName"),
    (Join-Path $Root "data\models\$GgufStem.ple_layer0.zyple"),
    (Join-Path $Root "data\models\$GgufStem.zyple"),
    (Join-Path $Root "data\models\$GgufNoQuant.ple_layer0.zyple"),
    (Join-Path $Root "data\models\$GgufNoQuant.zyple"),
    (Join-Path $Root "data\models\ple_layer0.zyple")
)
if (-not $PleSrc) {
    throw "ZYPLE001 PLE sidecar for $GgufBase is missing: export it with tools/export_ple_native.py"
}
Test-FileMagic -Path $PleSrc -Expected "ZYPLE001"

$TokenizerSrc = Find-FirstFile @(
    $env:ZHIYIN_TOKENIZER,
    (Join-Path $Root "data\models\$GgufStem.tokenizer.json"),
    (Join-Path $Root "data\models\$GgufNoQuant.tokenizer.json"),
    (Join-Path $Root "data\models\tokenizer.json"),
    (Join-Path $Root "data\models\zhiyin-2.1-motif-0.1b-mlx-8bit\tokenizer.json"),
    (Join-Path $Root "data\models\zhiyin-2.1-tone-30m-mlx-8bit\tokenizer.json")
)
if (-not $TokenizerSrc) {
    throw "tokenizer.json is required for $GgufBase (set ZHIYIN_TOKENIZER or place data\models\tokenizer.json)"
}

$Native = if ($env:ZHIYIN_NATIVE_MODELS) { $env:ZHIYIN_NATIVE_MODELS } else { Join-Path $Root "build\native_models" }
$NativeStem = $GgufNoQuant -replace '^zhiyin-2\.1-', ''
$TokSrcStem = $TokenizerSrc -replace '\.json$', ''
$TokSrcBase = $TokSrcStem -replace '[-.]tokenizer$', ''
if ($env:ZHIYIN_TOKENIZER_ZYTOK) {
    if (-not (Test-Path -LiteralPath $env:ZHIYIN_TOKENIZER_ZYTOK -PathType Leaf)) {
        throw "ZYTOK001 tokenizer not found at $($env:ZHIYIN_TOKENIZER_ZYTOK)"
    }
    $TokenizerZytokSrc = $env:ZHIYIN_TOKENIZER_ZYTOK
} elseif ($env:ZHIYIN_TOKENIZER) {
    $TokenizerZytokSrc = Find-FirstFile @(
        "$TokSrcStem.zytok",
        "$TokSrcBase.zytok"
    )
} else {
    $TokenizerZytokSrc = Find-FirstFile @(
        "$TokSrcStem.zytok",
        "$TokSrcBase.zytok",
        (Join-Path $Root "data\models\$GgufStem.zytok"),
        (Join-Path $Root "data\models\$GgufStem.tokenizer.zytok"),
        (Join-Path $Root "data\models\$GgufNoQuant.zytok"),
        (Join-Path $Root "data\models\$GgufNoQuant.tokenizer.zytok"),
        (Join-Path $Root "data\models\$GgufNoQuant-tokenizer.zytok"),
        (Join-Path $Root "data\models\tokenizer.zytok"),
        (Join-Path $Native "$NativeStem.zytok"),
        (Join-Path $Native "$NativeStem-tokenizer.zytok"),
        (Join-Path $Native "tokenizer.zytok")
    )
}
if ($TokenizerZytokSrc) {
    Test-FileMagic -Path $TokenizerZytokSrc -Expected "ZYTOK001"
}

if (-not (Test-Path (Join-Path $Root "data\models\v03\a0829_monotone_lgbm.txt"))) {
    throw "data\models\v03\a0829_monotone_lgbm.txt is missing"
}

$LexiconMmap = Find-FirstFile @(
    $env:ZHIYIN_LEXICON_MMAP,
    (Join-Path $Root "data\lexicon.zylx")
)
$HasZylx = $null -ne $LexiconMmap
if ($HasZylx) {
    Test-FileMagic -Path $LexiconMmap -Expected "ZYLX0001"
}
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

$NgramMmap = Find-FirstFile @(
    $env:ZHIYIN_NGRAM_MMAP,
    (Join-Path $Root "data\corpora\ptt\char3.zyng"),
    (Join-Path $Root "data\ngram.zyng")
)
if ($NgramMmap) {
    Test-FileMagic -Path $NgramMmap -Expected "ZYNG0001"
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
        $dstZylx = Join-Path $Stage "data\lexicon.zylx"
        Copy-Item -Force $LexiconMmap $dstZylx
        Test-FileMagic -Path $dstZylx -Expected "ZYLX0001"
    } else {
        foreach ($f in $TextLexiconFiles) {
            $dst = Join-Path $Stage "data\$f"
            New-Item -ItemType Directory -Force -Path (Split-Path -Parent $dst) | Out-Null
            Copy-Item -Force (Join-Path $Root "data\$f") $dst
        }
    }

    if ($NgramMmap) {
        $dstZyng = Join-Path $Stage "data\corpora\ptt\char3.zyng"
        New-Item -ItemType Directory -Force -Path (Split-Path -Parent $dstZyng) | Out-Null
        Copy-Item -Force $NgramMmap $dstZyng
        Test-FileMagic -Path $dstZyng -Expected "ZYNG0001"
    }

    $dstGguf = Join-Path $Stage "data\models\$GgufBase"
    $dstPle = Join-Path $Stage "data\models\$GgufStem.ple_layer0.zyple"
    $dstTok = Join-Path $Stage "data\models\tokenizer.json"
    $dstZytok = Join-Path $Stage "data\models\tokenizer.zytok"
    Copy-Item -Force $GgufSrc $dstGguf
    Copy-Item -Force $PleSrc $dstPle
    Copy-Item -Force $TokenizerSrc $dstTok
    if ($TokenizerZytokSrc) {
        Copy-Item -Force $TokenizerZytokSrc $dstZytok
    } else {
        $ExportScript = Join-Path $Root "tools\export_tokenizer_native.py"
        $PythonCmd = if ($env:PYTHON) { Get-Command $env:PYTHON -ErrorAction SilentlyContinue } else { $null }
        if (-not $PythonCmd) { $PythonCmd = Get-Command python3 -ErrorAction SilentlyContinue }
        if (-not $PythonCmd) { $PythonCmd = Get-Command python -ErrorAction SilentlyContinue }
        if ($PythonCmd -and (Test-Path -LiteralPath $ExportScript -PathType Leaf)) {
            & $PythonCmd.Source $ExportScript --in $TokenizerSrc --out $dstZytok
            if ($LASTEXITCODE -ne 0) { throw "export_tokenizer_native.py failed" }
        }
    }
    Test-FileMagic -Path $dstGguf -Expected "GGUF"
    Test-FileMagic -Path $dstPle -Expected "ZYPLE001"
    if (Test-Path -LiteralPath $dstZytok -PathType Leaf) {
        Test-FileMagic -Path $dstZytok -Expected "ZYTOK001"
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
    [string]$InstallDir = "C:\Program Files\Zhiyin",
    [string]$UserLocalAppData = ""
)
$ErrorActionPreference = "Stop"

# Clean up legacy 0.7.x per-user autorun entry and stop running server.py BEFORE
# UAC elevation so we operate on the interactive user's HKCU and processes.
Remove-ItemProperty -Path "HKCU:\Software\Microsoft\Windows\CurrentVersion\Run" -Name "ZhiyinEngine" -ErrorAction SilentlyContinue
try {
    $legacyProcs = Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object {
        $_.CommandLine -and ($_.CommandLine -match 'server\.py') -and ($_.CommandLine -match 'zhiyin')
    }
    foreach ($p in $legacyProcs) {
        Stop-Process -Id $p.ProcessId -Force -ErrorAction SilentlyContinue
    }
} catch {}

if (-not $UserLocalAppData) {
    $UserLocalAppData = $env:LOCALAPPDATA
}

$principal = New-Object Security.Principal.WindowsPrincipal([Security.Principal.WindowsIdentity]::GetCurrent())
if (-not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    Start-Process powershell -Verb RunAs -ArgumentList @(
        "-ExecutionPolicy", "Bypass",
        "-File", "`"$PSCommandPath`"",
        "-InstallDir", "`"$InstallDir`"",
        "-UserLocalAppData", "`"$UserLocalAppData`""
    )
    exit 0
}

Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
public static class ZhiyinNativeFs {
    public const int MOVEFILE_DELAY_UNTIL_REBOOT = 0x4;
    [DllImport("kernel32.dll", SetLastError = true, CharSet = CharSet.Unicode)]
    public static extern bool MoveFileExW(string lpExistingFileName, string lpNewFileName, int dwFlags);
}
"@ -ErrorAction SilentlyContinue

$script:RebootRecommended = $false

function Schedule-DeleteOnReboot {
    param([string]$Path)
    [void][ZhiyinNativeFs]::MoveFileExW($Path, $null, [ZhiyinNativeFs]::MOVEFILE_DELAY_UNTIL_REBOOT)
    $script:RebootRecommended = $true
}

function Install-FileReplacingLocked {
    param(
        [string]$SourceFile,
        [string]$DestFile
    )
    $parent = Split-Path -Parent $DestFile
    if (-not (Test-Path -LiteralPath $parent)) {
        New-Item -ItemType Directory -Force -Path $parent | Out-Null
    }
    try {
        Copy-Item -Force -LiteralPath $SourceFile -Destination $DestFile
    } catch {
        if (Test-Path -LiteralPath $DestFile) {
            $aside = "$DestFile.old.$([DateTime]::UtcNow.Ticks)"
            Move-Item -Force -LiteralPath $DestFile -Destination $aside
            Schedule-DeleteOnReboot -Path $aside
            Copy-Item -Force -LiteralPath $SourceFile -Destination $DestFile
        } else {
            throw
        }
    }
}

function Remove-TreeOrDefer {
    param([string]$TargetPath)
    if (-not (Test-Path -LiteralPath $TargetPath)) { return }
    try {
        Remove-Item -Recurse -Force -LiteralPath $TargetPath
    } catch {
        if (Test-Path -LiteralPath $TargetPath -PathType Container) {
            Get-ChildItem -LiteralPath $TargetPath -Recurse -File -ErrorAction SilentlyContinue | ForEach-Object {
                try {
                    Remove-Item -Force -LiteralPath $_.FullName
                } catch {
                    $aside = "$($_.FullName).old.$([DateTime]::UtcNow.Ticks)"
                    try {
                        Move-Item -Force -LiteralPath $_.FullName -Destination $aside
                        Schedule-DeleteOnReboot -Path $aside
                    } catch {
                        Schedule-DeleteOnReboot -Path $_.FullName
                    }
                }
            }
        }
    }
}

$src = Split-Path -Parent $MyInvocation.MyCommand.Path

# Also clean HKCU in elevated context in case installer was launched directly as Admin.
Remove-ItemProperty -Path "HKCU:\Software\Microsoft\Windows\CurrentVersion\Run" -Name "ZhiyinEngine" -ErrorAction SilentlyContinue

$oldTsf = Join-Path $InstallDir "bin\zhiyin_tsf.dll"
if (Test-Path -LiteralPath $oldTsf) {
    Start-Process -FilePath "regsvr32.exe" -ArgumentList "/u", "/s", "`"$oldTsf`"" -Wait -NoNewWindow
}

Write-Output "== 安裝原生知音檔案至 $InstallDir"
New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null

# Best-effort cleanup of leftover *.old.* files from earlier upgrades.
Get-ChildItem -LiteralPath $InstallDir -Recurse -File -Filter "*.old.*" -ErrorAction SilentlyContinue | ForEach-Object {
    Remove-Item -Force -LiteralPath $_.FullName -ErrorAction SilentlyContinue
}

foreach ($legacy in @("python", "engine")) {
    Remove-TreeOrDefer -TargetPath (Join-Path $InstallDir $legacy)
}

foreach ($sub in @("bin", "data", "packs")) {
    $srcSub = Join-Path $src $sub
    $dstSub = Join-Path $InstallDir $sub
    New-Item -ItemType Directory -Force -Path $dstSub | Out-Null
    Get-ChildItem -LiteralPath $srcSub -Recurse -File | ForEach-Object {
        $rel = $_.FullName.Substring($srcSub.Length).TrimStart('\')
        Install-FileReplacingLocked -SourceFile $_.FullName -DestFile (Join-Path $dstSub $rel)
    }
}

foreach ($f in @("BUNDLED", "LICENSE", "THIRD_PARTY_NOTICES.md", "uninstall.ps1", "uninstall.bat")) {
    Install-FileReplacingLocked -SourceFile (Join-Path $src $f) -DestFile (Join-Path $InstallDir $f)
}

if ($UserLocalAppData) {
    $userData = Join-Path $UserLocalAppData "Zhiyin"
    if (-not (Test-Path -LiteralPath $userData)) {
        New-Item -ItemType Directory -Force -Path $userData | Out-Null
    }
}

Write-Output "== 註冊原生 Windows TSF 輸入法服務 (zhiyin_tsf.dll)"
$tsfDll = Join-Path $InstallDir "bin\zhiyin_tsf.dll"
$proc = Start-Process -FilePath "regsvr32.exe" -ArgumentList "/s", "`"$tsfDll`"" -Wait -PassThru -NoNewWindow
if ($proc.ExitCode -ne 0) {
    throw "regsvr32 failed for $tsfDll (exit code $($proc.ExitCode))"
}

Write-Output ""
Write-Output "安裝完成！（純原生 TSF 零 Python 版本，無需 PIME 或背景服務）"
if ($script:RebootRecommended) {
    Write-Output "偵測到舊版檔案正在使用中，已排程於下次重新開機後自動清除；建議重新登入或重開機以套用新版 DLL。"
}
Write-Output "請到 Windows 語言設定 → 中文(繁體，台灣) → 鍵盤加入「知音 (Zhiyin)」。"
Write-Output "如需移除：執行 $InstallDir\uninstall.bat。"
Read-Host "按 Enter 結束"
'@
    Set-Content -Path (Join-Path $Stage "install.ps1") -Value $InstallPs1 -Encoding utf8BOM

    $UninstallPs1 = @'
# Uninstall 知音 (Zhiyin v1.0) native TSF text service for Windows.
param(
    [string]$InstallDir = "C:\Program Files\Zhiyin",
    [string]$UserLocalAppData = "",
    [switch]$Purge
)
$ErrorActionPreference = "Stop"

# Clean legacy per-user autorun and stop server.py BEFORE UAC elevation.
Remove-ItemProperty -Path "HKCU:\Software\Microsoft\Windows\CurrentVersion\Run" -Name "ZhiyinEngine" -ErrorAction SilentlyContinue
try {
    $legacyProcs = Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object {
        $_.CommandLine -and ($_.CommandLine -match 'server\.py') -and ($_.CommandLine -match 'zhiyin')
    }
    foreach ($p in $legacyProcs) {
        Stop-Process -Id $p.ProcessId -Force -ErrorAction SilentlyContinue
    }
} catch {}

if (-not $UserLocalAppData) {
    $UserLocalAppData = $env:LOCALAPPDATA
}

$principal = New-Object Security.Principal.WindowsPrincipal([Security.Principal.WindowsIdentity]::GetCurrent())
if (-not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    $argsList = @(
        "-ExecutionPolicy", "Bypass",
        "-File", "`"$PSCommandPath`"",
        "-InstallDir", "`"$InstallDir`"",
        "-UserLocalAppData", "`"$UserLocalAppData`""
    )
    if ($Purge) { $argsList += "-Purge" }
    Start-Process powershell -Verb RunAs -ArgumentList $argsList
    exit 0
}

Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
public static class ZhiyinNativeFs {
    public const int MOVEFILE_DELAY_UNTIL_REBOOT = 0x4;
    [DllImport("kernel32.dll", SetLastError = true, CharSet = CharSet.Unicode)]
    public static extern bool MoveFileExW(string lpExistingFileName, string lpNewFileName, int dwFlags);
}
"@ -ErrorAction SilentlyContinue

Remove-ItemProperty -Path "HKCU:\Software\Microsoft\Windows\CurrentVersion\Run" -Name "ZhiyinEngine" -ErrorAction SilentlyContinue

$tsfDll = Join-Path $InstallDir "bin\zhiyin_tsf.dll"
if (Test-Path -LiteralPath $tsfDll) {
    Start-Process -FilePath "regsvr32.exe" -ArgumentList "/u", "/s", "`"$tsfDll`"" -Wait -NoNewWindow
    Write-Output "已取消註冊 TSF 服務：$tsfDll"
}

$deferred = $false
if (Test-Path -LiteralPath $InstallDir) {
    try {
        Remove-Item -Recurse -Force -LiteralPath $InstallDir
        Write-Output "已移除程式目錄：$InstallDir"
    } catch {
        Get-ChildItem -LiteralPath $InstallDir -Recurse -File -ErrorAction SilentlyContinue | ForEach-Object {
            try {
                Remove-Item -Force -LiteralPath $_.FullName
            } catch {
                $aside = "$($_.FullName).old.$([DateTime]::UtcNow.Ticks)"
                try {
                    Move-Item -Force -LiteralPath $_.FullName -Destination $aside
                    [void][ZhiyinNativeFs]::MoveFileExW($aside, $null, [ZhiyinNativeFs]::MOVEFILE_DELAY_UNTIL_REBOOT)
                } catch {
                    [void][ZhiyinNativeFs]::MoveFileExW($_.FullName, $null, [ZhiyinNativeFs]::MOVEFILE_DELAY_UNTIL_REBOOT)
                }
                $deferred = $true
            }
        }
        [void][ZhiyinNativeFs]::MoveFileExW($InstallDir, $null, [ZhiyinNativeFs]::MOVEFILE_DELAY_UNTIL_REBOOT)
        if ($deferred) {
            Write-Output "部分使用中的檔案已排程於下次重新開機後移除。"
        }
    }
}

$userData = Join-Path $UserLocalAppData "Zhiyin"
if ($Purge -and (Test-Path -LiteralPath $userData)) {
    Remove-Item -Recurse -Force -LiteralPath $userData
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
