# NPU-SR 1-Click Windows Installer (No Python or Git required)
# Usage (1-liner):
#   irm https://raw.githubusercontent.com/AKMessi/npu-sr/main/installer/install.ps1 | iex
#
# Usage (advanced / scripted):
#   powershell -NoProfile -ExecutionPolicy Bypass -File install.ps1 [-Version latest] [-InstallDir ...] [-Uninstall]

param(
    [string]$InstallDir = (Join-Path $env:LOCALAPPDATA "npu-sr\app"),
    [string]$Version = "latest",
    [string]$WheelPath = "",
    [string]$SetupExeSource = "",
    [switch]$SkipFfmpeg,
    [switch]$SkipSetup,
    [switch]$SkipAppRuntime,
    [switch]$SkipPath,
    [switch]$SkipRegister,
    [switch]$Uninstall,
    [switch]$PurgeCache
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$Repo = "AKMessi/npu-sr"
$UninstallRegPath = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\NPU-SR"

function Write-Step([string]$Msg) {
    Write-Host "==> $Msg"
}

function Get-NativeArch {
    # Windows PowerShell 5.1 on Windows 11 ARM64 runs as ARM64EC/x64, so
    # $env:PROCESSOR_ARCHITECTURE and RuntimeInformation.OSArchitecture can
    # report AMD64/X64 on Snapdragon laptops. IsWow64Process2 and HKLM report
    # the true physical host architecture regardless of caller emulation.
    try {
        Add-Type -Namespace NpuSrArch -Name Kernel32 -MemberDefinition @"
[System.Runtime.InteropServices.DllImport("kernel32.dll", SetLastError = true)]
public static extern bool IsWow64Process2(System.IntPtr hProcess, out ushort pProcessMachine, out ushort pNativeMachine);
"@ -ErrorAction SilentlyContinue
        $procM = [uint16]0
        $natM = [uint16]0
        $procHandle = [System.Diagnostics.Process]::GetCurrentProcess().Handle
        if ([NpuSrArch.Kernel32]::IsWow64Process2($procHandle, [ref]$procM, [ref]$natM)) {
            if ($natM -eq 0xAA64) { return "arm64" }
            if ($natM -eq 0x8664) { return "x64" }
        }
    } catch {}
    try {
        $regArch = (Get-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\Session Manager\Environment" -Name "PROCESSOR_ARCHITECTURE" -ErrorAction Stop).PROCESSOR_ARCHITECTURE
        if ($regArch -match "arm64") { return "arm64" }
        if ($regArch -match "amd64|x64") { return "x64" }
    } catch {}
    $pa = ($env:PROCESSOR_ARCHITEW6432, $env:PROCESSOR_ARCHITECTURE | Where-Object { $_ } | Select-Object -First 1).ToLowerInvariant()
    if ($pa -match "arm64") { return "arm64" }
    return "x64"
}

function Broadcast-EnvironmentChange {
    try {
        Add-Type -Namespace NpuSrEnv -Name NativeMethods -MemberDefinition @"
[System.Runtime.InteropServices.DllImport("user32.dll", SetLastError = true, CharSet = System.Runtime.InteropServices.CharSet.Auto)]
public static extern System.IntPtr SendMessageTimeout(
    System.IntPtr hWnd, uint Msg, System.UIntPtr wParam, string lParam,
    uint fuFlags, uint uTimeout, out System.UIntPtr lpdwResult);
"@ -ErrorAction SilentlyContinue
        $result = [UIntPtr]::Zero
        [NpuSrEnv.NativeMethods]::SendMessageTimeout(
            [IntPtr]0xffff, 0x001A, [UIntPtr]::Zero, "Environment", 2, 3000, [ref]$result
        ) | Out-Null
    } catch {}
}

function Update-UserPath([string]$TargetBin, [bool]$Remove) {
    $current = [Environment]::GetEnvironmentVariable("Path", "User")
    if (-not $current) { $current = "" }
    $normTarget = $TargetBin.TrimEnd('\').ToLowerInvariant()
    $entries = New-Object System.Collections.Generic.List[string]
    $found = $false
    foreach ($part in ($current -split ';')) {
        $trimmed = $part.Trim()
        if (-not $trimmed) { continue }
        if ($trimmed.TrimEnd('\').ToLowerInvariant() -eq $normTarget) {
            $found = $true
            if (-not $Remove) { $entries.Add($TargetBin) }
        } else {
            $entries.Add($trimmed)
        }
    }
    if (-not $Remove -and -not $found) {
        $entries.Add($TargetBin)
    }
    $newPath = ($entries.ToArray() -join ';')
    if ($newPath -ne $current) {
        [Environment]::SetEnvironmentVariable("Path", $newPath, "User")
        Broadcast-EnvironmentChange
    }
    if (-not $Remove) {
        $procParts = ($env:Path -split ';') | ForEach-Object { $_.Trim().TrimEnd('\').ToLowerInvariant() }
        if ($procParts -notcontains $normTarget) {
            $env:Path = "$TargetBin;$env:Path"
        }
    }
}

function Invoke-Uninstall {
    Write-Step "Uninstalling NPU-SR from $InstallDir..."
    $binDir = Join-Path $InstallDir "bin"
    if (-not $SkipPath) {
        Update-UserPath -TargetBin $binDir -Remove $true
    }
    if (-not $SkipRegister -and (Test-Path $UninstallRegPath)) {
        Remove-Item -Path $UninstallRegPath -Force -ErrorAction SilentlyContinue
    }
    if (Test-Path $InstallDir) {
        try {
            Remove-Item -Path $InstallDir -Recurse -Force -ErrorAction Stop
        } catch {
            # If npu-sr-setup.exe is running from inside InstallDir, schedule post-exit cleanup.
            Write-Host "Scheduling final directory cleanup after installer exits..."
            $cmd = "/c ping 127.0.0.1 -n 3 >nul & rmdir /s /q `"$InstallDir`""
            Start-Process -FilePath "cmd.exe" -ArgumentList $cmd -WindowStyle Hidden
        }
    }
    if ($PurgeCache) {
        $cacheRoot = Join-Path $env:LOCALAPPDATA "npu-sr"
        if (Test-Path $cacheRoot) {
            Remove-Item -Path $cacheRoot -Recurse -Force -ErrorAction SilentlyContinue
        }
    }
    Write-Host ""
    Write-Host "NPU-SR has been uninstalled cleanly."
    if (-not $PurgeCache) {
        Write-Host "Cached models and QNN contexts under $env:LOCALAPPDATA\npu-sr were preserved."
    }
    exit 0
}

if ($Uninstall) {
    Invoke-Uninstall
}

$arch = Get-NativeArch
$archUpper = $arch.ToUpperInvariant()
$binDir = Join-Path $InstallDir "bin"
$uvDir = Join-Path $InstallDir "uv"
$pyDir = Join-Path $InstallDir "python"
$venvDir = Join-Path $InstallDir "venv"
$uvCacheDir = Join-Path $InstallDir "uv-cache"

Write-Host "========================================================================"
Write-Host " NPU-SR Windows Installer ($archUpper)"
Write-Host " Install directory: $InstallDir"
Write-Host "========================================================================"
Write-Host ""

New-Item -ItemType Directory -Path $InstallDir -Force | Out-Null
New-Item -ItemType Directory -Path $binDir -Force | Out-Null

# 1. Check Windows App Runtime 2.x (required by Windows ML / QNN on Snapdragon X)
if (-not $SkipAppRuntime) {
    Write-Step "[1/6] Checking Microsoft Windows App Runtime 2.x ($archUpper)..."
    $hasRuntime = $false
    try {
        $pkgs = Get-AppxPackage -Name "Microsoft.WindowsAppRuntime.2*" -ErrorAction SilentlyContinue |
            Sort-Object { try { [version]$_.Version } catch { [version]"0.0.0.0" } } -Descending
        foreach ($p in $pkgs) {
            $pArch = $p.Architecture.ToString().ToLowerInvariant()
            if ($pArch -eq $arch -and [version]$p.Version -ge [version]"2.3.0.0") {
                $hasRuntime = $true
                Write-Host "  Found $($p.Name) v$($p.Version) ($pArch) - OK"
                break
            }
        }
    } catch {}
    if (-not $hasRuntime) {
        $rtUrl = "https://aka.ms/windowsappsdk/2.5/2.5.1/windowsappruntimeinstall-$arch.exe"
        $rtExe = Join-Path $env:TEMP "npu-sr-windowsappruntime-$arch.exe"
        Write-Host "  Windows App Runtime 2.x not found. Downloading official Microsoft installer..."
        try {
            Invoke-WebRequest -Uri $rtUrl -OutFile $rtExe -UseBasicParsing
            Write-Host "  Running Windows App Runtime 2.5.1 installer..."
            $proc = Start-Process -FilePath $rtExe -ArgumentList "--quiet" -Wait -PassThru
            if ($proc.ExitCode -ne 0) {
                Write-Host "  [WARN] Windows App Runtime installer exited with code $($proc.ExitCode)."
                Write-Host "  You can install it manually from: https://learn.microsoft.com/en-us/windows/apps/windows-app-sdk/downloads"
            } else {
                Write-Host "  Windows App Runtime installed successfully."
            }
        } catch {
            Write-Host "  [WARN] Could not auto-install Windows App Runtime: $($_.Exception.Message)"
            Write-Host "  Install manually from: https://learn.microsoft.com/en-us/windows/apps/windows-app-sdk/downloads"
        } finally {
            Remove-Item -Path $rtExe -Force -ErrorAction SilentlyContinue
        }
    }
} else {
    Write-Step "[1/6] Skipping Windows App Runtime check (-SkipAppRuntime)."
}

# 2. Acquire standalone native uv (zero Python required)
Write-Step "[2/6] Acquiring standalone native uv package manager ($archUpper)..."
$uvExe = Join-Path $uvDir "uv.exe"
if (-not (Test-Path $uvExe)) {
    $uvTriple = if ($arch -eq "arm64") { "aarch64-pc-windows-msvc" } else { "x86_64-pc-windows-msvc" }
    $uvUrl = "https://github.com/astral-sh/uv/releases/latest/download/uv-$uvTriple.zip"
    $uvZip = Join-Path $env:TEMP "npu-sr-uv-$uvTriple.zip"
    try {
        Invoke-WebRequest -Uri $uvUrl -OutFile $uvZip -UseBasicParsing
        if (Test-Path $uvDir) { Remove-Item -Path $uvDir -Recurse -Force -ErrorAction SilentlyContinue }
        New-Item -ItemType Directory -Path $uvDir -Force | Out-Null
        Add-Type -AssemblyName System.IO.Compression.FileSystem
        [System.IO.Compression.ZipFile]::ExtractToDirectory($uvZip, $uvDir)
        if (-not (Test-Path $uvExe)) {
            $foundUv = Get-ChildItem -Path $uvDir -Filter "uv.exe" -Recurse | Select-Object -First 1
            if ($foundUv) {
                Copy-Item -Path $foundUv.FullName -Destination $uvExe -Force
            }
        }
    } finally {
        Remove-Item -Path $uvZip -Force -ErrorAction SilentlyContinue
    }
}
if (-not (Test-Path $uvExe)) {
    throw "Failed to acquire standalone uv.exe."
}
Write-Host "  Using: $uvExe"

# 3. Install isolated native Python 3.12 (never touches system Python)
Write-Step "[3/6] Installing isolated native Python 3.12 ($archUpper)..."
$env:UV_PYTHON_INSTALL_DIR = $pyDir
$env:UV_PYTHON_BIN_DIR = (Join-Path $pyDir "bin")
$env:UV_CACHE_DIR = $uvCacheDir
$env:UV_PYTHON_PREFERENCE = "only-managed"
$env:UV_NO_PROGRESS = "1"

$pyTarget = if ($arch -eq "arm64") { "cpython-3.12-windows-aarch64-none" } else { "cpython-3.12-windows-x86_64-none" }
& $uvExe python install --no-bin $pyTarget
if ($LASTEXITCODE -ne 0) {
    throw "uv python install failed with exit code $LASTEXITCODE."
}
& $uvExe venv --python $pyTarget --clear $venvDir
if ($LASTEXITCODE -ne 0) {
    throw "uv venv creation failed with exit code $LASTEXITCODE."
}
$venvPython = Join-Path $venvDir "Scripts\python.exe"
if (-not (Test-Path $venvPython)) {
    throw "Isolated Python executable missing at $venvPython."
}

# 4. Resolve and install npu-sr release wheel
Write-Step "[4/6] Installing npu-sr ($Version) and official Windows ML / ONNX Runtime dependencies..."
$tempWheel = ""
$targetWheel = $WheelPath
$releaseTag = $Version
if (-not $targetWheel) {
    $apiUrl = if ($Version -eq "latest") {
        "https://api.github.com/repos/$Repo/releases/latest"
    } else {
        "https://api.github.com/repos/$Repo/releases/tags/$Version"
    }
    $headers = @{ "User-Agent" = "npu-sr-installer"; "Accept" = "application/vnd.github+json" }
    $release = Invoke-RestMethod -Uri $apiUrl -Headers $headers -UseBasicParsing
    $releaseTag = $release.tag_name
    $whlAsset = $release.assets | Where-Object { $_.name -like "npu_sr-*.whl" } | Select-Object -First 1
    if (-not $whlAsset) {
        throw "No npu_sr-*.whl asset found in GitHub release $releaseTag."
    }
    $tempWheel = Join-Path $env:TEMP $whlAsset.name
    Write-Host "  Downloading $($whlAsset.name) from release $releaseTag..."
    Invoke-WebRequest -Uri $whlAsset.browser_download_url -OutFile $tempWheel -UseBasicParsing
    $targetWheel = $tempWheel
} else {
    if (-not (Test-Path $targetWheel)) {
        throw "Local wheel not found: $targetWheel"
    }
    Write-Host "  Installing local wheel: $targetWheel"
}

try {
    & $uvExe pip install --python $venvPython --upgrade $targetWheel
    if ($LASTEXITCODE -ne 0) {
        throw "Package installation failed with exit code $LASTEXITCODE."
    }
} finally {
    if ($tempWheel) {
        Remove-Item -Path $tempWheel -Force -ErrorAction SilentlyContinue
    }
}

# Expose ONLY npu-sr.exe in bin\ so python.exe / pip.exe never shadow user tools.
$venvCli = Join-Path $venvDir "Scripts\npu-sr.exe"
if (-not (Test-Path $venvCli)) {
    throw "npu-sr.exe entry point not found after installation."
}
$installedCli = Join-Path $binDir "npu-sr.exe"
Copy-Item -Path $venvCli -Destination $installedCli -Force
$installedVersion = (& $installedCli --version 2>$null | Out-String).Trim()
if (-not $installedVersion) { $installedVersion = $releaseTag }
Write-Host "  Installed npu-sr $installedVersion at $installedCli"

# 5. Update User PATH and Windows Apps & Features registration
Write-Step "[5/6] Configuring PATH and Windows Uninstall registration..."
if (-not $SkipPath) {
    Update-UserPath -TargetBin $binDir -Remove $false
    Write-Host "  Added $binDir to your User PATH."
} else {
    Write-Host "  Skipped User PATH update (-SkipPath)."
}

# Save a local copy of the installer/script for clean Add/Remove Programs uninstall.
$savedScript = Join-Path $InstallDir "install.ps1"
if ($PSCommandPath -and (Test-Path $PSCommandPath)) {
    if ($PSCommandPath.ToLowerInvariant() -ne $savedScript.ToLowerInvariant()) {
        Copy-Item -Path $PSCommandPath -Destination $savedScript -Force
    }
} elseif ($MyInvocation.MyCommand.ScriptBlock) {
    $MyInvocation.MyCommand.ScriptBlock.ToString() | Set-Content -Path $savedScript -Encoding UTF8
}
$savedExe = Join-Path $InstallDir "npu-sr-setup.exe"
if ($SetupExeSource -and (Test-Path $SetupExeSource)) {
    if ($SetupExeSource.ToLowerInvariant() -ne $savedExe.ToLowerInvariant()) {
        Copy-Item -Path $SetupExeSource -Destination $savedExe -Force
    }
}

if (-not $SkipRegister) {
    New-Item -Path $UninstallRegPath -Force | Out-Null
    $uninstallCmd = if (Test-Path $savedExe) {
        "`"$savedExe`" --uninstall --install-dir `"$InstallDir`""
    } elseif (Test-Path $savedScript) {
        "powershell.exe -NoProfile -ExecutionPolicy Bypass -File `"$savedScript`" -Uninstall -InstallDir `"$InstallDir`""
    } else {
        "powershell.exe -NoProfile -ExecutionPolicy Bypass -Command `"& ([scriptblock]::Create((irm https://raw.githubusercontent.com/$Repo/main/installer/install.ps1))) -Uninstall -InstallDir '$InstallDir'`""
    }
    $quietUninstallCmd = if (Test-Path $savedExe) {
        "`"$savedExe`" --uninstall /S --install-dir `"$InstallDir`""
    } else {
        $uninstallCmd
    }
    Set-ItemProperty -Path $UninstallRegPath -Name "DisplayName" -Value "NPU-SR (Qualcomm Hexagon NPU Video & Image Super-Resolution)"
    Set-ItemProperty -Path $UninstallRegPath -Name "DisplayVersion" -Value $installedVersion
    Set-ItemProperty -Path $UninstallRegPath -Name "Publisher" -Value "AKMessi / NPU-SR Contributors"
    Set-ItemProperty -Path $UninstallRegPath -Name "URLInfoAbout" -Value "https://github.com/$Repo"
    Set-ItemProperty -Path $UninstallRegPath -Name "InstallLocation" -Value $InstallDir
    Set-ItemProperty -Path $UninstallRegPath -Name "UninstallString" -Value $uninstallCmd
    Set-ItemProperty -Path $UninstallRegPath -Name "QuietUninstallString" -Value $quietUninstallCmd
    Set-ItemProperty -Path $UninstallRegPath -Name "NoModify" -Type DWord -Value 1
    Set-ItemProperty -Path $UninstallRegPath -Name "NoRepair" -Type DWord -Value 1
    Write-Host "  Registered NPU-SR $installedVersion in Windows Installed Apps."
}

# 6. Acquire pinned native FFmpeg and prove hardware capabilities
if (-not $SkipSetup) {
    Write-Step "[6/6] Running npu-sr setup (acquiring starter models, FFmpeg, and proving hardware)..."
    $setupArgs = @("setup")
    if (-not $SkipFfmpeg) {
        $setupArgs += "--download-ffmpeg"
    }
    if ($arch -ne "arm64") {
        $setupArgs += @("--device", "cpu")
    }
    & $installedCli @setupArgs
    if ($LASTEXITCODE -ne 0) {
        Write-Host ""
        Write-Host "[WARN] npu-sr setup reported incomplete hardware readiness (exit code $LASTEXITCODE)."
        Write-Host "       npu-sr $installedVersion IS installed. Run 'npu-sr doctor' in a new terminal for details."
    }
} else {
    Write-Step "[6/6] Skipping initial model/FFmpeg setup (-SkipSetup)."
}

# Clean up uv download cache to keep disk footprint lean
Remove-Item -Path $uvCacheDir -Recurse -Force -ErrorAction SilentlyContinue

Write-Host ""
Write-Host "========================================================================"
Write-Host " NPU-SR $installedVersion installed successfully!"
Write-Host " Open a NEW PowerShell or Terminal window and run:"
Write-Host "   npu-sr doctor"
Write-Host "   npu-sr video input.mp4 -o enhanced.mp4"
Write-Host "========================================================================"
