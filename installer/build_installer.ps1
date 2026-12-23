# Build npu-sr-setup.exe (native Windows .NET Framework 4.x GUI & silent installer)
# Requires zero external tools; uses Windows built-in csc.exe (ARM64 or x64).

param(
    [string]$OutDir = ""
)

$ErrorActionPreference = "Stop"
$InstallerDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = Split-Path -Parent $InstallerDir
if (-not $OutDir) {
    $OutDir = Join-Path $RepoRoot "release-assets"
}
New-Item -ItemType Directory -Path $OutDir -Force | Out-Null

$csPath = Join-Path $InstallerDir "NpuSrSetup.cs"
$psPath = Join-Path $InstallerDir "install.ps1"
$outExe = Join-Path $OutDir "npu-sr-setup.exe"

$cscCandidates = @(
    "$env:WINDIR\Microsoft.NET\FrameworkArm64\v4.0.30319\csc.exe",
    "$env:WINDIR\Microsoft.NET\Framework64\v4.0.30319\csc.exe",
    "$env:WINDIR\Microsoft.NET\Framework\v4.0.30319\csc.exe"
)
$csc = $cscCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $csc) {
    throw "Windows .NET Framework 4.x csc.exe not found."
}

Write-Host "Building $outExe with $csc..."
& $csc `
    /nologo `
    /target:winexe `
    /platform:anycpu `
    /optimize+ `
    /out:$outExe `
    /resource:$psPath,install.ps1 `
    /r:System.dll `
    /r:System.Drawing.dll `
    /r:System.Windows.Forms.dll `
    $csPath

if ($LASTEXITCODE -ne 0 -or -not (Test-Path $outExe)) {
    throw "csc.exe build failed with exit code $LASTEXITCODE."
}

$sha = [System.Security.Cryptography.SHA256]::Create()
try {
    $stream = [System.IO.File]::OpenRead($outExe)
    try {
        $hashBytes = $sha.ComputeHash($stream)
    } finally {
        $stream.Dispose()
    }
} finally {
    $sha.Dispose()
}
$hash = ([System.BitConverter]::ToString($hashBytes) -replace "-", "").ToLowerInvariant()
$size = (Get-Item $outExe).Length
"$hash  npu-sr-setup.exe" | Set-Content -Path "$outExe.sha256" -Encoding ascii
Write-Host "Built: $outExe ($size bytes)"
Write-Host "SHA256: $hash"
