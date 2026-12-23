"""Tests for the Windows 1-click installer sources and build pipeline."""

from __future__ import annotations

import hashlib
import re
import subprocess
import sys
from pathlib import Path

import pytest

from npu_sr import __version__

ROOT = Path(__file__).resolve().parents[1]
INSTALLER_DIR = ROOT / "installer"


def test_installer_sources_present_and_consistent() -> None:
    install_ps1 = (INSTALLER_DIR / "install.ps1").read_text(encoding="utf-8")
    setup_cs = (INSTALLER_DIR / "NpuSrSetup.cs").read_text(encoding="utf-8")
    build_ps1 = (INSTALLER_DIR / "build_installer.ps1").read_text(encoding="utf-8")

    # Ensure version in C# assembly metadata stays synced with package version.
    match = re.search(r'AssemblyVersion\("(\d+\.\d+\.\d+)\.\d+"\)', setup_cs)
    assert match is not None
    assert match.group(1) == __version__

    # Ensure true ARM64 host detection (immune to Windows PowerShell 5.1 ARM64EC/x64 emulation).
    assert "IsWow64Process2" in install_ps1
    assert "0xAA64" in install_ps1
    assert "IsWow64Process2" in setup_cs
    assert "0xAA64" in setup_cs

    # Ensure isolated uv Python install never touches system Python or ~/.local/bin.
    assert 'UV_PYTHON_PREFERENCE = "only-managed"' in install_ps1
    assert "--no-bin" in install_ps1
    assert "UV_PYTHON_BIN_DIR" in install_ps1
    assert "SkipPath" in install_ps1
    assert "SkipRegister" in install_ps1
    assert "Invoke-Uninstall" in install_ps1

    # Ensure build script targets built-in csc.exe and embeds install.ps1.
    assert "csc.exe" in build_ps1
    assert "/resource:$psPath,install.ps1" in build_ps1
    assert "npu-sr-setup.exe" in build_ps1


@pytest.mark.skipif(sys.platform != "win32", reason="Windows .NET csc.exe installer build test")
def test_windows_installer_parses_and_builds(tmp_path: Path) -> None:
    install_ps1 = INSTALLER_DIR / "install.ps1"
    build_ps1 = INSTALLER_DIR / "build_installer.ps1"

    # Validate PowerShell syntax using the official PowerShell AST parser.
    parse_cmd = (
        "$errors = $null; "
        f"[System.Management.Automation.Language.Parser]::ParseFile('{install_ps1}', "
        "[ref]$null, [ref]$errors) | Out-Null; "
        "if ($errors.Count -gt 0) { $errors | ForEach-Object { Write-Error $_.Message }; exit 1 }"
    )
    parsed = subprocess.run(
        ["powershell", "-NoProfile", "-Command", parse_cmd],
        capture_output=True,
        text=True,
        check=False,
    )
    assert parsed.returncode == 0, parsed.stderr + parsed.stdout

    # Compile npu-sr-setup.exe into tmp_path and verify PE header, SHA256, and --help.
    built = subprocess.run(
        [
            "powershell",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(build_ps1),
            "-OutDir",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert built.returncode == 0, built.stderr + built.stdout

    exe = tmp_path / "npu-sr-setup.exe"
    sha_file = tmp_path / "npu-sr-setup.exe.sha256"
    assert exe.is_file()
    assert sha_file.is_file()

    raw = exe.read_bytes()
    assert raw[:2] == b"MZ"
    assert 10_000 < len(raw) < 500_000  # Pure MIT bootstrapper; no bundled runtime binaries.

    expected_sha = hashlib.sha256(raw).hexdigest().lower()
    assert sha_file.read_text(encoding="ascii").strip() == f"{expected_sha}  npu-sr-setup.exe"

    help_proc = subprocess.run([str(exe), "--help"], capture_output=True, text=True, check=False)
    assert help_proc.returncode == 0
    assert "npu-sr-setup.exe" in help_proc.stdout
    assert "--uninstall" in help_proc.stdout
