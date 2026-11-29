from npu_sr import diagnostics, qnn
from npu_sr.errors import NPUUnavailable


def test_unsupported_os(monkeypatch):
    monkeypatch.setattr(qnn.sys, "platform", "linux")
    assert "Windows 11" in qnn.platform_problem()


def test_wrong_python_architecture(monkeypatch):
    monkeypatch.setattr(qnn.sys, "platform", "win32")
    monkeypatch.setattr(qnn.platform, "machine", lambda: "AMD64")
    assert "ARM64 Python" in qnn.platform_problem()


def test_doctor_does_not_claim_readiness(tiny_model, monkeypatch):
    monkeypatch.setattr(diagnostics, "hardware_info", lambda: {})
    monkeypatch.setattr(diagnostics, "platform_problem", lambda: None)

    def unavailable():
        raise NPUUnavailable("QNN unavailable")

    monkeypatch.setattr(diagnostics, "ensure_qnn", unavailable)
    report = diagnostics.diagnose(tiny_model)
    assert not report["ready"]
    assert report["cpu_backend"] == "available"
    assert "QNN unavailable" in report["errors"]


def test_hardware_info_uses_registry_without_powershell(monkeypatch):
    diagnostics.hardware_info.cache_clear()
    monkeypatch.setattr(diagnostics.sys, "platform", "win32")
    monkeypatch.setattr(
        diagnostics,
        "_hardware_info_registry",
        lambda: {"processor": "Snapdragon Test", "npu_driver": "30.0.219.1000"},
    )

    def forbidden(*_args, **_kwargs):
        raise AssertionError("PowerShell fallback should not run when registry succeeds")

    monkeypatch.setattr(diagnostics.subprocess, "run", forbidden)
    info = diagnostics.hardware_info()
    assert info == {"processor": "Snapdragon Test", "npu_driver": "30.0.219.1000"}
    diagnostics.hardware_info.cache_clear()
