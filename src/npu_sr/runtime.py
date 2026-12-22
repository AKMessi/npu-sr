"""Strict backend selection and per-session execution evidence."""

import json
import logging
import tempfile
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from .errors import NPUUnavailable, SRException
from .model import manifest_spec, validate_model
from .qnn import ensure_qnn, package_version
from .utils import load_ort

ort = load_ort()

log = logging.getLogger(__name__)


def profile_providers(events: list[dict]) -> dict[str, int]:
    """Count executed kernels by provider, ignoring synchronization fence events."""
    counts: dict[str, int] = {}
    for event in events:
        if event.get("cat") == "Node" and event.get("args", {}).get("provider"):
            provider = event["args"]["provider"]
            counts[provider] = counts.get(provider, 0) + 1
    return counts


class Runtime:
    """One reusable static enhancement session with verified accelerator execution."""

    def __init__(
        self,
        path: Path,
        device: str = "auto",
        verbose: bool = False,
        cache_dir: Path | None = None,
        performance_mode: str = "default",
        *,
        override_graph: Path | None = None,
        input_shape: list[int] | None = None,
        output_shape: list[int] | None = None,
        io_dtype: str = "float32",
        out_dtype: str | None = None,
        layout: str = "nchw",
        graph_key: str | None = None,
        precision: str = "fp16",
    ) -> None:
        started = perf_counter()
        self.manifest = validate_model(path)
        self.startup_phases = {"artifact_validation_ms": (perf_counter() - started) * 1000}
        self.cache_dir = cache_dir
        if performance_mode not in {"default", "burst", "sustained_high_performance"}:
            raise SRException(f"Unsupported QNN performance mode: {performance_mode}")
        if io_dtype not in {"float32", "uint8", "uint16"}:
            raise SRException(f"Unsupported runtime io_dtype: {io_dtype}")
        resolved_out_dtype = out_dtype if out_dtype is not None else io_dtype
        if resolved_out_dtype not in {"float32", "uint8", "uint16"}:
            raise SRException(f"Unsupported runtime out_dtype: {resolved_out_dtype}")
        _np_map = {"float32": np.float32, "uint8": np.uint8, "uint16": np.uint16}
        _ort_map = {
            "float32": "tensor(float)",
            "uint8": "tensor(uint8)",
            "uint16": "tensor(uint16)",
        }
        if precision not in {"fp16", "w8a16", "w8a8"}:
            raise SRException(f"Unsupported runtime precision: {precision}")
        self.performance_mode = performance_mode
        self.precision = precision
        self.io_dtype = io_dtype
        self.out_dtype = resolved_out_dtype
        self.np_dtype = _np_map[io_dtype]
        self.out_np_dtype = _np_map[resolved_out_dtype]
        self.ort_tensor_type = _ort_map[io_dtype]
        self.out_ort_tensor_type = _ort_map[resolved_out_dtype]
        self.layout = layout
        self.graph_key = graph_key
        self._graph_path = override_graph if override_graph is not None else path
        self.run_calls = 0
        self._loaded_context = False
        self._iobinding_cache: dict[tuple[int, int], Any] = {}
        self.spec = manifest_spec(self.manifest)
        self.input_shape = list(input_shape) if input_shape is not None else self.spec.input_shape
        self.output_shape = (
            list(output_shape) if output_shape is not None else self.spec.output_shape
        )
        self.path = path
        self.backend = "cpu"
        self.evidence: dict[str, Any] = {}
        self.fallback_reason: str | None = None
        if device not in {"cpu", "npu", "gpu", "auto"}:
            raise SRException(f"Unknown device: {device}")
        if device == "gpu":
            self.session = self._accelerated(self._graph_path, verbose, "gpu")
            self.backend = "gpu"
        elif device != "cpu":
            try:
                self.session = self._npu(self._graph_path, verbose)
                self.backend = "npu"
            except NPUUnavailable as exc:
                if device == "npu":
                    raise
                self.fallback_reason = str(exc)
                log.warning("NPU unavailable — using CPU: %s", exc)
        if self.backend == "cpu":
            options = ort.SessionOptions()
            options.log_severity_level = 0 if verbose else 3
            try:
                session_started = perf_counter()
                self.session = ort.InferenceSession(
                    str(self._graph_path), sess_options=options, providers=["CPUExecutionProvider"]
                )
                self.session.disable_fallback()
                self.startup_phases["session_creation_ms"] = (
                    perf_counter() - session_started
                ) * 1000
            except Exception as exc:
                raise SRException(f"CPU model initialization failed: {exc}") from exc
            self.evidence = {"providers": self.session.get_providers()}
        self._validate_contract()
        self.startup_ms = (perf_counter() - started) * 1000

    @property
    def label(self) -> str:
        return {
            "npu": "Qualcomm QNN / Hexagon NPU",
            "gpu": "ONNX Runtime DirectML / GPU",
            "cpu": "ONNX Runtime CPU",
        }[self.backend]

    def _npu(self, path: Path, verbose: bool) -> ort.InferenceSession:
        try:
            return self._accelerated(path, verbose, "npu")
        except NPUUnavailable:
            if not self._loaded_context:
                raise
            log.warning("Cached QNN context failed validation; recompiling the source model.")
            return self._accelerated(path, verbose, "npu")

    def _accelerated(self, path: Path, verbose: bool, backend: str) -> ort.InferenceSession:
        """Require assignment and a successful proof run on the selected accelerator."""
        options = ort.SessionOptions()
        options.log_severity_level = 0 if verbose else 3
        options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        providers: list[Any] = []
        expected_provider = "QNNExecutionProvider" if backend == "npu" else "DmlExecutionProvider"
        cache = None
        cached = False
        session_path = path
        if backend == "npu":
            catalog_started = perf_counter()
            device = ensure_qnn()
            self.startup_phases["catalog_ms"] = (perf_counter() - catalog_started) * 1000
            quantized_htp = self.spec.quantized or self.precision in {"w8a16", "w8a8"}
            fp16_flag = "0" if quantized_htp else "1"
            options.add_provider_for_devices(
                [device],
                {
                    "backend_type": "htp",
                    "enable_htp_fp16_precision": fp16_flag,
                    "htp_performance_mode": self.performance_mode,
                    "htp_graph_finalization_optimization_mode": "3",
                },
            )
            if self.cache_dir is not None:
                from .cache import ContextCache

                extra_sig: dict[str, Any] = {
                    "htp_opt_mode": "3",
                    "htp_fp16": fp16_flag,
                }
                if self.precision != "fp16":
                    extra_sig["precision"] = self.precision
                if self.graph_key is not None:
                    extra_sig.update(
                        graph_key=self.graph_key,
                        input_shape=self.input_shape,
                        io_dtype=self.io_dtype,
                        layout=self.layout,
                    )
                    if self.out_dtype != self.io_dtype:
                        extra_sig["out_dtype"] = self.out_dtype
                cache = ContextCache(
                    self.cache_dir,
                    self.manifest["sha256"],
                    ort.__version__,
                    package_version(),
                    self.performance_mode,
                    extra_signature=extra_sig,
                )
                cached = cache.valid()
                self._loaded_context = cached
                if cached:
                    session_path = cache.path
                else:
                    options.add_session_config_entry("ep.context_enable", "1")
                    options.add_session_config_entry("ep.context_embed_mode", "1")
                    options.add_session_config_entry(
                        "ep.context_file_path", str(cache.pending.resolve())
                    )
        else:
            if self.spec.quantized:
                raise NPUUnavailable(
                    "INT8 QAT models target Qualcomm Hexagon NPU; use the FP16 model on GPU."
                )
            if "DmlExecutionProvider" not in ort.get_available_providers():
                raise NPUUnavailable(
                    "DirectML GPU provider unavailable; GPU mode cannot fall back."
                )
            devices = [
                ep
                for ep in ort.get_ep_devices()
                if ep.ep_name == expected_provider
                and ep.device.type == ort.OrtHardwareDeviceType.GPU
            ]
            devices = [
                ep
                for ep in devices
                if not any(
                    term in ep.device.metadata.get("Description", "").lower()
                    for term in ("warp", "basic render")
                )
            ]
            if not devices:
                raise NPUUnavailable("No hardware DirectML GPU device is enumerated.")
            gpu = devices[0].device
            adapter = gpu.metadata.get("DxgiAdapterNumber")
            if adapter is None:
                raise NPUUnavailable("DirectML device has no explicit DXGI adapter index.")
            self.gpu_description = gpu.metadata.get("Description", "unknown GPU")
            # DirectML requires sequential execution and no memory pattern optimization.
            options.enable_mem_pattern = False
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            providers = [(expected_provider, {"device_id": adapter})]
        # Profile the actual session once; stop profiling before timed measurements.
        with tempfile.TemporaryDirectory(prefix="npu-sr-proof-") as directory:
            options.enable_profiling = True
            options.profile_file_prefix = str(Path(directory) / "ort")
            session = None
            profile = None
            proved = False
            try:
                session_started = perf_counter()
                session = ort.InferenceSession(
                    str(session_path), sess_options=options, providers=providers
                )
                self.startup_phases["session_creation_ms"] = (
                    perf_counter() - session_started
                ) * 1000
                session.disable_fallback()
                inputs = session.get_inputs()
                outputs = session.get_outputs()
                if (
                    len(inputs) != 1
                    or inputs[0].shape != self.input_shape
                    or inputs[0].type != self.ort_tensor_type
                    or len(outputs) != 1
                    or outputs[0].shape != self.output_shape
                    or getattr(outputs[0], "type", self.out_ort_tensor_type)
                    != self.out_ort_tensor_type
                ):
                    raise NPUUnavailable("The model does not match its fixed registry contract.")
                proof_started = perf_counter()
                proof_fill = (
                    128
                    if self.io_dtype == "uint8"
                    else (32768 if self.io_dtype == "uint16" else 0.5)
                )
                output = session.run(
                    None, {inputs[0].name: np.full(self.input_shape, proof_fill, self.np_dtype)}
                )[0]
                self.startup_phases["proof_inference_ms"] = (perf_counter() - proof_started) * 1000
                if output.shape != tuple(self.output_shape) or (
                    self.out_dtype == "float32" and not np.isfinite(output).all()
                ):
                    raise NPUUnavailable("QNN proof inference returned an invalid output.")
                verification_started = perf_counter()
                profile = Path(session.end_profiling())
                providers = profile_providers(json.loads(profile.read_text(encoding="utf-8")))
                if not providers.get(expected_provider):
                    raise NPUUnavailable(
                        f"ORT profiling contains no executed {expected_provider} kernel."
                    )
                other = {p: n for p, n in providers.items() if p != expected_provider}
                if other:
                    raise NPUUnavailable(
                        f"Strict {backend.upper()} mode rejected partial assignment: {other}"
                    )
                self.evidence = {
                    "device_type": backend.upper(),
                    "cpu_fallback_disabled": True,
                    "executed_kernel_counts": providers,
                    "providers": session.get_providers(),
                }
                if backend == "npu":
                    self.evidence.update(
                        qnn_backend="htp",
                        qnn_package_version=package_version(),
                        precision="int8_qat" if self.spec.quantized else self.precision,
                    )
                    self.evidence["htp_performance_mode_requested"] = self.performance_mode
                    self.evidence["context_cache"] = (
                        "hit" if cached else "miss" if cache else "disabled"
                    )
                else:
                    # Do not serialize LUID/device identifiers from adapter metadata.
                    self.evidence["gpu_description"] = self.gpu_description
                self.startup_phases["profile_verification_ms"] = (
                    perf_counter() - verification_started
                ) * 1000
                if cache and not cached:
                    cache.publish()
                proved = True
                log.info("Execution evidence: %s", self.evidence)
                return session
            except NPUUnavailable:
                raise
            except Exception as exc:
                raise NPUUnavailable(
                    f"Strict {backend.upper()} inference failed: {exc}. "
                    "See docs/troubleshooting.md."
                ) from exc
            finally:
                if session is not None and profile is None:
                    session.end_profiling()
                if cache:
                    if cached and not proved:
                        cache.invalidate()
                    cache.cleanup()

    def _validate_contract(self) -> None:
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        if (
            len(inputs) != 1
            or inputs[0].shape != self.input_shape
            or inputs[0].type != self.ort_tensor_type
            or len(outputs) != 1
            or outputs[0].shape != self.output_shape
            or getattr(outputs[0], "type", self.out_ort_tensor_type) != self.out_ort_tensor_type
        ):
            raise SRException(
                "Incompatible ONNX model: expected fixed registry input/output shapes."
            )
        self.input_name, self.output_name = inputs[0].name, outputs[0].name

    def run(self, tensor: np.ndarray) -> np.ndarray:
        if tensor.shape != tuple(self.input_shape) or tensor.dtype != self.np_dtype:
            raise SRException(f"Expected {self.io_dtype} input with shape {self.input_shape}.")
        try:
            output = self.session.run([self.output_name], {self.input_name: tensor})[0]
        except Exception as exc:
            raise SRException(f"{self.label} inference failed: {exc}") from exc
        if output.shape != tuple(self.output_shape) or (
            self.out_dtype == "float32" and not np.isfinite(output).all()
        ):
            raise SRException("Model returned an invalid tensor.")
        self.run_calls += 1
        return output

    def run_into(self, tensor: np.ndarray, output: np.ndarray) -> None:
        """Zero-allocation inference directly into a caller-owned contiguous output array."""
        if (
            tensor.shape != tuple(self.input_shape)
            or tensor.dtype != self.np_dtype
            or not tensor.flags.c_contiguous
        ):
            raise SRException(
                f"Expected contiguous {self.io_dtype} input with shape {self.input_shape}."
            )
        if (
            output.shape != tuple(self.output_shape)
            or output.dtype != self.out_np_dtype
            or not output.flags.c_contiguous
        ):
            raise SRException(
                f"Expected contiguous {self.out_dtype} output with shape {self.output_shape}."
            )
        try:
            ptr_key = (tensor.ctypes.data, output.ctypes.data)
            io_binding = self._iobinding_cache.get(ptr_key)
            if io_binding is None:
                if len(self._iobinding_cache) >= 32:
                    self._iobinding_cache.clear()
                io_binding = self.session.io_binding()
                io_binding.bind_cpu_input(self.input_name, tensor)
                io_binding.bind_output(
                    self.output_name,
                    "cpu",
                    0,
                    self.out_np_dtype,
                    self.output_shape,
                    output.ctypes.data,
                )
                self._iobinding_cache[ptr_key] = io_binding
            self.session.run_with_iobinding(io_binding)
        except Exception as exc:
            self._iobinding_cache.clear()
            raise SRException(f"{self.label} inference failed: {exc}") from exc
        self.run_calls += 1
