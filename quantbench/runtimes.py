"""Inference backends: ORT-CPU, ORT-OpenVINO-EP, and native OpenVINO.

Every backend exposes the same tiny interface -- ``infer(batch) -> logits`` plus
an optional ``node_assignments()`` for partition analysis -- so the benchmark
and accuracy code never branches on which runtime it's talking to. Backends that
aren't available on the host (e.g. native OpenVINO on a box without the runtime)
raise :class:`BackendUnavailable` at construction time; callers are expected to
skip them rather than fail the whole run.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np


class BackendUnavailable(RuntimeError):
    """Raised when a backend can't be constructed on this host."""


@dataclass(frozen=True)
class InferResult:
    logits: np.ndarray
    wall_ms: float


class Backend(Protocol):
    name: str

    def infer(self, batch_nchw: np.ndarray) -> np.ndarray: ...

    def timed_infer(self, batch_nchw: np.ndarray) -> InferResult: ...


class _TimedMixin:
    name: str

    def infer(self, batch_nchw: np.ndarray) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def timed_infer(self, batch_nchw: np.ndarray) -> InferResult:
        start = time.perf_counter()
        logits = self.infer(batch_nchw)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return InferResult(logits=logits, wall_ms=elapsed_ms)


def _make_ort_session(model_path: Path, providers, provider_options=None):
    import onnxruntime as ort

    available = set(ort.get_available_providers())
    for p in providers:
        if p not in available:
            raise BackendUnavailable(
                f"provider {p} not available; have {sorted(available)}"
            )
    so = ort.SessionOptions()
    so.intra_op_num_threads = 0  # let ORT pick; reported in the run metadata
    kwargs = {"providers": list(providers)}
    if provider_options is not None:
        kwargs["provider_options"] = provider_options
    return ort.InferenceSession(model_path.as_posix(), sess_options=so, **kwargs)


class OrtCpuBackend(_TimedMixin):
    """ONNX Runtime with the default CPU execution provider."""

    name = "ort-cpu"

    def __init__(self, model_path: str | Path):
        self._session = _make_ort_session(
            Path(model_path), ["CPUExecutionProvider"]
        )
        self._input = self._session.get_inputs()[0].name

    def infer(self, batch_nchw: np.ndarray) -> np.ndarray:
        out = self._session.run(None, {self._input: batch_nchw.astype(np.float32)})
        return np.asarray(out[0])


class OrtOpenvinoBackend(_TimedMixin):
    """ONNX Runtime with the Intel OpenVINO Execution Provider."""

    name = "ort-openvino-ep"

    def __init__(self, model_path: str | Path, device_type: str = "CPU"):
        self._session = _make_ort_session(
            Path(model_path),
            ["OpenVINOExecutionProvider", "CPUExecutionProvider"],
            provider_options=[{"device_type": device_type}, {}],
        )
        self._input = self._session.get_inputs()[0].name

    def infer(self, batch_nchw: np.ndarray) -> np.ndarray:
        out = self._session.run(None, {self._input: batch_nchw.astype(np.float32)})
        return np.asarray(out[0])

    def node_assignments(self) -> list[tuple[str, str]]:
        """Best-effort ``(op_type, provider)`` list for partition analysis.

        ORT does not expose per-node EP assignment through a stable public API,
        so the harness derives partition behaviour from the EP profile dump
        instead (see :func:`assignments_from_profile`). This hook is kept so a
        future ORT release that surfaces assignments can slot in here.
        """
        return []


class OpenvinoBackend(_TimedMixin):
    """Native OpenVINO runtime (no ONNX Runtime in the loop)."""

    name = "openvino-native"

    def __init__(self, model_path: str | Path, device: str = "CPU"):
        try:
            from openvino import Core
        except Exception as exc:  # pragma: no cover - import guard
            raise BackendUnavailable(f"openvino not importable: {exc}") from exc

        core = Core()
        if device not in core.available_devices:
            raise BackendUnavailable(
                f"device {device} not available; have {core.available_devices}"
            )
        model = core.read_model(Path(model_path).as_posix())
        self._compiled = core.compile_model(model, device)
        self._out_port = self._compiled.outputs[0]

    def infer(self, batch_nchw: np.ndarray) -> np.ndarray:
        result = self._compiled([batch_nchw.astype(np.float32)])
        return np.asarray(result[self._out_port])


def assignments_from_profile(profile_path: str | Path) -> list[tuple[str, str]]:
    """Parse an ORT profiling JSON into ``(op_type, provider)`` assignments.

    When a session is run with profiling enabled, each kernel event carries the
    node's op type and the execution provider that ran it. We pull those out so
    :mod:`quantbench.partition` can report where the OpenVINO EP fell back to
    CPU. Events without an op-type/provider pair (memcpy, fences, etc.) are
    skipped.
    """
    import json

    path = Path(profile_path)
    raw = json.loads(path.read_text())
    events = raw if isinstance(raw, list) else raw.get("traceEvents", [])
    assignments: list[tuple[str, str]] = []
    for ev in events:
        args = ev.get("args") or {}
        op_type = args.get("op_name") or args.get("op_type")
        provider = args.get("provider") or args.get("execution_provider")
        if op_type and provider and ev.get("cat") in (None, "Node", "Kernel"):
            assignments.append((op_type, provider))
    return assignments
