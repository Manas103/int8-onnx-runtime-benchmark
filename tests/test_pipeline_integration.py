"""End-to-end-ish integration tests for the ONNX/quantization/runtime path.

These exercise the real export -> quantize -> infer flow on a tiny model and a
handful of samples. They're slow relative to the unit tests but they're the only
thing that catches a broken ONNX export or a quantizer that produces a model the
runtimes can't load, so they run by default when the deps are present.

To keep them fast we use ResNet-18's lighter sibling via a small input size; the
numerical-tolerance check confirms the ONNX FP32 graph matches eager torch, and
the quantized-vs-FP32 check confirms INT8 stays within a sane envelope.
"""

import numpy as np
import pytest

from conftest import ort_has_provider, requires_onnx, requires_openvino, requires_torch

from quantbench import data, models, quantize, runtimes
from quantbench.partition import diff_quantized_ops

MODEL = "mobilenet_v2"


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    out = tmp_path_factory.mktemp("onnx")
    fp32 = out / "m_fp32.onnx"
    path, spec = models.export_onnx(MODEL, fp32, input_size=224)
    return {"dir": out, "fp32": path, "spec": spec}


@pytest.fixture(scope="module")
def quantized(exported):
    calib = data.synthetic_dataset(16, image_size=224, seed=3)
    int8 = exported["dir"] / "m_int8.onnx"
    quantize.quantize_int8_static(
        exported["fp32"], int8, exported["spec"].input_name, calib
    )
    return int8


@requires_torch
@requires_onnx
def test_onnx_export_matches_eager_torch(exported):
    batch = np.stack(
        [s.image for s in data.synthetic_dataset(2, image_size=224, seed=9)],
        axis=0,
    ).astype(np.float32)
    backend = runtimes.OrtCpuBackend(exported["fp32"])
    onnx_logits = backend.infer(batch)
    torch_logits = models.torch_reference_logits(MODEL, batch)
    assert onnx_logits.shape == torch_logits.shape == (2, 1000)
    # Export should reproduce eager outputs to a tight tolerance.
    assert np.allclose(onnx_logits, torch_logits, atol=1e-3, rtol=1e-3)


@requires_torch
@requires_onnx
def test_quantization_adds_qdq_nodes(exported, quantized):
    fp32_ops = quantize.op_histogram(exported["fp32"])
    int8_ops = quantize.op_histogram(quantized)

    def expand(h):
        out = []
        for op, c in h.items():
            out.extend([op] * c)
        return out

    delta = diff_quantized_ops(expand(fp32_ops), expand(int8_ops))
    # Static QDQ quantization must introduce QuantizeLinear/DequantizeLinear.
    assert delta.get("QuantizeLinear", 0) > 0
    assert delta.get("DequantizeLinear", 0) > 0


@requires_torch
@requires_onnx
def test_int8_predictions_track_fp32(exported, quantized):
    eval_set = data.synthetic_dataset(8, image_size=224, seed=11)
    batch = np.stack([s.image for s in eval_set], axis=0).astype(np.float32)
    fp32 = runtimes.OrtCpuBackend(exported["fp32"]).infer(batch)
    int8 = runtimes.OrtCpuBackend(quantized).infer(batch)
    assert fp32.shape == int8.shape
    # INT8 shouldn't be wildly decorrelated from FP32 on the same inputs.
    # Compare per-row argmax agreement; allow some flips but not chaos.
    agree = (fp32.argmax(1) == int8.argmax(1)).mean()
    assert agree >= 0.5


@requires_onnx
def test_ort_cpu_smoke(exported):
    backend = runtimes.OrtCpuBackend(exported["fp32"])
    out = backend.infer(np.zeros((1, 3, 224, 224), dtype=np.float32))
    assert out.shape == (1, 1000)
    timed = backend.timed_infer(np.zeros((1, 3, 224, 224), dtype=np.float32))
    assert timed.wall_ms >= 0.0


@requires_onnx
@pytest.mark.skipif(
    not ort_has_provider("OpenVINOExecutionProvider"),
    reason="OpenVINO EP not available in this ORT build",
)
def test_ort_openvino_ep_smoke(exported):
    backend = runtimes.OrtOpenvinoBackend(exported["fp32"])
    out = backend.infer(np.zeros((1, 3, 224, 224), dtype=np.float32))
    assert out.shape == (1, 1000)


@requires_openvino
def test_openvino_native_smoke(exported):
    try:
        backend = runtimes.OpenvinoBackend(exported["fp32"])
    except runtimes.BackendUnavailable as exc:
        pytest.skip(str(exc))
    out = backend.infer(np.zeros((1, 3, 224, 224), dtype=np.float32))
    assert out.shape == (1, 1000)


@requires_onnx
def test_backend_unavailable_for_missing_provider(exported):
    # Asking ORT for a provider it doesn't have should raise, not crash.
    with pytest.raises(runtimes.BackendUnavailable):
        runtimes._make_ort_session(
            exported["fp32"], ["DefinitelyNotARealProvider"]
        )
