import importlib.util

import pytest


def _have(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


requires_torch = pytest.mark.skipif(
    not (_have("torch") and _have("torchvision")),
    reason="torch/torchvision not installed",
)

requires_onnx = pytest.mark.skipif(
    not (_have("onnx") and _have("onnxruntime")),
    reason="onnx/onnxruntime not installed",
)

requires_openvino = pytest.mark.skipif(
    not _have("openvino"), reason="native openvino runtime not installed"
)


def ort_has_provider(provider: str) -> bool:
    if not _have("onnxruntime"):
        return False
    import onnxruntime as ort

    return provider in ort.get_available_providers()
