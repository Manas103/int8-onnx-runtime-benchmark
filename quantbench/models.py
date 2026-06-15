"""Model loading and ONNX export.

The default model is a torchvision MobileNetV2: small enough that the whole
pipeline (export -> quantize -> benchmark across three runtimes) finishes in a
couple of minutes on a laptop CPU, but a real conv net with the kind of
depthwise/pointwise structure where INT8 quantization and EP partitioning
actually get interesting. ResNet-18 is available as a slightly heavier
alternative.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

_SUPPORTED = {
    "mobilenet_v2": ("MobileNet_V2_Weights", "mobilenet_v2"),
    "resnet18": ("ResNet18_Weights", "resnet18"),
}


@dataclass(frozen=True)
class ModelSpec:
    name: str
    input_name: str
    input_size: int
    num_classes: int


def supported_models() -> list[str]:
    return sorted(_SUPPORTED)


def build_model(name: str = "mobilenet_v2"):
    """Return an eval-mode torchvision model with pretrained weights."""
    import torchvision.models as tvm

    if name not in _SUPPORTED:
        raise ValueError(
            f"unknown model {name!r}; supported: {supported_models()}"
        )
    weights_attr, ctor_name = _SUPPORTED[name]
    weights_enum = getattr(tvm, weights_attr).DEFAULT
    model = getattr(tvm, ctor_name)(weights=weights_enum)
    model.eval()
    return model


def export_onnx(
    name: str,
    out_path: str | Path,
    input_size: int = 224,
    opset: int = 13,
) -> tuple[Path, ModelSpec]:
    """Export a torchvision model to ONNX with a dynamic batch axis.

    Opset 13 is the floor for ONNX Runtime's per-channel static quantization of
    convolutions, which is what gives INT8 conv nets most of their accuracy back,
    so we don't go below it.
    """
    import torch

    out_path = Path(out_path)
    model = build_model(name)
    spec = ModelSpec(
        name=name,
        input_name="input",
        input_size=input_size,
        num_classes=1000,
    )
    dummy = torch.randn(1, 3, input_size, input_size)
    export_kwargs = dict(
        input_names=[spec.input_name],
        output_names=["logits"],
        opset_version=opset,
        dynamic_axes={
            spec.input_name: {0: "batch"},
            "logits": {0: "batch"},
        },
        do_constant_folding=True,
    )
    # torch>=2.5 defaults to the dynamo exporter, which needs onnxscript. The
    # TorchScript exporter is the one ORT's quantizer is best understood
    # against, so pin to it when the argument exists; older torch ignores it.
    try:
        torch.onnx.export(
            model, dummy, out_path.as_posix(), dynamo=False, **export_kwargs
        )
    except TypeError:
        torch.onnx.export(model, dummy, out_path.as_posix(), **export_kwargs)
    return out_path, spec


def torch_reference_logits(name: str, batch_nchw: np.ndarray) -> np.ndarray:
    """Run the eager torch model to get a ground-truth logits matrix.

    Used by the numerical-tolerance tests to confirm the ONNX export matches the
    source model before any quantization is involved.
    """
    import torch

    model = build_model(name)
    with torch.no_grad():
        out = model(torch.from_numpy(batch_nchw.astype(np.float32)))
    return out.numpy()
