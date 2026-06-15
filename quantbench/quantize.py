"""INT8 post-training static quantization.

Uses ONNX Runtime's static PTQ: a calibration reader feeds representative inputs
through the FP32 graph to collect activation ranges, then weights and
activations are quantized to INT8 and the graph is rewritten with QDQ nodes.

QDQ format (rather than the older QOperator format) is chosen deliberately: it
is the format the OpenVINO Execution Provider and native OpenVINO both consume
cleanly, so the same quantized model can be benchmarked across every runtime in
this harness without a second conversion.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from .data import Sample


class _ArrayCalibrationReader:
    """Feeds preprocessed calibration images to the static quantizer.

    ONNX Runtime calls ``get_next`` until it returns ``None``. We hand over one
    image at a time (batch size 1) keyed by the model's input name.
    """

    def __init__(self, input_name: str, samples: Sequence[Sample]):
        if not samples:
            raise ValueError("calibration set must be non-empty")
        self._input_name = input_name
        self._data = [s.image[None, ...].astype(np.float32) for s in samples]
        self._iter = iter(self._data)

    def get_next(self):
        nxt = next(self._iter, None)
        if nxt is None:
            return None
        return {self._input_name: nxt}

    def rewind(self):
        self._iter = iter(self._data)


def quantize_int8_static(
    fp32_onnx: str | Path,
    int8_onnx: str | Path,
    input_name: str,
    calibration: Sequence[Sample],
    per_channel: bool = True,
) -> Path:
    """Statically quantize an FP32 ONNX model to INT8 (QDQ format).

    Weights use signed INT8 and activations unsigned UINT8, which is the
    combination ORT's CPU INT8 conv/matmul kernels are tuned for. Per-channel
    weight quantization is on by default because for depthwise-heavy nets like
    MobileNet it recovers most of the accuracy a per-tensor scheme would lose.
    """
    from onnxruntime.quantization import (
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quantize_static,
    )

    fp32_onnx = Path(fp32_onnx)
    int8_onnx = Path(int8_onnx)
    reader = _ArrayCalibrationReader(input_name, calibration)

    quantize_static(
        model_input=fp32_onnx.as_posix(),
        model_output=int8_onnx.as_posix(),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        per_channel=per_channel,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod.MinMax,
    )
    return int8_onnx


def op_histogram(onnx_path: str | Path) -> dict[str, int]:
    """Count node op types in an ONNX graph.

    Used to show which ops the quantizer rewrote (the QuantizeLinear /
    DequantizeLinear / QLinear* delta) when comparing the FP32 and INT8 graphs.
    """
    import onnx

    model = onnx.load(Path(onnx_path).as_posix())
    counts: dict[str, int] = {}
    for node in model.graph.node:
        counts[node.op_type] = counts.get(node.op_type, 0) + 1
    return counts
