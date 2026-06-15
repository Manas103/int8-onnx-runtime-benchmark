"""quantbench: an INT8 quantization + multi-runtime benchmark harness.

Exports a small CV model to ONNX, runs INT8 post-training quantization with a
real calibration set, and compares accuracy vs latency across ONNX Runtime
(CPU and the Intel OpenVINO Execution Provider) and native OpenVINO.
"""

from .stats import LatencySummary, summarize_latencies

__all__ = ["LatencySummary", "summarize_latencies"]

__version__ = "0.1.0"
