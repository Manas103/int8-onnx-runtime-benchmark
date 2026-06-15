"""Tests for the CLI driver.

The pure helpers (arg parsing, op-histogram expansion, delta/partition
formatting) are tested directly. The full ``run_pipeline`` is exercised end to
end behind the torch/onnx guard on a deliberately tiny config so it stays fast.
"""

import numpy as np
import pytest

from conftest import requires_onnx, requires_torch

from quantbench import cli, report
from quantbench.accuracy import accuracy_report
from quantbench.partition import summarize_partition
from quantbench.stats import summarize_latencies


def test_parser_defaults():
    args = cli.build_parser().parse_args([])
    assert args.model == "mobilenet_v2"
    assert args.iterations == 100
    assert args.warmup == 10


def test_parser_rejects_unknown_model():
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["--model", "not_a_model"])


def test_expand_round_trips_histogram():
    expanded = cli._expand({"Conv": 2, "Relu": 1})
    assert sorted(expanded) == ["Conv", "Conv", "Relu"]


def test_asdict_safe_serializes_partition():
    summary = summarize_partition(
        [("Conv", "OpenVINOExecutionProvider"), ("TopK", "CPUExecutionProvider")]
    )
    d = cli.asdict_safe(summary)
    assert d["openvino_nodes"] == 1
    assert d["fallback_nodes"] == 1
    assert isinstance(d["top_fallback_ops"], list)


def test_compute_deltas_pairs_fp32_and_int8():
    rep = report.Report(model="m")
    lat = summarize_latencies([1.0, 2.0], batch_size=1)
    fp32_logits = np.array([[2.0, 0.1], [0.1, 2.0]], dtype=np.float32)
    int8_logits = np.array([[2.0, 0.1], [2.0, 0.1]], dtype=np.float32)
    labels = [0, 1]
    rep.add(report.RunRow("ort-cpu", "fp32", lat, accuracy_report(fp32_logits, labels)))
    rep.add(report.RunRow("ort-cpu", "int8", lat, accuracy_report(int8_logits, labels)))
    ref = {("ort-cpu", "fp32"): fp32_logits, ("ort-cpu", "int8"): int8_logits}
    deltas = cli._compute_deltas(rep, ref)
    assert len(deltas) == 1
    assert deltas[0]["provider"] == "ort-cpu"
    # int8 flipped the second sample, so top1 dropped and agreement is 0.5
    assert deltas[0]["top1_delta"] == pytest.approx(-0.5)
    assert deltas[0]["top1_agreement"] == pytest.approx(0.5)


def test_compute_deltas_skips_provider_missing_a_precision():
    rep = report.Report(model="m")
    lat = summarize_latencies([1.0], batch_size=1)
    logits = np.array([[1.0, 0.0]], dtype=np.float32)
    rep.add(report.RunRow("openvino-native", "fp32", lat, accuracy_report(logits, [0])))
    assert cli._compute_deltas(rep, {}) == []


@requires_torch
@requires_onnx
def test_run_pipeline_end_to_end(tmp_path):
    summary = cli.run_pipeline(
        model_name="mobilenet_v2",
        out_dir=tmp_path,
        calib_samples=8,
        eval_samples=8,
        warmup=2,
        iterations=5,
        seed=0,
    )
    assert summary["model"] == "mobilenet_v2"
    assert len(summary["results"]) >= 2  # at least ORT-CPU fp32 + int8
    assert (tmp_path / "results.csv").exists()
    assert (tmp_path / "results.md").exists()
    assert (tmp_path / "summary.json").exists()
    assert (tmp_path / "accuracy_vs_latency.png").exists()
    # every provider that ran both precisions should have a delta entry
    assert any(d["provider"] == "ort-cpu" for d in summary["fp32_vs_int8_deltas"])
    # quantization must have introduced Q/DQ nodes
    assert summary["quantized_op_delta"].get("QuantizeLinear", 0) > 0


@requires_torch
@requires_onnx
def test_main_smoke(tmp_path, capsys):
    rc = cli.main(
        [
            "--model", "mobilenet_v2",
            "--out", str(tmp_path),
            "--calib-samples", "8",
            "--eval-samples", "8",
            "--warmup", "2",
            "--iterations", "5",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "Provider" in out  # printed the results table
