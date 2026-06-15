"""End-to-end pipeline driver.

Runs the whole story unattended:

    torch model -> ONNX export -> INT8 static PTQ (calibrated)
        -> benchmark + accuracy across ORT-CPU, ORT-OpenVINO-EP, native OpenVINO
        -> tables, CSV, plots, and a partition/fallback analysis.

Every backend that isn't available on the host is skipped with a logged note
rather than failing the run, so the same command works on a plain CPU box and on
one with the OpenVINO runtime installed.
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
from pathlib import Path

import numpy as np

from . import data, models, quantize, report, runtimes
from .accuracy import accuracy_delta, accuracy_report
from .benchmark import BenchmarkConfig, benchmark_backend
from .partition import diff_quantized_ops, summarize_partition

log = logging.getLogger("quantbench")


def _build_backends(fp32_path: Path, int8_path: Path):
    """Yield ``(provider_label, precision, backend)`` for every available combo."""
    specs = [
        ("ort-cpu", "fp32", lambda: runtimes.OrtCpuBackend(fp32_path)),
        ("ort-cpu", "int8", lambda: runtimes.OrtCpuBackend(int8_path)),
        (
            "ort-openvino-ep",
            "fp32",
            lambda: runtimes.OrtOpenvinoBackend(fp32_path),
        ),
        (
            "ort-openvino-ep",
            "int8",
            lambda: runtimes.OrtOpenvinoBackend(int8_path),
        ),
        (
            "openvino-native",
            "fp32",
            lambda: runtimes.OpenvinoBackend(fp32_path),
        ),
        (
            "openvino-native",
            "int8",
            lambda: runtimes.OpenvinoBackend(int8_path),
        ),
    ]
    for label, precision, factory in specs:
        try:
            backend = factory()
        except runtimes.BackendUnavailable as exc:
            log.warning("skipping %s/%s: %s", label, precision, exc)
            continue
        yield label, precision, backend


def run_pipeline(
    model_name: str,
    out_dir: Path,
    calib_samples: int,
    eval_samples: int,
    warmup: int,
    iterations: int,
    seed: int,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = out_dir / f"{model_name}_fp32.onnx"
    int8_path = out_dir / f"{model_name}_int8.onnx"

    log.info("exporting %s to ONNX", model_name)
    _, spec = models.export_onnx(model_name, fp32_path)

    log.info("building calibration (%d) + eval (%d) sets", calib_samples, eval_samples)
    calib = data.synthetic_dataset(calib_samples, seed=seed)
    eval_set = data.synthetic_dataset(eval_samples, seed=seed + 1)
    data.save_calibration_npz(out_dir / "calibration.npz", calib)

    log.info("quantizing to INT8 (static PTQ, QDQ, per-channel)")
    quantize.quantize_int8_static(
        fp32_path, int8_path, spec.input_name, calib, per_channel=True
    )

    fp32_ops = quantize.op_histogram(fp32_path)
    int8_ops = quantize.op_histogram(int8_path)
    quant_delta = diff_quantized_ops(
        _expand(fp32_ops), _expand(int8_ops)
    )

    eval_labels = data.labels_of(eval_set)
    eval_batch = np.stack([s.image for s in eval_set], axis=0).astype(np.float32)
    bench_batch = eval_batch[:1]
    config = BenchmarkConfig(warmup=warmup, iterations=iterations, batch_size=1)

    rep = report.Report(model=model_name)
    ref_logits = {}  # precision -> logits for delta computation
    partition_summary = None

    for label, precision, backend in _build_backends(fp32_path, int8_path):
        log.info("running %s/%s", label, precision)
        logits = backend.infer(eval_batch)
        acc = accuracy_report(logits, eval_labels)
        lat = benchmark_backend(backend, bench_batch, config)
        rep.add(
            report.RunRow(
                provider=label, precision=precision, latency=lat, accuracy=acc
            )
        )
        ref_logits[(label, precision)] = logits

        if label == "ort-openvino-ep":
            partition_summary = _try_partition(int8_path, eval_batch[:1])

    deltas = _compute_deltas(rep, ref_logits)

    records = rep.to_records()
    report.write_csv(out_dir / "results.csv", records)
    md_table = report.to_markdown_table(rep.rows)
    (out_dir / "results.md").write_text(md_table + "\n")
    if rep.rows:
        report.plot_accuracy_latency(rep.rows, out_dir / "accuracy_vs_latency.png")
        report.plot_latency_bars(rep.rows, out_dir / "latency_percentiles.png")

    summary = {
        "model": model_name,
        "host": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "python": platform.python_version(),
        },
        "config": {
            "calib_samples": calib_samples,
            "eval_samples": eval_samples,
            "warmup": warmup,
            "iterations": iterations,
            "seed": seed,
        },
        "results": records,
        "fp32_vs_int8_deltas": deltas,
        "quantized_op_delta": quant_delta,
        "partition": (
            asdict_safe(partition_summary) if partition_summary else None
        ),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    log.info("wrote report to %s", out_dir)
    return summary


def _expand(hist: dict[str, int]) -> list[str]:
    out: list[str] = []
    for op, count in hist.items():
        out.extend([op] * count)
    return out


def _try_partition(int8_path: Path, batch: np.ndarray):
    """Run the OpenVINO EP with profiling and summarize node assignments."""
    try:
        import onnxruntime as ort

        if "OpenVINOExecutionProvider" not in ort.get_available_providers():
            return None
        so = ort.SessionOptions()
        so.enable_profiling = True
        # The graph-cleanup chatter from the EP partitioner is noise here.
        so.log_severity_level = 3
        sess = ort.InferenceSession(
            int8_path.as_posix(),
            sess_options=so,
            providers=["OpenVINOExecutionProvider", "CPUExecutionProvider"],
        )
        name = sess.get_inputs()[0].name
        sess.run(None, {name: batch.astype(np.float32)})
        prof = sess.end_profiling()
        assignments = runtimes.assignments_from_profile(prof)
        Path(prof).unlink(missing_ok=True)
        if not assignments:
            return None
        return summarize_partition(assignments)
    except Exception as exc:  # pragma: no cover - environment dependent
        log.warning("partition analysis unavailable: %s", exc)
        return None


def asdict_safe(summary) -> dict:
    return {
        "total_nodes": summary.total_nodes,
        "openvino_nodes": summary.openvino_nodes,
        "fallback_nodes": summary.fallback_nodes,
        "openvino_fraction": round(summary.openvino_fraction, 4),
        "openvino_partitions": summary.openvino_partitions,
        "top_fallback_ops": summary.top_fallback_ops(),
    }


def _compute_deltas(rep: report.Report, ref_logits: dict) -> list[dict]:
    """For each provider, INT8 accuracy delta vs its own FP32 baseline."""
    by_provider: dict[str, dict] = {}
    for row in rep.rows:
        by_provider.setdefault(row.provider, {})[row.precision] = row.accuracy
    deltas = []
    for provider, prec_map in by_provider.items():
        if "fp32" in prec_map and "int8" in prec_map:
            d = accuracy_delta(
                prec_map["fp32"],
                prec_map["int8"],
                ref_logits.get((provider, "fp32")),
                ref_logits.get((provider, "int8")),
            )
            deltas.append(
                {
                    "provider": provider,
                    "top1_delta": round(d.top1_delta, 4),
                    "top5_delta": round(d.top5_delta, 4),
                    "top1_agreement": (
                        round(d.top1_agreement, 4)
                        if d.top1_agreement == d.top1_agreement  # not NaN
                        else None
                    ),
                }
            )
    return deltas


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="quantbench",
        description=(
            "INT8 quantization + multi-runtime benchmark harness "
            "(PyTorch -> ONNX -> ORT/OpenVINO)."
        ),
    )
    p.add_argument(
        "--model",
        default="mobilenet_v2",
        choices=models.supported_models(),
        help="torchvision model to export and benchmark",
    )
    p.add_argument(
        "--out", default="artifacts", help="output directory for artifacts"
    )
    p.add_argument("--calib-samples", type=int, default=64)
    p.add_argument("--eval-samples", type=int, default=64)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--iterations", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--verbose", action="store_true", help="log each pipeline step"
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    summary = run_pipeline(
        model_name=args.model,
        out_dir=Path(args.out),
        calib_samples=args.calib_samples,
        eval_samples=args.eval_samples,
        warmup=args.warmup,
        iterations=args.iterations,
        seed=args.seed,
    )
    out_dir = Path(args.out)
    table = (out_dir / "results.md").read_text() if (out_dir / "results.md").exists() else ""
    print(table)
    print("\nFP32 -> INT8 accuracy deltas:")
    print(json.dumps(summary["fp32_vs_int8_deltas"], indent=2))
    if summary.get("partition"):
        print("\nOpenVINO EP partition:")
        print(json.dumps(summary["partition"], indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
