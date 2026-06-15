import numpy as np

from quantbench.accuracy import accuracy_report
from quantbench.report import (
    Report,
    RunRow,
    plot_accuracy_latency,
    plot_latency_bars,
    to_markdown_table,
    write_csv,
)
from quantbench.stats import summarize_latencies


def _row(provider, precision, lat_ms, top_logits):
    lat = summarize_latencies(lat_ms, batch_size=1)
    acc = accuracy_report(np.array(top_logits, dtype=np.float32), [0] * len(top_logits))
    return RunRow(provider=provider, precision=precision, latency=lat, accuracy=acc)


def _sample_rows():
    return [
        _row("ort-cpu", "fp32", [10.0, 11.0, 12.0], [[2.0, 0.1]]),
        _row("ort-cpu", "int8", [6.0, 7.0, 8.0], [[2.0, 0.1]]),
    ]


def test_markdown_table_has_header_and_rows():
    table = to_markdown_table(_sample_rows())
    lines = table.splitlines()
    assert lines[0].startswith("| Provider")
    assert "ort-cpu" in table
    assert "int8" in table
    # header + separator + 2 data rows
    assert len(lines) == 4


def test_report_to_records_merges_latency_and_accuracy():
    rep = Report(model="mobilenet_v2")
    for r in _sample_rows():
        rep.add(r)
    records = rep.to_records()
    assert len(records) == 2
    rec = records[0]
    assert rec["provider"] == "ort-cpu"
    assert "lat_median_ms" in rec
    assert "acc_top1" in rec


def test_write_csv_roundtrip(tmp_path):
    rep = Report(model="m")
    for r in _sample_rows():
        rep.add(r)
    path = write_csv(tmp_path / "out.csv", rep.to_records())
    content = path.read_text()
    assert "provider" in content.splitlines()[0]
    assert "ort-cpu" in content


def test_write_csv_empty(tmp_path):
    path = write_csv(tmp_path / "empty.csv", [])
    assert path.read_text() == ""


def test_plots_produce_files(tmp_path):
    rows = _sample_rows()
    p1 = plot_accuracy_latency(rows, tmp_path / "scatter.png")
    p2 = plot_latency_bars(rows, tmp_path / "bars.png")
    assert p1.exists() and p1.stat().st_size > 0
    assert p2.exists() and p2.stat().st_size > 0
