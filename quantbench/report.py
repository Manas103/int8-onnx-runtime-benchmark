"""Report assembly: tables, CSV, Markdown, and plots.

Plotting uses a non-interactive matplotlib backend so the harness renders PNGs
unattended with no display attached.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from .accuracy import AccuracyReport
from .stats import LatencySummary


@dataclass(frozen=True)
class RunRow:
    """One (provider, precision) measurement: latency + accuracy together."""

    provider: str
    precision: str
    latency: LatencySummary
    accuracy: AccuracyReport


@dataclass
class Report:
    model: str
    rows: list[RunRow] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def add(self, row: RunRow) -> None:
        self.rows.append(row)

    def to_records(self) -> list[dict]:
        records = []
        for r in self.rows:
            rec = {"provider": r.provider, "precision": r.precision}
            rec.update({f"lat_{k}": v for k, v in r.latency.as_row().items()})
            rec.update({f"acc_{k}": v for k, v in r.accuracy.as_row().items()})
            records.append(rec)
        return records


def to_markdown_table(rows: Sequence[RunRow]) -> str:
    """Render a compact provider x precision Markdown table."""
    header = (
        "| Provider | Precision | Median (ms) | p95 (ms) | p99 (ms) "
        "| Throughput (it/s) | Top-1 | Top-5 |"
    )
    sep = "|" + "|".join(["---"] * 8) + "|"
    lines = [header, sep]
    for r in rows:
        lat = r.latency
        acc = r.accuracy
        lines.append(
            f"| {r.provider} | {r.precision} | {lat.median_ms:.3f} | "
            f"{lat.p95_ms:.3f} | {lat.p99_ms:.3f} | {lat.throughput_ips:.1f} | "
            f"{acc.top1:.3f} | {acc.top5:.3f} |"
        )
    return "\n".join(lines)


def write_csv(path: str | Path, records: Sequence[dict]) -> Path:
    import csv

    path = Path(path)
    if not records:
        path.write_text("")
        return path
    fieldnames = list(records[0].keys())
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)
    return path


def plot_accuracy_latency(
    rows: Sequence[RunRow], path: str | Path
) -> Path:
    """Scatter accuracy (top-1) against median latency, one point per run."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = Path(path)
    fig, ax = plt.subplots(figsize=(7, 5))
    for r in rows:
        ax.scatter(r.latency.median_ms, r.accuracy.top1, s=70)
        ax.annotate(
            f"{r.provider}\n{r.precision}",
            (r.latency.median_ms, r.accuracy.top1),
            textcoords="offset points",
            xytext=(6, 6),
            fontsize=8,
        )
    ax.set_xlabel("Median latency (ms, lower is better)")
    ax.set_ylabel("Top-1 accuracy (higher is better)")
    ax.set_title("Accuracy vs latency by runtime / precision")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def plot_latency_bars(rows: Sequence[RunRow], path: str | Path) -> Path:
    """Grouped bar chart of median / p95 / p99 latency per run."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    path = Path(path)
    labels = [f"{r.provider}\n{r.precision}" for r in rows]
    median = [r.latency.median_ms for r in rows]
    p95 = [r.latency.p95_ms for r in rows]
    p99 = [r.latency.p99_ms for r in rows]
    x = np.arange(len(rows))
    width = 0.27

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - width, median, width, label="median")
    ax.bar(x, p95, width, label="p95")
    ax.bar(x + width, p99, width, label="p99")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Latency (ms)")
    ax.set_title("Latency percentiles by runtime / precision")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path
