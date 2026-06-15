"""OpenVINO Execution Provider graph-partition analysis.

When ONNX Runtime runs a model with the OpenVINO EP, it partitions the graph:
some subgraphs get handed to OpenVINO, the rest fall back to the default CPU EP.
Understanding *where* the fallback happens is the honest-analysis part of the
acceptance criteria, so this module turns a node-assignment dump into a small
summary you can put in a report.

The input is a list of ``(node_op_type, assigned_provider)`` pairs. The harness
produces that list from a session's node assignments (see
:mod:`quantbench.runtimes`), but the analysis itself is plain data crunching so
it can be unit-tested without a real session.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable, Sequence

OPENVINO_PROVIDER = "OpenVINOExecutionProvider"
CPU_PROVIDER = "CPUExecutionProvider"


@dataclass(frozen=True)
class PartitionSummary:
    """How a graph was split between OpenVINO and the CPU fallback."""

    total_nodes: int
    openvino_nodes: int
    fallback_nodes: int
    # op_type -> count, restricted to nodes that fell back to CPU.
    fallback_ops: dict[str, int] = field(default_factory=dict)
    # Number of contiguous-by-stream partitions handed to OpenVINO. A high
    # count for few nodes signals a fragmented graph (lots of EP switches),
    # which usually costs more than it saves.
    openvino_partitions: int = 0

    @property
    def openvino_fraction(self) -> float:
        if self.total_nodes == 0:
            return 0.0
        return self.openvino_nodes / self.total_nodes

    @property
    def fully_offloaded(self) -> bool:
        return self.total_nodes > 0 and self.fallback_nodes == 0

    def top_fallback_ops(self, n: int = 5) -> list[tuple[str, int]]:
        return Counter(self.fallback_ops).most_common(n)


def _is_openvino(provider: str) -> bool:
    # OpenVINO EP names sometimes carry a device suffix (e.g. CPU_FP32); match
    # on the stable prefix rather than the exact string.
    return provider.startswith("OpenVINO")


def summarize_partition(
    assignments: Sequence[tuple[str, str]],
) -> PartitionSummary:
    """Summarize a list of ``(op_type, provider)`` node assignments.

    ``openvino_partitions`` counts maximal runs of consecutive OpenVINO nodes in
    execution order, which approximates how many separate subgraphs the EP took
    and therefore how fragmented the partition is.
    """
    total = len(assignments)
    ov_nodes = 0
    fallback_ops: Counter[str] = Counter()
    partitions = 0
    prev_was_ov = False

    for op_type, provider in assignments:
        if _is_openvino(provider):
            ov_nodes += 1
            if not prev_was_ov:
                partitions += 1
            prev_was_ov = True
        else:
            fallback_ops[op_type] += 1
            prev_was_ov = False

    return PartitionSummary(
        total_nodes=total,
        openvino_nodes=ov_nodes,
        fallback_nodes=total - ov_nodes,
        fallback_ops=dict(fallback_ops),
        openvino_partitions=partitions,
    )


def diff_quantized_ops(
    fp32_ops: Iterable[str], int8_ops: Iterable[str]
) -> dict[str, int]:
    """Op-type counts that appear in the INT8 graph but not the FP32 graph.

    After static quantization the graph gains ``QuantizeLinear`` /
    ``DequantizeLinear`` (and often ``QLinearConv`` / ``QLinearMatMul``) nodes.
    The delta tells you which ops actually got a quantized kernel versus which
    stayed float and merely got wrapped in Q/DQ pairs.
    """
    fp32_counts = Counter(fp32_ops)
    int8_counts = Counter(int8_ops)
    delta: dict[str, int] = {}
    for op, count in int8_counts.items():
        net = count - fp32_counts.get(op, 0)
        if net > 0:
            delta[op] = net
    return delta
