import json

from quantbench.partition import summarize_partition
from quantbench.runtimes import assignments_from_profile


def test_assignments_from_profile_parses_op_and_provider(tmp_path):
    events = [
        {"cat": "Node", "args": {"op_name": "Conv", "provider": "OpenVINOExecutionProvider"}},
        {"cat": "Node", "args": {"op_type": "TopK", "execution_provider": "CPUExecutionProvider"}},
        {"cat": "Session", "args": {}},  # skipped: no op/provider
        {"cat": "Node", "args": {"op_name": "Gemm"}},  # skipped: no provider
    ]
    p = tmp_path / "prof.json"
    p.write_text(json.dumps(events))
    assignments = assignments_from_profile(p)
    assert ("Conv", "OpenVINOExecutionProvider") in assignments
    assert ("TopK", "CPUExecutionProvider") in assignments
    assert len(assignments) == 2

    summary = summarize_partition(assignments)
    assert summary.openvino_nodes == 1
    assert summary.fallback_nodes == 1


def test_assignments_from_profile_accepts_trace_events_wrapper(tmp_path):
    raw = {"traceEvents": [
        {"cat": "Kernel", "args": {"op_name": "Relu", "provider": "OpenVINOExecutionProvider"}},
    ]}
    p = tmp_path / "prof.json"
    p.write_text(json.dumps(raw))
    assignments = assignments_from_profile(p)
    assert assignments == [("Relu", "OpenVINOExecutionProvider")]
