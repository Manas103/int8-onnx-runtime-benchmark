from quantbench.partition import (
    CPU_PROVIDER,
    OPENVINO_PROVIDER,
    diff_quantized_ops,
    summarize_partition,
)


def test_fully_offloaded_graph():
    assignments = [
        ("Conv", OPENVINO_PROVIDER),
        ("Relu", OPENVINO_PROVIDER),
        ("Gemm", OPENVINO_PROVIDER),
    ]
    s = summarize_partition(assignments)
    assert s.total_nodes == 3
    assert s.openvino_nodes == 3
    assert s.fallback_nodes == 0
    assert s.fully_offloaded is True
    assert s.openvino_fraction == 1.0
    assert s.openvino_partitions == 1


def test_partition_counts_fallback_ops():
    assignments = [
        ("Conv", OPENVINO_PROVIDER),
        ("NonMaxSuppression", CPU_PROVIDER),
        ("Conv", OPENVINO_PROVIDER),
        ("NonMaxSuppression", CPU_PROVIDER),
        ("TopK", CPU_PROVIDER),
    ]
    s = summarize_partition(assignments)
    assert s.fallback_nodes == 3
    assert s.openvino_nodes == 2
    assert s.fully_offloaded is False
    assert s.fallback_ops["NonMaxSuppression"] == 2
    assert s.fallback_ops["TopK"] == 1
    top = dict(s.top_fallback_ops())
    assert top["NonMaxSuppression"] == 2


def test_partition_counts_fragmented_subgraphs():
    # OpenVINO runs split by CPU fallbacks -> two separate OV partitions.
    assignments = [
        ("Conv", OPENVINO_PROVIDER),
        ("Conv", OPENVINO_PROVIDER),
        ("TopK", CPU_PROVIDER),
        ("Gemm", OPENVINO_PROVIDER),
    ]
    s = summarize_partition(assignments)
    assert s.openvino_partitions == 2
    assert s.openvino_nodes == 3


def test_partition_matches_device_suffixed_provider():
    assignments = [("Conv", "OpenVINOExecutionProvider_CPU_FP32")]
    s = summarize_partition(assignments)
    assert s.openvino_nodes == 1
    assert s.fallback_nodes == 0


def test_empty_graph():
    s = summarize_partition([])
    assert s.total_nodes == 0
    assert s.fully_offloaded is False
    assert s.openvino_fraction == 0.0


def test_diff_quantized_ops_reports_new_qdq_nodes():
    fp32 = ["Conv", "Conv", "Relu", "Gemm"]
    int8 = [
        "QuantizeLinear", "DequantizeLinear", "QLinearConv",
        "QLinearConv", "Relu", "Gemm",
    ]
    delta = diff_quantized_ops(fp32, int8)
    assert delta["QuantizeLinear"] == 1
    assert delta["DequantizeLinear"] == 1
    assert delta["QLinearConv"] == 2
    # ops that didn't increase aren't reported
    assert "Relu" not in delta
    assert "Conv" not in delta
