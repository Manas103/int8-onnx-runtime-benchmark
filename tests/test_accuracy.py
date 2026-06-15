import numpy as np
import pytest

from quantbench.accuracy import (
    accuracy_delta,
    accuracy_report,
    predictions_agree,
    topk_accuracy,
)


def _logits(rows):
    return np.array(rows, dtype=np.float32)


def test_top1_all_correct():
    logits = _logits([[0.1, 0.9, 0.0], [2.0, 1.0, 0.5]])
    labels = [1, 0]
    assert topk_accuracy(logits, labels, 1) == 1.0


def test_top1_half_correct():
    logits = _logits([[0.1, 0.9, 0.0], [2.0, 1.0, 0.5]])
    labels = [1, 2]  # second row's argmax is 0, not 2
    assert topk_accuracy(logits, labels, 1) == 0.5


def test_topk_includes_true_label_outside_argmax():
    logits = _logits([[0.5, 0.4, 0.3, 0.2, 0.1, 0.05]])
    # true label 4 is the 5th best -> not in top-1 but in top-5
    assert topk_accuracy(logits, [4], 1) == 0.0
    assert topk_accuracy(logits, [4], 5) == 1.0


def test_topk_caps_k_at_num_classes():
    logits = _logits([[0.1, 0.9]])
    # k=5 but only 2 classes; true label present so accuracy is 1
    assert topk_accuracy(logits, [0], 5) == 1.0


def test_topk_rejects_bad_shapes():
    with pytest.raises(ValueError):
        topk_accuracy(_logits([[0.1, 0.9]]), [0, 1], 1)  # label count mismatch
    with pytest.raises(ValueError):
        topk_accuracy(np.zeros((2, 2, 2)), [0, 0], 1)  # not 2-D
    with pytest.raises(ValueError):
        topk_accuracy(_logits([[0.1, 0.9]]), [0], 0)  # k < 1


def test_empty_logits_report():
    rep = accuracy_report(np.zeros((0, 3), dtype=np.float32), [])
    assert rep.num_samples == 0
    assert rep.top1 == 0.0
    assert rep.top5 == 0.0


def test_predictions_agree_identical_and_divergent():
    a = _logits([[0.1, 0.9], [0.8, 0.2]])
    b = _logits([[0.2, 0.8], [0.3, 0.7]])  # second row argmax differs
    assert predictions_agree(a, a) == 1.0
    assert predictions_agree(a, b) == 0.5


def test_predictions_agree_shape_mismatch():
    with pytest.raises(ValueError):
        predictions_agree(_logits([[0.1, 0.9]]), _logits([[0.1, 0.9, 0.0]]))


def test_accuracy_delta_signs_and_agreement():
    ref_logits = _logits([[0.1, 0.9], [0.9, 0.1]])
    cand_logits = _logits([[0.9, 0.1], [0.9, 0.1]])  # first prediction flips
    labels = [1, 0]
    ref = accuracy_report(ref_logits, labels)  # top1 = 1.0
    cand = accuracy_report(cand_logits, labels)  # top1 = 0.5
    delta = accuracy_delta(ref, cand, ref_logits, cand_logits)
    assert delta.top1_delta == pytest.approx(-0.5)
    assert delta.top1_agreement == pytest.approx(0.5)


def test_accuracy_delta_without_logits_has_nan_agreement():
    ref = accuracy_report(_logits([[0.1, 0.9]]), [1])
    cand = accuracy_report(_logits([[0.1, 0.9]]), [1])
    delta = accuracy_delta(ref, cand)
    assert delta.top1_delta == 0.0
    assert delta.top1_agreement != delta.top1_agreement  # NaN
