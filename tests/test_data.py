import numpy as np
import pytest

from quantbench.data import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    batched,
    labels_of,
    load_calibration_npz,
    normalize,
    save_calibration_npz,
    synthetic_dataset,
)


def test_normalize_shape_and_dtype():
    img = np.zeros((8, 8, 3), dtype=np.uint8)
    out = normalize(img)
    assert out.shape == (3, 8, 8)  # CHW
    assert out.dtype == np.float32


def test_normalize_applies_imagenet_stats():
    # A mid-gray image: pixel 128 -> ~0.502 scaled, then standardized.
    img = np.full((4, 4, 3), 128, dtype=np.uint8)
    out = normalize(img)
    expected = (128 / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    # channel 0 of every pixel should equal expected[0]
    assert out[0].mean() == pytest.approx(expected[0], abs=1e-5)
    assert out[2].mean() == pytest.approx(expected[2], abs=1e-5)


def test_normalize_rejects_bad_input():
    with pytest.raises(ValueError):
        normalize(np.zeros((4, 4, 3), dtype=np.float32))  # not uint8
    with pytest.raises(ValueError):
        normalize(np.zeros((4, 4), dtype=np.uint8))  # not HWC


def test_synthetic_dataset_is_deterministic():
    a = synthetic_dataset(5, seed=42)
    b = synthetic_dataset(5, seed=42)
    assert len(a) == 5
    for s1, s2 in zip(a, b):
        assert np.array_equal(s1.image, s2.image)
        assert s1.label == s2.label


def test_synthetic_dataset_seed_changes_output():
    a = synthetic_dataset(3, seed=1)
    b = synthetic_dataset(3, seed=2)
    assert not np.array_equal(a[0].image, b[0].image)


def test_synthetic_dataset_labels_round_robin():
    ds = synthetic_dataset(10, num_classes=3)
    assert [s.label for s in ds] == [0, 1, 2, 0, 1, 2, 0, 1, 2, 0]


def test_synthetic_dataset_rejects_zero():
    with pytest.raises(ValueError):
        synthetic_dataset(0)


def test_batched_groups_correctly():
    ds = synthetic_dataset(5, image_size=16)
    batches = list(batched(ds, batch_size=2))
    assert len(batches) == 3  # 2 + 2 + 1
    assert batches[0].shape == (2, 3, 16, 16)
    assert batches[-1].shape == (1, 3, 16, 16)


def test_batched_rejects_bad_batch_size():
    with pytest.raises(ValueError):
        list(batched(synthetic_dataset(2), 0))


def test_labels_of():
    ds = synthetic_dataset(4, num_classes=2)
    assert labels_of(ds) == [0, 1, 0, 1]


def test_save_and_load_roundtrip(tmp_path):
    ds = synthetic_dataset(3, image_size=16, seed=7)
    path = save_calibration_npz(tmp_path / "calib.npz", ds)
    loaded = load_calibration_npz(path)
    assert len(loaded) == 3
    for orig, got in zip(ds, loaded):
        assert np.allclose(orig.image, got.image)
        assert orig.label == got.label
