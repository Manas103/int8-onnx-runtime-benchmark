"""Calibration and evaluation data.

Static INT8 quantization needs a *representative* calibration set to choose
activation ranges, and the accuracy report needs labelled eval images. To keep
the harness runnable fully unattended on any x86 box (no dataset download, no
network at run time), the default provider builds a small deterministic image
set from fixed RNG seeds. It is not ImageNet -- it exists so the pipeline runs
end to end and the *relative* FP32-vs-INT8 numbers are meaningful -- but the
loader interface is the same one you'd point at a real folder of JPEGs, so
swapping in real data is a one-line change.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np

# ImageNet channel normalization, applied after scaling pixels to [0, 1].
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass(frozen=True)
class Sample:
    """A single preprocessed example: NCHW image and an integer label."""

    image: np.ndarray  # shape (3, H, W), float32, normalized
    label: int


def normalize(image_hwc_uint8: np.ndarray) -> np.ndarray:
    """Convert an HWC uint8 image to a normalized CHW float32 tensor."""
    if image_hwc_uint8.dtype != np.uint8:
        raise ValueError("expected a uint8 HWC image")
    if image_hwc_uint8.ndim != 3 or image_hwc_uint8.shape[2] != 3:
        raise ValueError("expected an (H, W, 3) image")
    x = image_hwc_uint8.astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    # HWC -> CHW
    return np.transpose(x, (2, 0, 1)).astype(np.float32)


def synthetic_dataset(
    num_samples: int,
    num_classes: int = 1000,
    image_size: int = 224,
    seed: int = 0,
) -> list[Sample]:
    """Deterministic synthetic image set.

    Each image is structured (a smooth low-frequency gradient plus per-class
    texture) rather than pure noise, so the model produces a non-degenerate
    spread of logits and quantization has real activation ranges to calibrate
    against. Labels are assigned round-robin so the eval set is balanced.
    """
    if num_samples < 1:
        raise ValueError("num_samples must be >= 1")
    rng = np.random.default_rng(seed)
    samples: list[Sample] = []
    yy, xx = np.meshgrid(
        np.linspace(0, 1, image_size, dtype=np.float32),
        np.linspace(0, 1, image_size, dtype=np.float32),
        indexing="ij",
    )
    for i in range(num_samples):
        label = i % num_classes
        # Low-frequency base that varies with the label, plus mild noise.
        phase = (label % 7) / 7.0
        base = 0.5 + 0.4 * np.sin(2 * np.pi * (xx + yy + phase))
        noise = rng.normal(0.0, 0.08, size=(image_size, image_size)).astype(
            np.float32
        )
        gray = np.clip(base + noise, 0.0, 1.0)
        # Give each channel a small fixed offset so it isn't pure grayscale.
        channels = np.stack(
            [
                np.clip(gray + 0.05 * c - 0.05, 0.0, 1.0)
                for c in range(3)
            ],
            axis=2,
        )
        img_uint8 = (channels * 255.0).astype(np.uint8)
        samples.append(Sample(image=normalize(img_uint8), label=label))
    return samples


def batched(
    samples: Sequence[Sample], batch_size: int
) -> Iterator[np.ndarray]:
    """Yield stacked NCHW float32 batches from a list of samples."""
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    for start in range(0, len(samples), batch_size):
        chunk = samples[start : start + batch_size]
        yield np.stack([s.image for s in chunk], axis=0).astype(np.float32)


def labels_of(samples: Sequence[Sample]) -> list[int]:
    return [s.label for s in samples]


def save_calibration_npz(path: str | Path, samples: Sequence[Sample]) -> Path:
    """Persist a calibration/eval set so a run is exactly reproducible."""
    path = Path(path)
    images = np.stack([s.image for s in samples], axis=0)
    labels = np.array([s.label for s in samples], dtype=np.int64)
    np.savez_compressed(path, images=images, labels=labels)
    return path


def load_calibration_npz(path: str | Path) -> list[Sample]:
    path = Path(path)
    data = np.load(path)
    images = data["images"]
    labels = data["labels"]
    return [
        Sample(image=images[i].astype(np.float32), label=int(labels[i]))
        for i in range(images.shape[0])
    ]
