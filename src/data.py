from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


@dataclass(frozen=True)
class ImageRecord:
    path: str
    label: int
    class_name: str


@dataclass(frozen=True)
class SplitRecords:
    train: list[ImageRecord]
    val: list[ImageRecord]
    test: list[ImageRecord]
    class_names: list[str]


@dataclass(frozen=True)
class DatasetArrays:
    x: np.ndarray
    y: np.ndarray
    images_uint8: np.ndarray
    paths: list[str]


def discover_images(data_dir: str | Path) -> tuple[list[ImageRecord], list[str]]:
    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(f"Dataset directory not found: {root}")

    class_dirs = sorted([p for p in root.iterdir() if p.is_dir()])
    if not class_dirs:
        raise ValueError(f"No class subdirectories found under {root}")

    class_names = [p.name for p in class_dirs]
    records: list[ImageRecord] = []
    for label, class_dir in enumerate(class_dirs):
        files = sorted(
            p for p in class_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not files:
            raise ValueError(f"No images found for class {class_dir.name}")
        for file_path in files:
            records.append(ImageRecord(str(file_path), label, class_dir.name))

    return records, class_names


def stratified_split(
    records: list[ImageRecord],
    class_names: list[str],
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> SplitRecords:
    rng = np.random.default_rng(seed)
    train: list[ImageRecord] = []
    val: list[ImageRecord] = []
    test: list[ImageRecord] = []

    for label in range(len(class_names)):
        class_records = [r for r in records if r.label == label]
        indices = rng.permutation(len(class_records))
        n_total = len(class_records)
        n_test = int(round(n_total * test_ratio))
        n_val = int(round(n_total * val_ratio))

        test_idx = indices[:n_test]
        val_idx = indices[n_test:n_test + n_val]
        train_idx = indices[n_test + n_val:]

        test.extend(class_records[i] for i in test_idx)
        val.extend(class_records[i] for i in val_idx)
        train.extend(class_records[i] for i in train_idx)

    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    return SplitRecords(train=train, val=val, test=test, class_names=class_names)


def save_splits(splits: SplitRecords, output_path: str | Path) -> None:
    payload = {
        "class_names": splits.class_names,
        "train": [asdict(r) for r in splits.train],
        "val": [asdict(r) for r in splits.val],
        "test": [asdict(r) for r in splits.test],
    }
    Path(output_path).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _load_image(path: str | Path, image_size: int) -> np.ndarray:
    with Image.open(path) as image:
        image = image.convert("RGB")
        if image.size != (image_size, image_size):
            image = image.resize((image_size, image_size), Image.Resampling.BILINEAR)
        return np.asarray(image, dtype=np.uint8)


def load_arrays(records: list[ImageRecord], image_size: int) -> DatasetArrays:
    images = np.stack([_load_image(r.path, image_size) for r in records], axis=0)
    labels = np.asarray([r.label for r in records], dtype=np.int64)
    paths = [r.path for r in records]
    x = images.astype(np.float32) / 255.0
    x = x.reshape(x.shape[0], -1)
    return DatasetArrays(x=x, y=labels, images_uint8=images, paths=paths)


def compute_channel_stats(images_uint8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = images_uint8.astype(np.float32) / 255.0
    mean = x.mean(axis=(0, 1, 2), keepdims=True)
    std = x.std(axis=(0, 1, 2), keepdims=True)
    std = np.maximum(std, 1e-6)
    return mean.astype(np.float32), std.astype(np.float32)


def apply_channel_standardization(
    arrays: DatasetArrays,
    mean: np.ndarray,
    std: np.ndarray,
) -> DatasetArrays:
    x = arrays.images_uint8.astype(np.float32) / 255.0
    x = (x - mean) / std
    x = x.reshape(x.shape[0], -1).astype(np.float32)
    return DatasetArrays(x=x, y=arrays.y, images_uint8=arrays.images_uint8, paths=arrays.paths)


def save_normalization(mean: np.ndarray, std: np.ndarray, output_path: str | Path) -> None:
    payload = {
        "mean_rgb": mean.reshape(-1).tolist(),
        "std_rgb": std.reshape(-1).tolist(),
    }
    Path(output_path).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def stratified_limit(
    arrays: DatasetArrays,
    max_samples: int | None,
    seed: int,
) -> DatasetArrays:
    if max_samples is None or max_samples <= 0 or max_samples >= len(arrays.y):
        return arrays

    rng = np.random.default_rng(seed)
    labels = np.unique(arrays.y)
    per_class = max(1, max_samples // len(labels))
    selected: list[int] = []
    for label in labels:
        idx = np.flatnonzero(arrays.y == label)
        rng.shuffle(idx)
        selected.extend(idx[:per_class].tolist())

    if len(selected) < max_samples:
        remaining = np.setdiff1d(np.arange(len(arrays.y)), np.asarray(selected), assume_unique=False)
        rng.shuffle(remaining)
        selected.extend(remaining[:max_samples - len(selected)].tolist())

    selected_idx = np.asarray(selected[:max_samples], dtype=np.int64)
    rng.shuffle(selected_idx)
    return DatasetArrays(
        x=arrays.x[selected_idx],
        y=arrays.y[selected_idx],
        images_uint8=arrays.images_uint8[selected_idx],
        paths=[arrays.paths[i] for i in selected_idx],
    )


def class_counts(records: Iterable[ImageRecord], class_names: list[str]) -> dict[str, int]:
    counts = {name: 0 for name in class_names}
    for record in records:
        counts[record.class_name] += 1
    return counts

