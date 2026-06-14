from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def _ensure_parent(path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)


def _normalize_image(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    lo = np.percentile(x, 1)
    hi = np.percentile(x, 99)
    if hi <= lo:
        lo = float(x.min())
        hi = float(x.max())
    if hi <= lo:
        return np.zeros_like(x, dtype=np.float32)
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0)


def plot_training_curves(history: list[dict[str, float]], output_path: str | Path) -> None:
    _ensure_parent(output_path)
    epochs = [int(row["epoch"]) for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), dpi=150)
    axes[0].plot(epochs, [row["train_loss"] for row in history], label="Train Loss")
    axes[0].plot(epochs, [row["val_loss"] for row in history], label="Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, [row["train_accuracy"] for row in history], label="Train Accuracy")
    axes[1].plot(epochs, [row["val_accuracy"] for row in history], label="Validation Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def plot_confusion_matrix(matrix: np.ndarray, class_names: list[str], output_path: str | Path) -> None:
    _ensure_parent(output_path)
    fig, ax = plt.subplots(figsize=(9, 8), dpi=150)
    im = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(class_names, fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Test Confusion Matrix")
    threshold = matrix.max() * 0.55 if matrix.size else 0
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            color = "white" if matrix[i, j] > threshold else "black"
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center", color=color, fontsize=7)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def plot_hyperparameter_search(results: list[dict], output_path: str | Path) -> None:
    if not results:
        return
    _ensure_parent(output_path)
    labels = [r["name"] for r in results]
    values = [r["best_val_accuracy"] for r in results]
    fig, ax = plt.subplots(figsize=(10, 4), dpi=150)
    ax.bar(np.arange(len(results)), values, color="#4477aa")
    ax.set_xticks(np.arange(len(results)))
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Best Validation Accuracy")
    ax.set_title("Hyperparameter Search")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def plot_first_layer_weights(
    w1: np.ndarray,
    image_size: int,
    output_path: str | Path,
    max_units: int = 36,
) -> None:
    _ensure_parent(output_path)
    norms = np.linalg.norm(w1, axis=0)
    unit_indices = np.argsort(norms)[::-1][:max_units]
    cols = 6
    rows = int(np.ceil(len(unit_indices) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2, rows * 2), dpi=150)
    axes = np.asarray(axes).reshape(-1)
    for ax, unit_idx in zip(axes, unit_indices):
        image = w1[:, unit_idx].reshape(image_size, image_size, 3)
        ax.imshow(_normalize_image(image))
        ax.set_title(f"Hidden {unit_idx}", fontsize=8)
        ax.axis("off")
    for ax in axes[len(unit_indices):]:
        ax.axis("off")
    fig.suptitle("First-Layer Hidden Unit Weights")
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def plot_class_weight_maps(
    w1: np.ndarray,
    w2: np.ndarray,
    class_names: list[str],
    image_size: int,
    output_path: str | Path,
) -> None:
    _ensure_parent(output_path)
    class_maps = w1 @ w2
    cols = 5
    rows = int(np.ceil(len(class_names) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.2, rows * 2.2), dpi=150)
    axes = np.asarray(axes).reshape(-1)
    for idx, name in enumerate(class_names):
        image = class_maps[:, idx].reshape(image_size, image_size, 3)
        axes[idx].imshow(_normalize_image(image))
        axes[idx].set_title(name, fontsize=8)
        axes[idx].axis("off")
    for ax in axes[len(class_names):]:
        ax.axis("off")
    fig.suptitle("Input-Space Class Weight Maps (W1 x W2)")
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def plot_error_examples(
    images_uint8: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    paths: list[str],
    class_names: list[str],
    output_path: str | Path,
    max_examples: int = 24,
) -> list[dict[str, str]]:
    _ensure_parent(output_path)
    wrong = np.flatnonzero(y_true != y_pred)[:max_examples]
    examples: list[dict[str, str]] = []
    if len(wrong) == 0:
        fig, ax = plt.subplots(figsize=(6, 3), dpi=150)
        ax.text(0.5, 0.5, "No misclassified test examples.", ha="center", va="center")
        ax.axis("off")
        fig.tight_layout()
        fig.savefig(output_path)
        plt.close(fig)
        return examples

    cols = 6
    rows = int(np.ceil(len(wrong) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.1, rows * 2.2), dpi=150)
    axes = np.asarray(axes).reshape(-1)
    for ax, idx in zip(axes, wrong):
        ax.imshow(images_uint8[idx])
        true_name = class_names[int(y_true[idx])]
        pred_name = class_names[int(y_pred[idx])]
        ax.set_title(f"T:{true_name}\nP:{pred_name}", fontsize=7)
        ax.axis("off")
        examples.append({
            "path": paths[int(idx)],
            "true": true_name,
            "predicted": pred_name,
        })
    for ax in axes[len(wrong):]:
        ax.axis("off")
    fig.suptitle("Misclassified Test Examples")
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return examples
