from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from tqdm import tqdm

from .data import DatasetArrays
from .metrics import accuracy
from .model import MLPClassifier, cross_entropy


def current_lr(initial_lr: float, decay: float, decay_epochs: int, epoch: int) -> float:
    if decay_epochs <= 0:
        return initial_lr
    return float(initial_lr * (decay ** ((epoch - 1) // decay_epochs)))


def iterate_minibatches(
    x: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    rng: np.random.Generator,
):
    indices = rng.permutation(len(y))
    for start in range(0, len(indices), batch_size):
        batch_idx = indices[start:start + batch_size]
        yield x[batch_idx], y[batch_idx]


def evaluate(
    model: MLPClassifier,
    data: DatasetArrays,
    batch_size: int,
) -> dict[str, float]:
    probs = model.predict_proba(data.x, batch_size=batch_size)
    y_pred = probs.argmax(axis=1)
    return {
        "loss": cross_entropy(probs, data.y),
        "accuracy": accuracy(data.y, y_pred),
    }


def train_model(
    train_data: DatasetArrays,
    val_data: DatasetArrays,
    input_dim: int,
    num_classes: int,
    config: dict,
    output_dir: str | Path,
    seed: int,
    progress: bool = True,
) -> tuple[MLPClassifier, list[dict[str, float]]]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    model = MLPClassifier(
        input_dim=input_dim,
        hidden_dim=int(config["hidden_dim"]),
        num_classes=num_classes,
        activation=str(config["activation"]),
        seed=seed,
    )
    rng = np.random.default_rng(seed)

    epochs = int(config["epochs"])
    batch_size = int(config["batch_size"])
    initial_lr = float(config["initial_lr"])
    lr_decay = float(config["lr_decay"])
    lr_decay_epochs = int(config["lr_decay_epochs"])
    weight_decay = float(config["weight_decay"])
    patience = int(config.get("early_stopping_patience", 0))

    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    stale_epochs = 0
    history: list[dict[str, float]] = []
    iterator = range(1, epochs + 1)
    if progress:
        iterator = tqdm(iterator, desc=f"train h={config['hidden_dim']} {config['activation']}")

    for epoch in iterator:
        lr = current_lr(initial_lr, lr_decay, lr_decay_epochs, epoch)
        train_losses = []
        for xb, yb in iterate_minibatches(train_data.x, train_data.y, batch_size, rng):
            loss, grads = model.loss_and_grads(xb, yb, weight_decay=weight_decay)
            train_losses.append(loss)
            for key, grad in grads.items():
                model.params[key] -= lr * grad

        train_eval = evaluate(model, train_data, batch_size=batch_size * 2)
        val_eval = evaluate(model, val_data, batch_size=batch_size * 2)
        row = {
            "epoch": float(epoch),
            "learning_rate": lr,
            "batch_train_loss": float(np.mean(train_losses)),
            "train_loss": train_eval["loss"],
            "train_accuracy": train_eval["accuracy"],
            "val_loss": val_eval["loss"],
            "val_accuracy": val_eval["accuracy"],
        }
        history.append(row)

        improved = (
            val_eval["accuracy"] > best_val_acc
            or (
                np.isclose(val_eval["accuracy"], best_val_acc)
                and val_eval["loss"] < best_val_loss
            )
        )
        if improved:
            best_val_acc = val_eval["accuracy"]
            best_val_loss = val_eval["loss"]
            best_epoch = epoch
            stale_epochs = 0
            model.save(output / "best_model.npz", metadata={
                "best_epoch": best_epoch,
                "best_val_accuracy": best_val_acc,
                "best_val_loss": best_val_loss,
            })
        else:
            stale_epochs += 1

        if progress and hasattr(iterator, "set_postfix"):
            iterator.set_postfix({
                "train_acc": f"{train_eval['accuracy']:.3f}",
                "val_acc": f"{val_eval['accuracy']:.3f}",
                "lr": f"{lr:.4f}",
            })

        if patience > 0 and stale_epochs >= patience:
            break

    best_model = MLPClassifier.load(output / "best_model.npz")
    write_history_csv(history, output / "history.csv")
    summary = {
        "best_epoch": best_epoch,
        "best_val_accuracy": best_val_acc,
        "best_val_loss": best_val_loss,
        "completed_epochs": len(history),
        "config": config,
    }
    (output / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return best_model, history


def write_history_csv(history: list[dict[str, float]], path: str | Path) -> None:
    if not history:
        return
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)

