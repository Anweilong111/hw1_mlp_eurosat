from __future__ import annotations

import csv
import json
from pathlib import Path

from .data import DatasetArrays, stratified_limit
from .train import train_model


def run_hyperparameter_search(
    train_data: DatasetArrays,
    val_data: DatasetArrays,
    input_dim: int,
    num_classes: int,
    search_config: dict,
    output_dir: str | Path,
    seed: int,
) -> list[dict]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    search_train = stratified_limit(train_data, search_config.get("max_train_samples"), seed)
    search_val = stratified_limit(val_data, search_config.get("max_val_samples"), seed + 1)
    results: list[dict] = []
    for trial_idx, trial in enumerate(search_config["trials"], start=1):
        trial_name = trial.get("name", f"trial_{trial_idx:02d}")
        trial_dir = output / f"{trial_idx:02d}_{trial_name}"
        config = {
            "hidden_dim": int(trial["hidden_dim"]),
            "activation": str(trial["activation"]),
            "epochs": int(search_config["epochs"]),
            "batch_size": int(search_config["batch_size"]),
            "initial_lr": float(trial["initial_lr"]),
            "lr_decay": float(search_config["lr_decay"]),
            "lr_decay_epochs": int(search_config["lr_decay_epochs"]),
            "weight_decay": float(trial["weight_decay"]),
            "early_stopping_patience": 0,
        }
        _, history = train_model(
            search_train,
            search_val,
            input_dim=input_dim,
            num_classes=num_classes,
            config=config,
            output_dir=trial_dir,
            seed=seed + trial_idx,
            progress=True,
        )
        best = max(history, key=lambda row: (row["val_accuracy"], -row["val_loss"]))
        result = {
            "trial": trial_idx,
            "name": trial_name,
            "hidden_dim": config["hidden_dim"],
            "activation": config["activation"],
            "initial_lr": config["initial_lr"],
            "weight_decay": config["weight_decay"],
            "best_epoch": int(best["epoch"]),
            "best_val_accuracy": float(best["val_accuracy"]),
            "best_val_loss": float(best["val_loss"]),
            "best_train_accuracy": float(best["train_accuracy"]),
            "trial_dir": str(trial_dir),
        }
        results.append(result)

    results.sort(key=lambda item: (item["best_val_accuracy"], -item["best_val_loss"]), reverse=True)
    save_search_results(results, output / "hyperparameter_search.csv", output / "hyperparameter_search.json")
    return results


def save_search_results(results: list[dict], csv_path: str | Path, json_path: str | Path) -> None:
    Path(json_path).write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    if not results:
        return
    with Path(csv_path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

