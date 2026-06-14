from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from .data import (
    apply_channel_standardization,
    class_counts,
    compute_channel_stats,
    discover_images,
    load_arrays,
    save_normalization,
    save_splits,
    stratified_split,
)
from .metrics import accuracy, confusion_matrix, per_class_report, save_json, top_confusions
from .model import cross_entropy
from .reporting import save_run_manifest, write_report_summary, write_requirements_checklist
from .search import run_hyperparameter_search
from .train import train_model


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="NumPy MLP for EuroSAT_RGB HW1")
    parser.add_argument("--data-dir", default=str(PROJECT_ROOT.parent / "EuroSAT_RGB"))
    parser.add_argument("--output-dir", default=str(PROJECT_ROOT / "results"))
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "final.json"))
    parser.add_argument("--search-config", default=str(PROJECT_ROOT / "configs" / "search.json"))
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--skip-search", action="store_true")
    return parser.parse_args()


def load_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def merge_final_config(base: dict, best_trial: dict | None) -> dict:
    config = json.loads(json.dumps(base))
    if best_trial and config.get("search", {}).get("use_best_search_params", True):
        config["model"]["hidden_dim"] = int(best_trial["hidden_dim"])
        config["model"]["activation"] = str(best_trial["activation"])
        config["training"]["initial_lr"] = float(best_trial["initial_lr"])
        config["training"]["weight_decay"] = float(best_trial["weight_decay"])
    return config


def main() -> None:
    args = parse_args()
    config = load_json(args.config)
    search_config = load_json(args.search_config)
    seed = args.seed if args.seed is not None else int(config["seed"])

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = args.run_name or f"eurosat_mlp_{timestamp}"
    run_dir = Path(args.output_dir) / run_name
    artifacts_dir = run_dir / "artifacts"
    final_dir = run_dir / "final_model"
    search_dir = run_dir / "hyperparameter_search"
    run_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    search_dir.mkdir(parents=True, exist_ok=True)

    write_requirements_checklist(run_dir / "requirements_checklist.md")

    records, class_names = discover_images(args.data_dir)
    splits = stratified_split(
        records,
        class_names,
        val_ratio=float(config["split"]["val_ratio"]),
        test_ratio=float(config["split"]["test_ratio"]),
        seed=seed,
    )
    save_splits(splits, run_dir / "splits.json")

    print("Loading images...")
    train_raw = load_arrays(splits.train, image_size=args.image_size)
    val_raw = load_arrays(splits.val, image_size=args.image_size)
    test_raw = load_arrays(splits.test, image_size=args.image_size)
    mean, std = compute_channel_stats(train_raw.images_uint8)
    save_normalization(mean, std, run_dir / "normalization.json")
    train_data = apply_channel_standardization(train_raw, mean, std)
    val_data = apply_channel_standardization(val_raw, mean, std)
    test_data = apply_channel_standardization(test_raw, mean, std)

    dataset_summary = {
        "data_dir": str(Path(args.data_dir).resolve()),
        "class_names": class_names,
        "total_size": len(records),
        "train_size": len(train_data.y),
        "val_size": len(val_data.y),
        "test_size": len(test_data.y),
        "train_counts": class_counts(splits.train, class_names),
        "val_counts": class_counts(splits.val, class_names),
        "test_counts": class_counts(splits.test, class_names),
        "image_size": args.image_size,
        "input_dim": train_data.x.shape[1],
    }
    save_json(run_dir / "dataset_summary.json", dataset_summary)

    search_results: list[dict] = []
    do_search = bool(config.get("search", {}).get("enabled", True)) and not args.skip_search
    if do_search:
        from .visualize import plot_hyperparameter_search

        print("Running hyperparameter search...")
        search_results = run_hyperparameter_search(
            train_data,
            val_data,
            input_dim=train_data.x.shape[1],
            num_classes=len(class_names),
            search_config=search_config,
            output_dir=search_dir,
            seed=seed,
        )
        plot_hyperparameter_search(search_results, artifacts_dir / "hyperparameter_search.png")
    else:
        save_json(search_dir / "hyperparameter_search.json", [])
        (search_dir / "hyperparameter_search.csv").write_text("trial,name,best_val_accuracy,best_val_loss\n", encoding="utf-8")

    final_config = merge_final_config(config, search_results[0] if search_results else None)
    final_train_config = {
        "hidden_dim": int(final_config["model"]["hidden_dim"]),
        "activation": str(final_config["model"]["activation"]),
        "epochs": int(final_config["training"]["epochs"]),
        "batch_size": int(final_config["training"]["batch_size"]),
        "initial_lr": float(final_config["training"]["initial_lr"]),
        "lr_decay": float(final_config["training"]["lr_decay"]),
        "lr_decay_epochs": int(final_config["training"]["lr_decay_epochs"]),
        "weight_decay": float(final_config["training"]["weight_decay"]),
        "early_stopping_patience": int(final_config["training"].get("early_stopping_patience", 0)),
    }
    save_json(run_dir / "final_config.json", final_config)

    print("Training final model...")
    model, history = train_model(
        train_data,
        val_data,
        input_dim=train_data.x.shape[1],
        num_classes=len(class_names),
        config=final_train_config,
        output_dir=final_dir,
        seed=seed + 1000,
        progress=True,
    )

    print("Evaluating on independent test split...")
    probs = model.predict_proba(test_data.x, batch_size=final_train_config["batch_size"] * 2)
    y_pred = probs.argmax(axis=1)
    test_loss = cross_entropy(probs, test_data.y)
    test_acc = accuracy(test_data.y, y_pred)
    matrix = confusion_matrix(test_data.y, y_pred, len(class_names))
    class_report = per_class_report(test_data.y, y_pred, class_names)
    confusions = top_confusions(matrix, class_names)
    test_metrics = {
        "test_loss": test_loss,
        "test_accuracy": test_acc,
        "per_class_report": class_report,
        "top_confusions": confusions,
    }
    save_json(run_dir / "test_metrics.json", test_metrics)
    np.savetxt(run_dir / "confusion_matrix.csv", matrix, fmt="%d", delimiter=",")

    from .visualize import (
        plot_class_weight_maps,
        plot_confusion_matrix,
        plot_error_examples,
        plot_first_layer_weights,
        plot_training_curves,
    )

    plot_training_curves(history, artifacts_dir / "training_curves.png")
    plot_confusion_matrix(matrix, class_names, artifacts_dir / "confusion_matrix.png")
    plot_first_layer_weights(model.params["W1"], args.image_size, artifacts_dir / "first_layer_weights.png")
    plot_class_weight_maps(
        model.params["W1"],
        model.params["W2"],
        class_names,
        args.image_size,
        artifacts_dir / "class_weight_maps.png",
    )
    error_examples = plot_error_examples(
        test_raw.images_uint8,
        test_data.y,
        y_pred,
        test_data.paths,
        class_names,
        artifacts_dir / "error_examples.png",
    )
    save_json(run_dir / "error_analysis.json", {
        "examples": error_examples,
        "top_confusions": confusions,
        "notes_for_report": [
            "Use error_examples.png to select visual examples for the PDF report.",
            "Use top_confusions to discuss visually similar land-cover types.",
        ],
    })

    generated_files = {
        "Best model weights": str(final_dir / "best_model.npz"),
        "Training curves": str(artifacts_dir / "training_curves.png"),
        "Confusion matrix": str(artifacts_dir / "confusion_matrix.png"),
        "First-layer weights": str(artifacts_dir / "first_layer_weights.png"),
        "Class weight maps": str(artifacts_dir / "class_weight_maps.png"),
        "Error examples": str(artifacts_dir / "error_examples.png"),
        "Hyperparameter search table": str(search_dir / "hyperparameter_search.csv"),
        "Test metrics": str(run_dir / "test_metrics.json"),
    }
    write_report_summary(
        run_dir / "report_material_summary.md",
        run_dir=run_dir,
        config=final_config,
        dataset_summary=dataset_summary,
        test_metrics=test_metrics,
        top_search=search_results,
        generated_files=generated_files,
    )
    save_run_manifest(run_dir / "run_manifest.json", {
        "run_dir": str(run_dir),
        "data_dir": str(Path(args.data_dir).resolve()),
        "seed": seed,
        "dataset": dataset_summary,
        "test_accuracy": test_acc,
        "test_loss": test_loss,
        "generated_files": generated_files,
    })
    print(f"Done. Run directory: {run_dir}")
    print(f"Test accuracy: {test_acc:.4f}")


if __name__ == "__main__":
    main()
