from __future__ import annotations

import json
from pathlib import Path


def write_requirements_checklist(path: str | Path) -> None:
    text = """# HW1 Requirements Checklist

- [x] Three-layer MLP classifier for EuroSAT_RGB land-cover image classification.
- [x] NumPy-only matrix computation; no PyTorch, TensorFlow, JAX, or autograd framework.
- [x] Manual forward pass, cross-entropy loss, and backpropagation gradients.
- [x] Code modules for data loading/preprocessing, model definition, training, testing/evaluation, and hyperparameter search.
- [x] Configurable hidden dimension and activation function: ReLU, Tanh, Sigmoid.
- [x] SGD optimizer, learning-rate decay, L2 weight decay, validation-set best checkpoint.
- [x] Hyperparameter search over learning rate, hidden size, activation, and regularization strength.
- [x] Independent test-set accuracy and confusion matrix output.
- [x] Training/validation loss curves and validation accuracy curve.
- [x] First-layer weight visualization restored to image space.
- [x] Misclassified test-image visualization and error-analysis JSON.
- [x] README includes dependencies, training/testing commands, and model-weight upload note.
"""
    Path(path).write_text(text, encoding="utf-8")


def write_report_summary(
    path: str | Path,
    run_dir: Path,
    config: dict,
    dataset_summary: dict,
    test_metrics: dict,
    top_search: list[dict],
    generated_files: dict[str, str],
) -> None:
    best_trial = top_search[0] if top_search else None
    lines = [
        "# Report Material Summary",
        "",
        "Copy the numbers and figures below into the final PDF report.",
        "",
        "## Dataset and Split",
        "",
        f"- Dataset root: `{dataset_summary['data_dir']}`",
        f"- Classes: {', '.join(dataset_summary['class_names'])}",
        f"- Train/Val/Test sizes: {dataset_summary['train_size']} / {dataset_summary['val_size']} / {dataset_summary['test_size']}",
        "",
        "## Model and Training",
        "",
        f"- Hidden dimension: {config['model']['hidden_dim']}",
        f"- Activation: {config['model']['activation']}",
        f"- Epochs: {config['training']['epochs']}",
        f"- Batch size: {config['training']['batch_size']}",
        f"- Initial learning rate: {config['training']['initial_lr']}",
        f"- LR decay: {config['training']['lr_decay']} every {config['training']['lr_decay_epochs']} epochs",
        f"- L2 weight decay: {config['training']['weight_decay']}",
        "",
        "## Hyperparameter Search",
        "",
    ]
    if best_trial:
        lines.extend([
            f"- Best trial: {best_trial['name']}",
            f"- Best validation accuracy: {best_trial['best_val_accuracy']:.4f}",
            f"- Best validation loss: {best_trial['best_val_loss']:.4f}",
            f"- Best search setting: hidden={best_trial['hidden_dim']}, activation={best_trial['activation']}, lr={best_trial['initial_lr']}, weight_decay={best_trial['weight_decay']}",
        ])
    else:
        lines.append("- Hyperparameter search was skipped.")

    lines.extend([
        "",
        "## Test Results",
        "",
        f"- Test accuracy: {test_metrics['test_accuracy']:.4f}",
        f"- Test loss: {test_metrics['test_loss']:.4f}",
        "",
        "## Generated Artifacts",
        "",
    ])
    for label, file_path in generated_files.items():
        lines.append(f"- {label}: `{file_path}`")
    lines.extend([
        "",
        "## Submission Links",
        "",
        "- Public GitHub Repo: see repository README",
        "- Model weight download URL: see repository README",
        "",
        f"Full run directory: `{run_dir}`",
    ])
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_run_manifest(path: str | Path, payload: dict) -> None:
    Path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
