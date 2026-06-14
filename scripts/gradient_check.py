from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.model import MLPClassifier  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Finite-difference gradient check for the NumPy MLP.")
    parser.add_argument("--output", default=str(PROJECT_ROOT / "gradient_check_summary.json"))
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--samples-per-param", type=int, default=8)
    parser.add_argument("--epsilon", type=float, default=1e-4)
    parser.add_argument("--tolerance", type=float, default=5e-2)
    return parser.parse_args()


def loss_only(model: MLPClassifier, x: np.ndarray, y: np.ndarray, weight_decay: float) -> float:
    loss, _ = model.loss_and_grads(x, y, weight_decay=weight_decay)
    return loss


def check_activation(
    activation: str,
    seed: int,
    samples_per_param: int,
    epsilon: float,
    weight_decay: float,
) -> dict:
    rng = np.random.default_rng(seed)
    model = MLPClassifier(
        input_dim=7,
        hidden_dim=5,
        num_classes=3,
        activation=activation,
        seed=seed,
    )
    for key in model.params:
        model.params[key] = model.params[key].astype(np.float64)

    x = rng.normal(0.0, 0.7, size=(6, 7)).astype(np.float64)
    y = np.asarray([0, 1, 2, 1, 0, 2], dtype=np.int64)
    _, grads = model.loss_and_grads(x, y, weight_decay=weight_decay)

    checks = []
    max_relative_error = 0.0
    max_absolute_error = 0.0
    for param_name, values in model.params.items():
        flat_size = values.size
        count = min(samples_per_param, flat_size)
        indices = rng.choice(flat_size, size=count, replace=False)
        for flat_index in indices:
            original = float(values.flat[flat_index])
            values.flat[flat_index] = original + epsilon
            loss_plus = loss_only(model, x, y, weight_decay)
            values.flat[flat_index] = original - epsilon
            loss_minus = loss_only(model, x, y, weight_decay)
            values.flat[flat_index] = original

            numerical = (loss_plus - loss_minus) / (2.0 * epsilon)
            analytical = float(grads[param_name].flat[flat_index])
            absolute_error = abs(numerical - analytical)
            relative_error = absolute_error / max(1e-8, abs(numerical) + abs(analytical))
            max_absolute_error = max(max_absolute_error, absolute_error)
            max_relative_error = max(max_relative_error, relative_error)
            checks.append({
                "param": param_name,
                "flat_index": int(flat_index),
                "numerical": numerical,
                "analytical": analytical,
                "absolute_error": absolute_error,
                "relative_error": relative_error,
            })

    return {
        "activation": activation,
        "max_absolute_error": max_absolute_error,
        "max_relative_error": max_relative_error,
        "checks": checks,
    }


def main() -> int:
    args = parse_args()
    activations = ["tanh", "sigmoid", "relu"]
    results = [
        check_activation(
            activation=activation,
            seed=args.seed + idx,
            samples_per_param=args.samples_per_param,
            epsilon=args.epsilon,
            weight_decay=1e-3,
        )
        for idx, activation in enumerate(activations)
    ]
    max_relative_error = max(item["max_relative_error"] for item in results)
    max_absolute_error = max(item["max_absolute_error"] for item in results)
    payload = {
        "status": "ok" if max_relative_error <= args.tolerance else "failed",
        "tolerance": args.tolerance,
        "epsilon": args.epsilon,
        "max_relative_error": max_relative_error,
        "max_absolute_error": max_absolute_error,
        "results": results,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0 if payload["status"] == "ok" else 2


if __name__ == "__main__":
    raise SystemExit(main())

