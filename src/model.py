from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


ArrayDict = dict[str, np.ndarray]


@dataclass
class ForwardCache:
    x: np.ndarray
    z1: np.ndarray
    a1: np.ndarray
    logits: np.ndarray
    probs: np.ndarray


class MLPClassifier:
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_classes: int,
        activation: str,
        seed: int,
    ) -> None:
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.activation = activation.lower()
        if self.activation not in {"relu", "sigmoid", "tanh"}:
            raise ValueError(f"Unsupported activation: {activation}")

        rng = np.random.default_rng(seed)
        if self.activation == "relu":
            w1_scale = np.sqrt(2.0 / input_dim)
        else:
            w1_scale = np.sqrt(1.0 / input_dim)
        w2_scale = np.sqrt(1.0 / hidden_dim)

        self.params: ArrayDict = {
            "W1": rng.normal(0.0, w1_scale, size=(input_dim, hidden_dim)).astype(np.float32),
            "b1": np.zeros(hidden_dim, dtype=np.float32),
            "W2": rng.normal(0.0, w2_scale, size=(hidden_dim, num_classes)).astype(np.float32),
            "b2": np.zeros(num_classes, dtype=np.float32),
        }

    def _activate(self, z: np.ndarray) -> np.ndarray:
        if self.activation == "relu":
            return np.maximum(z, 0.0)
        if self.activation == "sigmoid":
            z = np.clip(z, -50.0, 50.0)
            return 1.0 / (1.0 + np.exp(-z))
        return np.tanh(z)

    def _activation_grad(self, z: np.ndarray, activated: np.ndarray) -> np.ndarray:
        if self.activation == "relu":
            return (z > 0.0).astype(np.float32)
        if self.activation == "sigmoid":
            return activated * (1.0 - activated)
        return 1.0 - activated * activated

    def forward(self, x: np.ndarray) -> ForwardCache:
        z1 = x @ self.params["W1"] + self.params["b1"]
        a1 = self._activate(z1)
        logits = a1 @ self.params["W2"] + self.params["b2"]
        probs = softmax(logits)
        return ForwardCache(x=x, z1=z1, a1=a1, logits=logits, probs=probs)

    def loss_and_grads(
        self,
        x: np.ndarray,
        y: np.ndarray,
        weight_decay: float,
    ) -> tuple[float, ArrayDict]:
        cache = self.forward(x)
        n = x.shape[0]
        data_loss = cross_entropy(cache.probs, y)
        reg_loss = 0.5 * weight_decay * (
            np.sum(self.params["W1"] * self.params["W1"]) +
            np.sum(self.params["W2"] * self.params["W2"])
        )
        loss = float(data_loss + reg_loss)

        dlogits = cache.probs.copy()
        dlogits[np.arange(n), y] -= 1.0
        dlogits /= n

        grads: ArrayDict = {}
        grads["W2"] = cache.a1.T @ dlogits + weight_decay * self.params["W2"]
        grads["b2"] = dlogits.sum(axis=0)
        da1 = dlogits @ self.params["W2"].T
        dz1 = da1 * self._activation_grad(cache.z1, cache.a1)
        grads["W1"] = cache.x.T @ dz1 + weight_decay * self.params["W1"]
        grads["b1"] = dz1.sum(axis=0)

        for key in grads:
            grads[key] = grads[key].astype(np.float32, copy=False)
        return loss, grads

    def predict_proba(self, x: np.ndarray, batch_size: int = 1024) -> np.ndarray:
        chunks = []
        for start in range(0, len(x), batch_size):
            chunks.append(self.forward(x[start:start + batch_size]).probs)
        return np.concatenate(chunks, axis=0)

    def predict(self, x: np.ndarray, batch_size: int = 1024) -> np.ndarray:
        return self.predict_proba(x, batch_size=batch_size).argmax(axis=1)

    def save(self, path: str | Path, metadata: dict[str, str | int | float]) -> None:
        payload = {**self.params}
        payload.update({
            "input_dim": np.asarray(self.input_dim),
            "hidden_dim": np.asarray(self.hidden_dim),
            "num_classes": np.asarray(self.num_classes),
            "activation": np.asarray(self.activation),
            "metadata": np.asarray(str(metadata)),
        })
        np.savez_compressed(path, **payload)

    @classmethod
    def load(cls, path: str | Path) -> "MLPClassifier":
        data = np.load(path, allow_pickle=True)
        model = cls(
            input_dim=int(data["input_dim"]),
            hidden_dim=int(data["hidden_dim"]),
            num_classes=int(data["num_classes"]),
            activation=str(data["activation"]),
            seed=0,
        )
        model.params = {
            "W1": data["W1"].astype(np.float32),
            "b1": data["b1"].astype(np.float32),
            "W2": data["W2"].astype(np.float32),
            "b2": data["b2"].astype(np.float32),
        }
        return model


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def cross_entropy(probs: np.ndarray, y: np.ndarray) -> float:
    eps = 1e-12
    correct = probs[np.arange(len(y)), y]
    return float(-np.mean(np.log(np.maximum(correct, eps))))

