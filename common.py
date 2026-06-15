from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Iterable


LABEL_TO_INDEX = {"Fake": 0, "Real": 1}
INDEX_TO_LABEL = {0: "Fake", 1: "Real"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def project_dir() -> Path:
    return Path(__file__).resolve().parent


def resolve_data_dir(value: str | None = None) -> Path:
    if value:
        return Path(value).expanduser().resolve()
    env_value = os.environ.get("DEEP_FACE_DIR")
    if env_value:
        return Path(env_value).expanduser().resolve()
    return (project_dir().parent / "deep_face").resolve()


def collect_image_samples(data_dir: Path, split: str) -> list[tuple[Path, int]]:
    split_dir = data_dir / split
    if not split_dir.exists():
        raise FileNotFoundError(
            f"Missing {split_dir}. Expected data layout: ../deep_face/{split}/Real "
            f"and ../deep_face/{split}/Fake"
        )

    samples: list[tuple[Path, int]] = []
    missing: list[Path] = []
    for class_name, label in LABEL_TO_INDEX.items():
        class_dir = split_dir / class_name
        if not class_dir.exists():
            missing.append(class_dir)
            continue
        for path in sorted(class_dir.rglob("*")):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                samples.append((path, label))

    if missing:
        raise FileNotFoundError("Missing class directories: " + ", ".join(str(p) for p in missing))
    if not samples:
        raise RuntimeError(f"No image files found under {split_dir}")
    return samples


def label_summary(samples: Iterable[tuple[Path, int]]) -> str:
    counts = {0: 0, 1: 0}
    for _, label in samples:
        counts[int(label)] = counts.get(int(label), 0) + 1
    return f"Fake={counts.get(0, 0)}, Real={counts.get(1, 0)}, Total={sum(counts.values())}"


def limit_samples_per_class(
    samples: list[tuple[Path, int]], max_samples: int, seed: int
) -> list[tuple[Path, int]]:
    if max_samples <= 0 or len(samples) <= max_samples:
        return samples
    rng = random.Random(seed)
    by_class: dict[int, list[tuple[Path, int]]] = {0: [], 1: []}
    for sample in samples:
        by_class[int(sample[1])].append(sample)
    for class_samples in by_class.values():
        rng.shuffle(class_samples)

    per_class = max(1, max_samples // max(1, len(by_class)))
    limited: list[tuple[Path, int]] = []
    for label in sorted(by_class):
        limited.extend(by_class[label][:per_class])
    if len(limited) < max_samples:
        rest = [s for label in sorted(by_class) for s in by_class[label][per_class:]]
        rng.shuffle(rest)
        limited.extend(rest[: max_samples - len(limited)])
    rng.shuffle(limited)
    return limited


def seed_everything(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except Exception:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def compute_binary_metrics(y_true, positive_scores, threshold: float = 0.5) -> dict[str, float]:
    import numpy as np
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

    y_true = np.asarray(y_true).astype(int)
    positive_scores = np.asarray(positive_scores, dtype=float)
    y_pred = (positive_scores >= threshold).astype(int)

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    try:
        metrics["auc"] = float(roc_auc_score(y_true, positive_scores))
    except ValueError:
        metrics["auc"] = float("nan")
    return metrics


def find_best_threshold(y_true, positive_scores, metric: str = "f1") -> tuple[float, dict[str, float]]:
    import numpy as np

    y_true = np.asarray(y_true).astype(int)
    positive_scores = np.asarray(positive_scores, dtype=float)
    if positive_scores.size == 0:
        raise ValueError("Cannot find a threshold for empty scores")

    candidates = np.unique(positive_scores)
    if candidates.size > 1000:
        candidates = np.quantile(positive_scores, np.linspace(0.0, 1.0, 1001))
        candidates = np.unique(candidates)
    candidates = np.concatenate(
        [
            [float(positive_scores.min()) - 1e-6],
            candidates.astype(float),
            [float(positive_scores.max()) + 1e-6],
        ]
    )

    best_threshold = 0.5
    best_metrics = compute_binary_metrics(y_true, positive_scores, threshold=best_threshold)
    best_score = best_metrics.get(metric, best_metrics["f1"])
    for threshold in candidates:
        metrics = compute_binary_metrics(y_true, positive_scores, threshold=float(threshold))
        score = metrics.get(metric, metrics["f1"])
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)
            best_metrics = metrics
    return best_threshold, best_metrics


def format_metric_line(metrics: dict[str, float]) -> str:
    return f"Accuracy {metrics['accuracy'] * 100:.2f}%. F1 {metrics['f1'] * 100:.2f}%."


def format_auc_line(metrics: dict[str, float]) -> str:
    auc = metrics.get("auc")
    if auc != auc:
        return "AUC nan."
    return f"AUC {auc * 100:.2f}%."


def save_json(path: Path, payload: dict) -> None:
    ensure_parent(path)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, sort_keys=True)


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)
