from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from common import (
    LABEL_TO_INDEX,
    collect_image_samples,
    compute_binary_metrics,
    ensure_parent,
    format_auc_line,
    format_metric_line,
    label_summary,
    limit_samples_per_class,
    resolve_data_dir,
    save_json,
    seed_everything,
)
from features import DEFAULT_TRADITIONAL_IMAGE_SIZE, extract_feature_matrix


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train traditional ML model for DEEP-FACE.")
    parser.add_argument("--data-dir", default=None, help="Path to deep_face. Default: ../deep_face")
    parser.add_argument("--model-out", default="models/traditional_hog_lbp_svm.joblib")
    parser.add_argument("--image-size", type=int, default=DEFAULT_TRADITIONAL_IMAGE_SIZE)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--max-train-samples", type=int, default=0, help="0 means use all images")
    parser.add_argument("--metrics-out", default="results/traditional_train_metrics.json")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)

    data_dir = resolve_data_dir(args.data_dir)
    samples = collect_image_samples(data_dir, "Train")
    samples = limit_samples_per_class(samples, args.max_train_samples, args.seed)

    print(f"Data directory: {data_dir}")
    print(f"Training samples: {label_summary(samples)}")
    print("Feature set: HOG + uniform LBP + RGB histograms + intensity/edge statistics")

    x, y, bad_files = extract_feature_matrix(samples, image_size=args.image_size)
    print(f"Feature matrix: {x.shape}")
    if bad_files:
        print(f"Skipped unreadable images: {len(bad_files)}")

    use_val = args.val_ratio > 0 and min((y == 0).sum(), (y == 1).sum()) >= 2
    if use_val:
        x_train, x_val, y_train, y_val = train_test_split(
            x,
            y,
            test_size=args.val_ratio,
            random_state=args.seed,
            stratify=y,
        )
    else:
        x_train, y_train = x, y
        x_val, y_val = None, None

    model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                LinearSVC(C=1.0, class_weight="balanced", max_iter=10000, random_state=args.seed),
            ),
        ]
    )
    print("Training LinearSVC...")
    model.fit(x_train, y_train)

    train_scores = model.decision_function(x_train)
    train_metrics = compute_binary_metrics(y_train, train_scores, threshold=0.0)
    print("Train:", format_auc_line(train_metrics), format_metric_line(train_metrics))

    val_metrics = None
    if x_val is not None:
        val_scores = model.decision_function(x_val)
        val_metrics = compute_binary_metrics(y_val, val_scores, threshold=0.0)
        print("Validation:", format_auc_line(val_metrics), format_metric_line(val_metrics))

    model_path = Path(args.model_out)
    ensure_parent(model_path)
    joblib.dump(
        {
            "model": model,
            "image_size": args.image_size,
            "label_to_index": LABEL_TO_INDEX,
            "feature_version": "hog_lbp_color_stats_v1",
            "trained_at": datetime.now().isoformat(timespec="seconds"),
            "train_metrics": train_metrics,
            "val_metrics": val_metrics,
        },
        model_path,
    )
    print(f"Saved traditional model to {model_path}")

    save_json(
        Path(args.metrics_out),
        {
            "model_path": str(model_path),
            "data_dir": str(data_dir),
            "samples": len(samples),
            "bad_files": len(bad_files),
            "train_metrics": train_metrics,
            "val_metrics": val_metrics,
        },
    )


if __name__ == "__main__":
    main()
