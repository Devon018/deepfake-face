from __future__ import annotations

import argparse
from pathlib import Path

import joblib

from common import (
    collect_image_samples,
    compute_binary_metrics,
    format_auc_line,
    format_metric_line,
    label_summary,
    resolve_data_dir,
    save_json,
)
from features import extract_feature_matrix


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test traditional ML model for DEEP-FACE.")
    parser.add_argument("--data-dir", default=None, help="Path to deep_face. Default: ../deep_face")
    parser.add_argument("--model-in", default="models/traditional_hog_lbp_svm.joblib")
    parser.add_argument("--metrics-out", default="results/traditional_test_metrics.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = resolve_data_dir(args.data_dir)
    model_path = Path(args.model_in)
    if not model_path.exists():
        raise FileNotFoundError(f"Missing model file {model_path}. Run python train1.py first.")

    payload = joblib.load(model_path)
    model = payload["model"]
    image_size = int(payload.get("image_size", 96))

    samples = collect_image_samples(data_dir, "Test")
    print(f"Data directory: {data_dir}")
    print(f"Test samples: {label_summary(samples)}")

    x_test, y_test, bad_files = extract_feature_matrix(samples, image_size=image_size)
    if bad_files:
        print(f"Skipped unreadable images: {len(bad_files)}")

    scores = model.decision_function(x_test)
    metrics = compute_binary_metrics(y_test, scores, threshold=0.0)

    print(format_auc_line(metrics))
    print(format_metric_line(metrics))
    save_json(
        Path(args.metrics_out),
        {
            "model_path": str(model_path),
            "data_dir": str(data_dir),
            "samples": len(samples),
            "bad_files": len(bad_files),
            "metrics": metrics,
        },
    )


if __name__ == "__main__":
    main()
