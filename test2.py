from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from common import (
    collect_image_samples,
    compute_binary_metrics,
    format_auc_line,
    format_metric_line,
    label_summary,
    resolve_data_dir,
    save_json,
)
from deep_utils import FaceImageDataset, build_model, build_transforms


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test deep model for DEEP-FACE.")
    parser.add_argument("--data-dir", default=None, help="Path to deep_face. Default: ../deep_face")
    parser.add_argument(
        "--model-in",
        nargs="+",
        default=None,
        help="One or more checkpoint paths. Multiple paths are averaged as an ensemble.",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--metrics-out", default="results/deep_test_metrics.json")
    parser.add_argument("--threshold", type=float, default=None, help="Override checkpoint threshold")
    parser.add_argument("--tta", action="store_true", help="Enable horizontal flip test-time augmentation")
    return parser.parse_args()


@torch.no_grad()
def predict_scores(model, loader, device, use_tta: bool) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    labels_out = []
    scores_out = []
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        logits = model(images)
        if use_tta:
            logits = (logits + model(torch.flip(images, dims=[3]))) / 2.0
        scores = torch.softmax(logits, dim=1)[:, 1]
        scores_out.extend(scores.detach().cpu().numpy().tolist())
        labels_out.extend(labels.numpy().astype(int).tolist())
    return np.asarray(labels_out, dtype=np.int64), np.asarray(scores_out, dtype=np.float32)


def main() -> None:
    args = parse_args()
    data_dir = resolve_data_dir(args.data_dir)
    if args.model_in is None:
        candidate_paths = [
            Path("models/deep_efficientnet_b0.pt"),
            Path("models/deep_convnext_tiny.pt"),
            Path("models/deep_efficientnet_b3.pt"),
        ]
        model_paths = [path for path in candidate_paths if path.exists()]
        if not model_paths:
            model_paths = [Path("models/deep_efficientnet_b0.pt")]
    else:
        model_paths = [Path(p) for p in args.model_in]
    for model_path in model_paths:
        if not model_path.exists():
            raise FileNotFoundError(f"Missing model file {model_path}. Run python train2.py first.")
    checkpoints = [torch.load(model_path, map_location="cpu") for model_path in model_paths]
    thresholds = [float(checkpoint.get("decision_threshold", 0.5)) for checkpoint in checkpoints]
    threshold = float(args.threshold if args.threshold is not None else sum(thresholds) / len(thresholds))

    samples = collect_image_samples(data_dir, "Test")
    print(f"Data directory: {data_dir}")
    print(f"Test samples: {label_summary(samples)}")
    use_tta = args.tta

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_scores = []
    y_true = None
    model_summaries = []
    for model_path, checkpoint in zip(model_paths, checkpoints):
        model_name = checkpoint["model_name"]
        image_size = int(checkpoint.get("image_size", 224))
        model_summaries.append(f"{model_path}:{model_name}@{image_size}")
        loader = DataLoader(
            FaceImageDataset(samples, transform=build_transforms(image_size, train=False, model_name=model_name)),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=torch.cuda.is_available(),
        )
        model = build_model(model_name, num_classes=2, pretrained=False)
        model.load_state_dict(checkpoint["state_dict"])
        model.to(device)
        labels, scores = predict_scores(model, loader, device, use_tta=use_tta)
        if y_true is None:
            y_true = labels
        elif not np.array_equal(y_true, labels):
            raise RuntimeError("Label order changed between ensemble members")
        all_scores.append(scores)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    scores = np.mean(np.vstack(all_scores), axis=0)
    print(f"Model(s): {', '.join(model_summaries)}")
    print(f"Threshold={threshold:.4f}, tta={use_tta}, ensemble_size={len(model_paths)}")
    metrics = compute_binary_metrics(y_true, scores, threshold=threshold)

    print(format_auc_line(metrics))
    print(format_metric_line(metrics))
    save_json(
        Path(args.metrics_out),
        {
            "model_path": str(model_paths[0]) if len(model_paths) == 1 else [str(p) for p in model_paths],
            "data_dir": str(data_dir),
            "samples": len(samples),
            "threshold": threshold,
            "tta": use_tta,
            "ensemble_size": len(model_paths),
            "metrics": metrics,
        },
    )


if __name__ == "__main__":
    main()
