from __future__ import annotations

import argparse
import copy
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from common import (
    LABEL_TO_INDEX,
    collect_image_samples,
    compute_binary_metrics,
    ensure_parent,
    find_best_threshold,
    format_auc_line,
    format_metric_line,
    label_summary,
    limit_samples_per_class,
    resolve_data_dir,
    save_json,
    seed_everything,
)
from deep_utils import build_model, build_transforms, class_names, FaceImageDataset, set_backbone_trainable


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train deep model for DEEP-FACE.")
    parser.add_argument("--data-dir", default=None, help="Path to deep_face. Default: ../deep_face")
    parser.add_argument(
        "--model",
        default="efficientnet_b0",
        choices=[
            "efficientnet_b0",
            "efficientnet_b3",
            "resnet18",
            "resnet50",
            "mobilenet_v3_small",
            "convnext_tiny",
            "custom_cnn",
        ],
    )
    parser.add_argument("--model-out", default=None)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--freeze-backbone-epochs", type=int, default=1)
    parser.add_argument("--max-train-samples", type=int, default=0, help="0 means use all images")
    parser.add_argument("--metrics-out", default=None)
    parser.add_argument("--no-pretrained", action="store_true", help="Do not use ImageNet pretrained weights")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.model_out is None:
        args.model_out = f"models/deep_{args.model}.pt"
    if args.metrics_out is None:
        if args.model == "efficientnet_b0":
            args.metrics_out = "results/deep_train_metrics.json"
        else:
            args.metrics_out = f"results/deep_{args.model}_train_metrics.json"
    if args.model == "custom_cnn" and args.freeze_backbone_epochs > 0:
        args.freeze_backbone_epochs = 0
    return args


def make_loader(samples, transform, batch_size: int, shuffle: bool, num_workers: int) -> DataLoader:
    dataset = FaceImageDataset(samples, transform=transform)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def split_samples(samples, val_ratio: float, seed: int):
    labels = np.asarray([label for _, label in samples])
    if val_ratio <= 0 or min((labels == 0).sum(), (labels == 1).sum()) < 2:
        return samples, []
    train_idx, val_idx = train_test_split(
        np.arange(len(samples)),
        test_size=val_ratio,
        random_state=seed,
        stratify=labels,
    )
    train_samples = [samples[int(i)] for i in train_idx]
    val_samples = [samples[int(i)] for i in val_idx]
    return train_samples, val_samples


def build_optimizer(model, lr: float, weight_decay: float):
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    return torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)


def train_one_epoch(model, loader, criterion, optimizer, device) -> tuple[float, float]:
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_count = 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        total_loss += float(loss.item()) * batch_size
        total_correct += int((logits.argmax(dim=1) == labels).sum().item())
        total_count += batch_size
    return total_loss / max(1, total_count), total_correct / max(1, total_count)


@torch.no_grad()
def predict_scores(model, loader, device):
    model.eval()
    all_labels = []
    all_scores = []
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        logits = model(images)
        probs = torch.softmax(logits, dim=1)[:, 1]
        all_scores.extend(probs.detach().cpu().numpy().tolist())
        all_labels.extend(labels.numpy().astype(int).tolist())
    return np.asarray(all_labels, dtype=np.int64), np.asarray(all_scores, dtype=np.float32)


@torch.no_grad()
def evaluate(model, loader, device, threshold: float = 0.5) -> dict[str, float]:
    labels, scores = predict_scores(model, loader, device)
    return compute_binary_metrics(labels, scores, threshold=threshold)


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)

    data_dir = resolve_data_dir(args.data_dir)
    samples = collect_image_samples(data_dir, "Train")
    samples = limit_samples_per_class(samples, args.max_train_samples, args.seed)
    train_samples, val_samples = split_samples(samples, args.val_ratio, args.seed)

    print(f"Data directory: {data_dir}")
    print(f"All training samples: {label_summary(samples)}")
    print(f"Train split: {label_summary(train_samples)}")
    if val_samples:
        print(f"Validation split: {label_summary(val_samples)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_pretrained = not args.no_pretrained and args.model != "custom_cnn"
    print(f"Device: {device}")
    print(f"Model: {args.model}, pretrained={use_pretrained}")
    if args.model == "custom_cnn":
        print("custom_cnn uses random initialization; ImageNet pretrained weights are not used.")

    train_loader = make_loader(
        train_samples,
        build_transforms(args.image_size, train=True, model_name=args.model),
        args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )
    val_loader = None
    if val_samples:
        val_loader = make_loader(
            val_samples,
            build_transforms(args.image_size, train=False, model_name=args.model),
            args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
        )

    model = build_model(args.model, num_classes=2, pretrained=use_pretrained).to(device)
    if args.freeze_backbone_epochs > 0:
        set_backbone_trainable(model, args.model, trainable=False)
        print(f"Backbone frozen for first {args.freeze_backbone_epochs} epoch(s)")

    train_labels = np.asarray([label for _, label in train_samples], dtype=np.int64)
    counts = np.bincount(train_labels, minlength=2).astype(np.float32)
    class_weights = counts.sum() / np.maximum(counts, 1.0)
    class_weights = class_weights / class_weights.mean()
    criterion = torch.nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32, device=device))
    optimizer = build_optimizer(model, args.lr, args.weight_decay)

    best_metric = -1.0
    best_state = copy.deepcopy(model.state_dict())
    best_threshold = 0.5
    best_threshold_metrics = None
    history = []

    for epoch in range(1, args.epochs + 1):
        if epoch == args.freeze_backbone_epochs + 1 and args.freeze_backbone_epochs > 0:
            set_backbone_trainable(model, args.model, trainable=True)
            optimizer = build_optimizer(model, args.lr * 0.5, args.weight_decay)
            print("Backbone unfrozen")

        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        row = {"epoch": epoch, "train_loss": train_loss, "train_accuracy": train_acc}

        if val_loader is not None:
            val_labels, val_scores = predict_scores(model, val_loader, device)
            val_metrics = compute_binary_metrics(val_labels, val_scores, threshold=0.5)
            val_threshold, val_threshold_metrics = find_best_threshold(val_labels, val_scores, metric="f1")
            row.update({f"val_{k}": v for k, v in val_metrics.items()})
            row["val_best_threshold"] = val_threshold
            row.update({f"val_best_threshold_{k}": v for k, v in val_threshold_metrics.items()})
            score = val_metrics["auc"] if val_metrics["auc"] == val_metrics["auc"] else val_metrics["f1"]
            if score > best_metric:
                best_metric = score
                best_state = copy.deepcopy(model.state_dict())
                best_threshold = val_threshold
                best_threshold_metrics = val_threshold_metrics
            print(
                f"Epoch {epoch:02d}/{args.epochs}: "
                f"loss={train_loss:.4f}, train_acc={train_acc:.4f}, "
                f"val {format_auc_line(val_metrics)} {format_metric_line(val_metrics)} "
                f"best_thr={val_threshold:.4f}, best_thr_f1={val_threshold_metrics['f1'] * 100:.2f}%"
            )
        else:
            best_state = copy.deepcopy(model.state_dict())
            print(f"Epoch {epoch:02d}/{args.epochs}: loss={train_loss:.4f}, train_acc={train_acc:.4f}")
        history.append(row)

    model.load_state_dict(best_state)
    model_path = Path(args.model_out)
    ensure_parent(model_path)
    torch.save(
        {
            "model_name": args.model,
            "state_dict": model.state_dict(),
            "image_size": args.image_size,
            "label_to_index": LABEL_TO_INDEX,
            "class_names": class_names(),
            "pretrained_requested": use_pretrained,
            "decision_threshold": best_threshold,
            "threshold_source": "internal validation best F1",
            "threshold_metrics": best_threshold_metrics,
            "trained_at": datetime.now().isoformat(timespec="seconds"),
            "history": history,
        },
        model_path,
    )
    print(f"Saved deep model to {model_path}")

    save_json(
        Path(args.metrics_out),
        {
            "model_path": str(model_path),
            "data_dir": str(data_dir),
            "samples": len(samples),
            "model": args.model,
            "image_size": args.image_size,
            "history": history,
        },
    )


if __name__ == "__main__":
    main()
