from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from skimage.feature import hog, local_binary_pattern
from skimage.filters import sobel


DEFAULT_TRADITIONAL_IMAGE_SIZE = 96


def load_rgb_image(path: Path, image_size: int) -> np.ndarray:
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        img = img.resize((image_size, image_size), Image.Resampling.BILINEAR)
        return np.asarray(img, dtype=np.float32) / 255.0


def rgb_to_gray(rgb: np.ndarray) -> np.ndarray:
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def extract_handcrafted_features(path: Path, image_size: int = DEFAULT_TRADITIONAL_IMAGE_SIZE) -> np.ndarray:
    rgb = load_rgb_image(path, image_size)
    gray = rgb_to_gray(rgb)

    hog_features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    ).astype(np.float32)

    lbp = local_binary_pattern((gray * 255).astype(np.uint8), P=8, R=1, method="uniform")
    lbp_hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, 11), range=(0, 10), density=True)
    lbp_hist = lbp_hist.astype(np.float32)

    color_hists = []
    for channel in range(3):
        hist, _ = np.histogram(rgb[..., channel].ravel(), bins=32, range=(0.0, 1.0), density=True)
        color_hists.append(hist.astype(np.float32))

    edge = sobel(gray).astype(np.float32)
    stats = np.array(
        [
            gray.mean(),
            gray.std(),
            edge.mean(),
            edge.std(),
            rgb[..., 0].mean(),
            rgb[..., 1].mean(),
            rgb[..., 2].mean(),
            rgb[..., 0].std(),
            rgb[..., 1].std(),
            rgb[..., 2].std(),
        ],
        dtype=np.float32,
    )

    return np.concatenate([hog_features, lbp_hist, *color_hists, stats]).astype(np.float32)


def extract_feature_matrix(
    samples: list[tuple[Path, int]],
    image_size: int = DEFAULT_TRADITIONAL_IMAGE_SIZE,
    log_every: int = 500,
) -> tuple[np.ndarray, np.ndarray, list[Path]]:
    features: list[np.ndarray] = []
    labels: list[int] = []
    bad_files: list[Path] = []

    for idx, (path, label) in enumerate(samples, start=1):
        try:
            features.append(extract_handcrafted_features(path, image_size=image_size))
            labels.append(int(label))
        except Exception as exc:
            bad_files.append(path)
            print(f"[warning] Skip unreadable image: {path} ({exc})")
        if log_every > 0 and idx % log_every == 0:
            print(f"Extracted features for {idx}/{len(samples)} images")

    if not features:
        raise RuntimeError("No valid images could be converted into features")
    return np.vstack(features).astype(np.float32), np.asarray(labels, dtype=np.int64), bad_files
