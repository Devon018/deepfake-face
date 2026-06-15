from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageOps
import torch
import torch.nn as nn

from common import INDEX_TO_LABEL


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class FaceImageDataset:
    def __init__(self, samples: list[tuple[Path, int]], transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, label = self.samples[index]
        with Image.open(path) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, int(label)


class CustomCNN(nn.Module):
    def __init__(self, num_classes: int = 2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Dropout(p=0.1),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Dropout(p=0.2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Dropout(p=0.3),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Dropout(p=0.4),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 16 * 16, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def build_transforms(image_size: int, train: bool, model_name: str | None = None):
    from torchvision import transforms

    if train:
        if model_name == "custom_cnn":
            return transforms.Compose(
                [
                    transforms.RandomResizedCrop(image_size, scale=(0.75, 1.0)),
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.RandomAffine(
                        degrees=20,
                        translate=(0.1, 0.1),
                        shear=10,
                        scale=(0.8, 1.2),
                    ),
                    transforms.ColorJitter(brightness=(0.8, 1.2), contrast=0.15, saturation=0.1),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
                ]
            )
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(image_size, scale=(0.72, 1.0), ratio=(0.9, 1.1)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.08, hue=0.02),
                transforms.RandomRotation(degrees=5),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize(int(image_size * 1.15)),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def build_model(model_name: str, num_classes: int = 2, pretrained: bool = False):
    from torchvision import models

    if model_name == "custom_cnn":
        if pretrained:
            print("[info] custom_cnn uses random initialization; pretrained weights are ignored.")
        return CustomCNN(num_classes=num_classes)

    weights = None
    if pretrained:
        try:
            if model_name == "efficientnet_b0":
                weights = models.EfficientNet_B0_Weights.DEFAULT
            elif model_name == "efficientnet_b3":
                weights = models.EfficientNet_B3_Weights.DEFAULT
            elif model_name == "resnet18":
                weights = models.ResNet18_Weights.DEFAULT
            elif model_name == "resnet50":
                weights = models.ResNet50_Weights.DEFAULT
            elif model_name == "mobilenet_v3_small":
                weights = models.MobileNet_V3_Small_Weights.DEFAULT
            elif model_name == "convnext_tiny":
                weights = models.ConvNeXt_Tiny_Weights.DEFAULT
        except AttributeError:
            weights = None

    try:
        if model_name == "efficientnet_b0":
            model = models.efficientnet_b0(weights=weights)
            in_features = model.classifier[1].in_features
            model.classifier[1] = nn.Linear(in_features, num_classes)
        elif model_name == "efficientnet_b3":
            model = models.efficientnet_b3(weights=weights)
            in_features = model.classifier[1].in_features
            model.classifier[1] = nn.Linear(in_features, num_classes)
        elif model_name == "resnet18":
            model = models.resnet18(weights=weights)
            model.fc = nn.Linear(model.fc.in_features, num_classes)
        elif model_name == "resnet50":
            model = models.resnet50(weights=weights)
            model.fc = nn.Linear(model.fc.in_features, num_classes)
        elif model_name == "mobilenet_v3_small":
            model = models.mobilenet_v3_small(weights=weights)
            in_features = model.classifier[3].in_features
            model.classifier[3] = nn.Linear(in_features, num_classes)
        elif model_name == "convnext_tiny":
            model = models.convnext_tiny(weights=weights)
            in_features = model.classifier[2].in_features
            model.classifier[2] = nn.Linear(in_features, num_classes)
        else:
            raise ValueError(
                "Unsupported model. Choose one of: efficientnet_b0, efficientnet_b3, "
                "resnet18, resnet50, mobilenet_v3_small, convnext_tiny, custom_cnn"
            )
    except Exception as exc:
        if not pretrained:
            raise
        print(f"[warning] Could not load pretrained weights ({exc}). Falling back to random init.")
        return build_model(model_name, num_classes=num_classes, pretrained=False)
    return model


def set_backbone_trainable(model, model_name: str, trainable: bool) -> None:
    modules = []
    if model_name in {"efficientnet_b0", "efficientnet_b3", "mobilenet_v3_small", "convnext_tiny", "custom_cnn"}:
        modules = [model.features]
    elif model_name in {"resnet18", "resnet50"}:
        modules = [model.conv1, model.bn1, model.layer1, model.layer2, model.layer3, model.layer4]
    for module in modules:
        for param in module.parameters():
            param.requires_grad = trainable


def class_names() -> list[str]:
    return [INDEX_TO_LABEL[0], INDEX_TO_LABEL[1]]
