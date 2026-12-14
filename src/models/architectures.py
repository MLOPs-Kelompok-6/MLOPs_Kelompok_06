"""Tiga arsitektur: Simple CNN (baseline), MobileNetV2, EfficientNet-B0."""
from __future__ import annotations

from torch import nn
from torchvision import models

ARCHS = ("simple_cnn", "mobilenet_v2", "efficientnet_b0")


class SimpleCNN(nn.Module):
    def __init__(self, num_classes: int = 3, dropout: float = 0.3):
        super().__init__()

        def block(i: int, o: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True), nn.MaxPool2d(2)
            )

        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, 128))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(128, num_classes))

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))


def build_model(arch: str, num_classes: int = 3, pretrained: bool = True, dropout: float = 0.2,
                freeze_backbone: bool = False) -> nn.Module:
    if arch == "simple_cnn":
        return SimpleCNN(num_classes, dropout)
    if arch == "mobilenet_v2":
        weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v2(weights=weights)
    elif arch == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
    else:
        raise ValueError(f"arsitektur tidak dikenal: {arch} (pilihan: {ARCHS})")
    in_features = model.classifier[-1].in_features
    model.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, num_classes))
    if freeze_backbone:
        for p in model.features.parameters():
            p.requires_grad = False
    return model


def set_train_mode(model: nn.Module, arch: str, freeze_backbone: bool) -> None:
    """model.train(), tetapi backbone yang dibekukan tetap eval agar statistik BatchNorm tidak berubah."""
    model.train()
    if freeze_backbone and arch != "simple_cnn":
        model.features.eval()
