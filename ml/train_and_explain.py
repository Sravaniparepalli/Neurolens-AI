#!/usr/bin/env python3
"""
NeuroLens AI baseline training & Grad-CAM explainability module.
Supports ResNet-50 or EfficientNet-B0 with transfer learning and temperature calibration.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import numpy as np


def build_classifier(backbone: str = "resnet50", num_classes: int = 1, pretrained: bool = True):
    import torch.nn as nn
    from torchvision import models

    if backbone == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        model = models.resnet50(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(in_features, num_classes))
        target_layer = model.layer4[-1]
    elif backbone == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
        target_layer = model.features[-1]
    else:
        raise ValueError(f"Unsupported backbone: {backbone}")
    return model, target_layer


def compute_gradcam_overlay(model, target_layer, input_tensor) -> np.ndarray:
    """Compute a normalized [0, 1] Grad-CAM heatmap for a single 1x3xHxW slice tensor."""
    import torch
    import torch.nn.functional as F

    activations = []
    gradients = []

    def fwd_hook(_m, _inp, out):
        activations.append(out.detach())

    def bwd_hook(_m, _gin, gout):
        gradients.append(gout[0].detach())

    h1 = target_layer.register_forward_hook(fwd_hook)
    h2 = target_layer.register_full_backward_hook(bwd_hook)
    try:
        model.zero_grad()
        logits = model(input_tensor)
        score = logits.squeeze()
        score.backward()
        act = activations[0][0]
        grad = gradients[0][0]
        weights = grad.mean(dim=(1, 2), keepdim=True)
        cam = F.relu((weights * act).sum(dim=0, keepdim=True)).unsqueeze(0)
        cam = F.interpolate(cam, size=input_tensor.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam_np = cam.cpu().numpy()
        cam_np = (cam_np - cam_np.min()) / (cam_np.max() - cam_np.min() + 1e-8)
        return cam_np
    finally:
        h1.remove()
        h2.remove()


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Simple post-hoc temperature scaling grid search on validation split."""
    best_t, best_nll = 1.0, float("inf")
    for t in np.linspace(0.5, 3.0, 51):
        p = 1.0 / (1.0 + np.exp(-logits / t))
        p = np.clip(p, 1e-7, 1.0 - 1e-7)
        nll = -np.mean(labels * np.log(p) + (1.0 - labels) * np.log(1.0 - p))
        if nll < best_nll:
            best_nll, best_t = nll, float(t)
    return round(best_t, 3)


def main() -> None:
    ap = argparse.ArgumentParser(description="NeuroLens AI ResNet-50 / EfficientNet-B0 builder")
    ap.add_argument("--backbone", choices=["resnet50", "efficientnet_b0"], default="resnet50")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("./artifacts/model_info.txt"))
    args = ap.parse_args()

    if args.dry_run:
        print(f"Dry run OK: configured {args.backbone} with temperature scaling + Grad-CAM.")
        return

    model, _ = build_classifier(args.backbone, pretrained=False)
    params = sum(p.numel() for p in model.parameters())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(f"backbone={args.backbone}\nparams={params}\n", encoding="utf-8")
    print(f"Initialized {args.backbone} ({params:,} params). Connect Day 1 split_manifest.csv to start training.")


if __name__ == "__main__":
    main()
