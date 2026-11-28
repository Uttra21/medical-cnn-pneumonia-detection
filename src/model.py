"""Model definitions and inference helpers shared by predict.py and the ONNX export.

The architectures must match the notebook, otherwise checkpoints will not load.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms

IMAGE_SIZE = 224
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
CLASSES = ["NORMAL", "PNEUMONIA"]


class CustomCNN(nn.Module):
    def __init__(self, num_classes: int = 2):
        super().__init__()
        def block(cin, cout):
            return [nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout),
                    nn.ReLU(inplace=True), nn.MaxPool2d(2)]
        self.features = nn.Sequential(*block(3, 32), *block(32, 64), *block(64, 128),
                                      *block(128, 256), nn.AdaptiveAvgPool2d((1, 1)))
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(0.4), nn.Linear(256, num_classes))

    def forward(self, x):
        return self.classifier(self.features(x))


def build_resnet18(pretrained: bool = False, num_classes: int = 2) -> nn.Module:
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    net = models.resnet18(weights=weights)
    net.fc = nn.Linear(net.fc.in_features, num_classes)
    return net


def build_model(arch: str, pretrained: bool = False) -> nn.Module:
    if arch == "custom_cnn":
        return CustomCNN()
    if arch == "resnet18":
        return build_resnet18(pretrained)
    raise ValueError(f"Unknown architecture: {arch}")


class ResNetWithCAM(nn.Module):
    """ResNet-18 that also returns a class activation map for PNEUMONIA.

    ResNet-18 ends in global average pooling followed by one linear layer, so
    the class activation map (fc weights applied to the last feature maps)
    equals Grad-CAM for that layer up to a constant, and needs no gradients.
    That lets the browser demo show heatmaps from a plain forward pass.
    """

    def __init__(self, net: nn.Module, target_class: int = 1):
        super().__init__()
        self.net = net
        self.target_class = target_class

    def forward(self, x):
        n = self.net
        f = n.layer4(n.layer3(n.layer2(n.layer1(n.maxpool(n.relu(n.bn1(n.conv1(x))))))))
        logits = n.fc(torch.flatten(n.avgpool(f), 1))
        w = n.fc.weight[self.target_class].view(1, -1, 1, 1)
        cam = F.relu((f * w).sum(dim=1))          # (B, 7, 7)
        return logits, cam


CACHE_SIZE = 256


def preprocess(image: Image.Image, image_size: int = IMAGE_SIZE) -> Image.Image:
    """Same steps as the notebook: grayscale, resize to 256x256, then to the model size."""
    g = image.convert("L").resize((CACHE_SIZE, CACHE_SIZE), Image.BILINEAR)
    return g.resize((image_size, image_size), Image.BILINEAR).convert("RGB")


def eval_transform(image_size: int = IMAGE_SIZE):
    return transforms.Compose([
        transforms.Lambda(lambda im: preprocess(im, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def load_model(checkpoint_path: str | Path, device="cpu"):
    """Load a checkpoint saved by the notebook. Returns (model, meta)."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    arch = ckpt.get("arch", "resnet18")
    model = build_model(arch).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    meta = {
        "arch": arch,
        "image_size": int(ckpt.get("image_size", IMAGE_SIZE)),
        "threshold": float(ckpt.get("threshold", 0.5)),
    }
    return model, meta


@torch.no_grad()
def predict(model, image: Image.Image, meta: dict, device="cpu", with_cam: bool = False):
    """Return P(pneumonia), the label, and optionally a CAM heatmap (0-1, image size)."""
    x = eval_transform(meta["image_size"])(image.convert("RGB")).unsqueeze(0).to(device)
    if with_cam and meta["arch"] == "resnet18":
        logits, cam = ResNetWithCAM(model)(x)
        cam = F.interpolate(cam[:, None], size=image.size[::-1], mode="bilinear", align_corners=False)[0, 0]
        cam = (cam / (cam.max() + 1e-8)).cpu().numpy()
    else:
        logits, cam = model(x), None
    p = float(torch.softmax(logits, 1)[0, 1])
    return {
        "pneumonia_probability": p,
        "label": CLASSES[int(p >= meta["threshold"])],
        "threshold": meta["threshold"],
        "cam": cam,
    }


def overlay_cam(image: Image.Image, cam: np.ndarray, alpha: float = 0.45) -> Image.Image:
    """Blend a 0-1 heatmap over the image using a simple blue-to-red colour map."""
    import matplotlib.cm as cm
    heat = (cm.jet(cam)[..., :3] * 255).astype(np.uint8)
    base = np.asarray(image.convert("RGB"), dtype=np.float32)
    a = (alpha * cam[..., None]).clip(0, 1)
    return Image.fromarray((base * (1 - a) + heat * a).astype(np.uint8))
