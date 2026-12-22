"""Inference with the two submitted DINOv2-S/14 classifiers."""

from pathlib import Path

from PIL import Image
import timm
import torch
from torch import nn
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ("basophil", "eosinophil", "erythroblast", "ig", "lymphocyte",
           "monocyte", "neutrophil", "platelet")
MODELS = ("clean", "robust")
EPS = ("0.5", "1", "2", "4", "8")
EXTENSIONS = {".jpg", ".jpeg", ".bmp", ".png", ".tif", ".tiff"}
NORMALIZE = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])


def rgb224(path):
    with Image.open(path) as source:
        rgb = source.convert("RGB")
        if rgb.size != (224, 224):
            rgb = rgb.resize((224, 224), Image.Resampling.BILINEAR)
        return rgb


class CellClassifier(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        self.backbone = timm.create_model("vit_small_patch14_dinov2.lvd142m",
                                          pretrained=pretrained, num_classes=0, img_size=224)
        self.head = nn.Linear(self.backbone.num_features, len(CLASSES))

    def forward(self, images):
        return self.head(self.backbone(images))


def load_models(weights, device):
    models = {}
    for name in MODELS:
        path = Path(weights) / f"{name}_model.pth"
        state = torch.load(path, weights_only=True, map_location="cpu")
        model = CellClassifier()
        model.load_state_dict(state.get("model_state_dict", state), strict=True)
        models[name] = model.eval().to(device)
    return models


def labeled_files(folder):
    folder = Path(folder)
    dirs = {p.name for p in folder.iterdir() if p.is_dir() and not p.name.startswith(".")}
    if dirs != set(CLASSES):
        raise ValueError(f"Unexpected classes in {folder}: {sorted(dirs)}")
    samples = []
    for index, name in enumerate(CLASSES):
        files = sorted(p for p in (folder / name).rglob("*") if p.suffix.lower() in EXTENSIONS and p.is_file())
        if not files:
            raise ValueError(f"Empty class: {folder / name}")
        samples.extend((p, index) for p in files)
    return samples
