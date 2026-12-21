"""Yardımcı dedektörler: Community Forensics ViT-S/384 ve iki 2026 sürümü (MIT)."""
import timm
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

from .features import ROOT

SOURCES = {
    "base": ("OwensLab/commfor-model-384", "6076002bf0d9dd37537f965ee2f06f826c333b61"),
    "frontier": ("Thermostatic/community-forensics-frontier-detector-2026-08", "16db135220b318d811b207db576d90368980b595"),
    "lowq": ("Thermostatic/community-forensics-low-quality-detector-2026-08", "6fca3e7f4365363ee5c0fdb1a17d73917d54413d"),
}


def load_detectors(device):
    models = []
    for name, (repo, revision) in SOURCES.items():
        path = ROOT / "external_data" / "detectors" / f"{name}.safetensors"
        if not path.exists():
            path = hf_hub_download(repo, "model.safetensors", revision=revision)
        state = {k.removeprefix("vit."): v.float() for k, v in load_file(path).items()}
        model = timm.create_model("vit_small_patch16_384", num_classes=1)
        model.load_state_dict(state, strict=True)
        models.append(model.to(device).eval().requires_grad_(False))
    return models


def detector_view(image):
    x = TF.resize(image, 440, InterpolationMode.BILINEAR, antialias=True)
    x = TF.to_tensor(TF.center_crop(x, [384, 384]))
    return TF.normalize(x, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


@torch.inference_mode()
def detector_logits(models, batch):
    """[B, 3, 384, 384] -> [B, 3] ham logit"""
    batch = batch.to(next(models[0].parameters()).device)
    with torch.autocast(batch.device.type, enabled=batch.device.type == "cuda"):
        return torch.cat([m(batch) for m in models], dim=1).float()
