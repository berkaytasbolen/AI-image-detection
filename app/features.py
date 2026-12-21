"""Donmuş ConvNeXt-XXL gövdesi: yükleme, ön işleme ve özellik çıkarma."""
from pathlib import Path

import timm
import torch
from huggingface_hub import hf_hub_download
from PIL import Image, ImageOps
from torchvision.transforms import functional as TF

ROOT = Path(__file__).resolve().parent.parent
BACKBONE_REPO = "laion/CLIP-convnext_xxlarge-laion2B-s34B-b82K-augreg-soup"
BACKBONE_REVISION = "9f3e8ee3f383c672388d9178afe70af9e63ac9df"
HEAD_FILE = ROOT / "models" / "head.json"

CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
CLIP_STD = [0.26862954, 0.26130258, 0.27577711]
PREFIX = "visual.trunk."


def load_state():
    """Resmî, önceden eğitilmiş ağırlıklar (MIT). Yoksa Hugging Face'ten iner (4,8 GB).

    outputs/checkpoint-*.pth kullanılmaz: gövdesi rastgele başlatılmış hâlde kaydedilmiş.
    """
    path = hf_hub_download(BACKBONE_REPO, "open_clip_pytorch_model.bin", revision=BACKBONE_REVISION)
    # mmap: dosyanın tamamı RAM'e alınmaz.
    return torch.load(path, map_location="cpu", mmap=True, weights_only=True)


def load_backbone(state, device):
    trunk = {k[len(PREFIX):]: v for k, v in state.items() if k.startswith(PREFIX)}
    with torch.device("meta"):
        model = timm.create_model("convnext_xxlarge", num_classes=0)
    model.load_state_dict(trunk, strict=True, assign=True)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    return model.to(device=device, dtype=dtype).eval().requires_grad_(False)


def open_rgb(file):
    image = ImageOps.exif_transpose(Image.open(file))
    if image.mode in ("RGBA", "LA", "P"):
        rgba = image.convert("RGBA")
        image = Image.new("RGB", rgba.size, "white")
        image.paste(rgba, mask=rgba.getchannel("A"))
    return image.convert("RGB")


def preprocess(image):
    """Eğitimdekiyle aynı: en-boy oranına bakmadan 256x256."""
    x = TF.resize(TF.to_tensor(image), [256, 256], antialias=True)
    return TF.normalize(x, CLIP_MEAN, CLIP_STD)


def native_size(size):
    w, h = size
    s = max(1, 256 / min(w, h))
    return max(256, round(w * s)), max(256, round(h * s))


def crop_origins(w, h):
    # Köşeler kenardan içeride alınır; kenar boşluğu ve çerçeveler daha az etkiler.
    xs = (round((w - 256) * .15), round((w - 256) * .85))
    ys = (round((h - 256) * .15), round((h - 256) * .85))
    return [(x, y) for y in ys for x in xs] + [((w - 256) // 2, (h - 256) // 2)]


def crop_boxes(size):
    """Kesitlerin görsele oranla (0-1) x0, y0, x1, y1 kutuları."""
    w, h = native_size(size)
    return [(x / w, y / h, (x + 256) / w, (y + 256) / h) for x, y in crop_origins(w, h)]


def make_views(image):
    """[6, 3, 256, 256]: bütün görsel + doğal çözünürlükte dört köşe ve orta kesit."""
    whole = preprocess(image)
    size = native_size(image.size)
    if size != image.size:
        image = image.resize(size, Image.BICUBIC)
    crops = [TF.normalize(TF.to_tensor(image.crop((x, y, x + 256, y + 256))), CLIP_MEAN, CLIP_STD)
             for x, y in crop_origins(*size)]
    return torch.stack([whole, *crops])


@torch.inference_mode()
def embed_views(backbone, views, maps=False):
    """Görünüm başına [3. aşama (1536) + son aşama (3072)], her parça ayrı normalize.

    maps=True ise uzamsal ortalaması bu vektörü veren haritalar da döner.
    """
    p = next(backbone.parameters())
    x = backbone.stem(views.to(p.device, p.dtype))
    stages = []
    for stage in backbone.stages:
        x = stage(x)
        stages.append(x)
    pooled, scaled = [], []
    for m in (stages[2].float(), backbone.head.norm(backbone.norm_pre(x)).float()):
        avg = m.mean(dim=(2, 3))
        norm = avg.norm(dim=1, keepdim=True)
        pooled.append(avg / norm)
        scaled.append(m / norm[:, :, None, None] if maps else None)
    out = torch.cat(pooled, dim=1)
    return (out, *scaled) if maps else out
