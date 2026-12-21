import json
import time

import torch
import torch.nn.functional as F

from .detectors import detector_logits, detector_view, load_detectors
from .features import HEAD_FILE, ROOT, crop_boxes, embed_views, load_backbone, load_state, make_views

MID = 1536
WIDTH = MID + 3072
GRID = 16
SCREEN_MIN = 0.5


class Detector:
    """ConvNeXt + doğrusal sınıflandırıcı ile üç yardımcı dedektörün birleşimi (bkz. train_head.py)."""

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        head = json.loads(HEAD_FILE.read_text(encoding="utf-8"))
        weight = torch.tensor(head["weight"], device=self.device)
        self.whole, self.crops, self.bias = weight[:WIDTH], weight[WIDTH:], head["bias"]
        self.stack_weight = torch.tensor(head["stack"]["weight"])
        self.stack_bias = head["stack"]["bias"]
        self.thresholds = head["thresholds"]
        self.metrics = head["metrics"]
        self.kind = KindHead(self.device)
        self.backbone = load_backbone(load_state(), self.device)
        self.detectors = load_detectors(self.device)

    @torch.inference_mode()
    def predict(self, image):
        start = time.perf_counter()
        pooled, mid, top = embed_views(self.backbone, make_views(image), maps=True)
        own = pooled[0] @ self.whole + pooled[1:].mean(0) @ self.crops + self.bias
        logits = torch.cat([own[None].cpu(), detector_logits(self.detectors, detector_view(image)[None])[0].cpu()])
        score = torch.sigmoid(logits @ self.stack_weight + self.stack_bias).item()
        lo, hi = self.thresholds
        if self.kind.screen(pooled[0, MID:]) > SCREEN_MIN:
            verdict = "notphoto"
        else:
            verdict = "real" if score < lo else "ai" if score > hi else "unsure"
        return {
            "score": score,
            "verdict": verdict,
            "thresholds": self.thresholds,
            "heatmap": self.heatmap(image.size, mid, top),
            "elapsed_ms": round((time.perf_counter() - start) * 1000),
        }

    def heatmap(self, size, mid, top):
        """ConvNeXt sınıflandırıcısı doğrusal olduğundan her bölgenin katkısı ayrıştırılabilir."""
        def local(view, w):
            m = torch.einsum("c,chw->hw", w[:MID], mid[view])
            t = torch.einsum("c,chw->hw", w[MID:], top[view])
            return m + F.interpolate(t[None, None], m.shape, mode="nearest")[0, 0]

        def fit(x, shape):
            return F.interpolate(x[None, None], shape, mode="area")[0, 0]

        heat = fit(local(0, self.whole), (GRID, GRID))
        boxes = crop_boxes(size)
        for i, (x0, y0, x1, y1) in enumerate(boxes, start=1):
            c0, r0 = int(x0 * GRID), int(y0 * GRID)
            c1, r1 = max(c0 + 1, round(x1 * GRID)), max(r0 + 1, round(y1 * GRID))
            part = fit(local(i, self.crops), (r1 - r0, c1 - c0))
            heat[r0:r1, c0:c1] += part / len(boxes) * GRID * GRID / part.numel()
        heat = heat + self.bias
        heat = heat / heat.abs().max().clamp_min(1e-6)
        return [[round(v, 3) for v in row] for row in heat.tolist()]


class KindHead:
    """CLIP metin yönleriyle ekran görüntüsü / belge tespiti (bkz. make_kind_head.py)."""

    def __init__(self, device):
        data = torch.load(ROOT / "models" / "kind.pt", map_location=device, weights_only=True)
        self.proj, self.text = data["proj"].float(), data["text"].float()
        self.is_screen = torch.tensor([n == "screen" for n in data["names"]], device=device)

    def screen(self, top):
        probs = (100 * self.text @ F.normalize(self.proj @ top, dim=0)).softmax(0)
        return probs[self.is_screen].sum().item()
