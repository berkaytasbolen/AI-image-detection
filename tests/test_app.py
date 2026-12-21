import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from app import server
from app.features import open_rgb
from app.provenance import inspect


class FakeDetector:
    def predict(self, image):
        return {"score": 0.9, "verdict": "ai", "thresholds": (0.35, 0.65), "heatmap": [[0.0]], "elapsed_ms": 1}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(server, "detector", FakeDetector())
    return TestClient(server.app)  # lifespan çalışmaz, gerçek model yüklenmez


def png(mode="RGB", **text):
    info = PngInfo()
    for k, v in text.items():
        info.add_text(k, v)
    buf = io.BytesIO()
    Image.new(mode, (40, 30)).save(buf, "PNG", pnginfo=info)
    return buf.getvalue()


def test_predict(client):
    r = client.post("/api/predict", files={"file": ("a.png", png())})
    assert r.status_code == 200
    assert (r.json()["width"], r.json()["height"], r.json()["format"]) == (40, 30, "PNG")


def test_rejects_non_image(client):
    assert client.post("/api/predict", files={"file": ("a.txt", b"metin")}).status_code == 422


def test_rejects_large_file(client, monkeypatch):
    monkeypatch.setattr(server, "MAX_BYTES", 10)
    assert client.post("/api/predict", files={"file": ("a.png", png())}).status_code == 413


def test_not_ready(client, monkeypatch):
    monkeypatch.setattr(server, "detector", None)
    assert client.post("/api/predict", files={"file": ("a.png", png())}).status_code == 503


def test_transparency_becomes_white():
    assert open_rgb(io.BytesIO(png("RGBA"))).getpixel((0, 0)) == (255, 255, 255)


def test_generator_metadata_is_flagged():
    raw = png(parameters="a cat, Steps: 20")
    assert inspect(raw, Image.open(io.BytesIO(raw)))[0]["strong"]


def test_clean_file_has_neutral_finding():
    raw = png()
    findings = inspect(raw, Image.open(io.BytesIO(raw)))
    assert len(findings) == 1 and not findings[0]["strong"]


@pytest.mark.parametrize("size", [(32, 32), (256, 256), (300, 200), (4000, 900), (100, 3000)])
def test_views_and_boxes(size):
    from app.features import crop_boxes, make_views
    assert make_views(Image.new("RGB", size)).shape == (6, 3, 256, 256)
    assert all(0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1 for x0, y0, x1, y1 in crop_boxes(size))


def test_codes_have_texts_in_both_languages():
    """Sunucunun döndürdüğü her kodun arayüzde Türkçe ve İngilizce karşılığı olmalı."""
    import re
    text = (server.STATIC / "i18n.js").read_text(encoding="utf-8")
    tr, en = text.split("  en: {")
    keys = [set(re.findall(r"(?:^|[ ,])(\w+): (?=[\"(])", part, re.M)) for part in (tr, en)]
    assert keys[0] == keys[1]
    assert {"f_prompt", "f_c2pa_ai", "f_c2pa", "f_software", "f_camera", "f_none", "not_ready", "too_large", "unreadable"} <= keys[0]


def test_downscale_variant_keeps_small_images():
    import random
    from extract_features import downscale
    assert max(downscale(Image.new("RGB", (6000, 4000)), random.Random(1)).size) <= 2400
    assert downscale(Image.new("RGB", (300, 200)), random.Random(1)).size == (300, 200)


def test_whatsapp_variant_limits_size():
    import random
    from extract_features import whatsapp
    assert max(whatsapp(Image.new("RGB", (4000, 3000)), random.Random(1)).size) <= 1600
