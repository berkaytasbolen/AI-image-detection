"""Dosyanın içindeki üretim izleri (meta veri). Modelden bağımsızdır.

Bulgular kod olarak döner; metinleri arayüz seçili dilde yazar (static/i18n.js).
"""
from PIL import Image

GENERATORS = ("midjourney", "stable diffusion", "dall-e", "dall·e", "openai", "firefly",
              "comfyui", "automatic1111", "novelai", "imagen", "flux")
PROMPT_KEYS = ("parameters", "prompt", "workflow", "invokeai_metadata", "sd-metadata")


def inspect(raw: bytes, image: Image.Image):
    findings = []
    keys = {str(k).lower() for k in image.info}
    if any(k in keys for k in PROMPT_KEYS):
        findings.append({"strong": True, "code": "prompt"})

    # C2PA / IPTC işareti: üretici uygulamanın dosyaya yazdığı köken bilgisi.
    if b"trainedAlgorithmicMedia" in raw:
        findings.append({"strong": True, "code": "c2pa_ai"})
    elif b"c2pa" in raw and b"jumb" in raw:
        findings.append({"strong": False, "code": "c2pa"})

    exif = image.getexif()
    software = str(exif.get(305) or image.info.get("Software") or "").strip("\x00 ")
    camera = " ".join(str(exif.get(t) or "").strip("\x00 ") for t in (271, 272)).strip()
    if software:
        findings.append({"strong": any(g in software.lower() for g in GENERATORS),
                         "code": "software", "value": software[:80]})
    if camera:
        findings.append({"strong": False, "code": "camera", "value": camera[:80]})
    if not findings:
        findings.append({"strong": False, "code": "none"})
    return findings
