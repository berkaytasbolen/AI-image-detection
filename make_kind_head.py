"""Fotoğraf / fotoğraf değil ayrımı için CLIP metin yönlerini models/kind.json'a yazar.

Bir kez çalıştırılır; uygulama metin modeline ihtiyaç duymaz. Gerekli: pip install open_clip_torch
"""
import json

import open_clip
import torch

from app.features import ROOT, load_state

PROMPTS = {
    "photo": ["a photo of a person", "a photo of a landscape", "a photo of an object", "a photo of food",
              "a photo of an animal", "a photo of a street", "a selfie", "a photo of a room", "a photo"],
    "art": ["a digital illustration", "an anime drawing", "a painting", "a cartoon", "a 3d render", "a poster with a character"],
    "screen": ["a screenshot of a website", "a screenshot of a social media post with text", "a screenshot of a chat conversation",
               "a screenshot of a computer program", "a page of text", "a scanned document", "a slide with text", "a table of numbers",
               "a chart or diagram", "a screenshot of a mobile app"],
}


def main():
    cfg = open_clip.get_model_config("convnext_xxlarge")
    state = load_state()
    with torch.device("meta"):
        text = open_clip.model._build_text_tower(cfg["embed_dim"], cfg["text_cfg"])
    text.load_state_dict({k: v.float() for k, v in state.items() if k in text.state_dict()}, strict=False, assign=True)
    if text.attn_mask is not None:
        text.attn_mask = torch.full((text.context_length,) * 2, float("-inf")).triu(1)
    left = [k for k, v in text.state_dict().items() if v.is_meta]
    assert not left, left
    tokenizer = open_clip.get_tokenizer("convnext_xxlarge")
    proj = state["visual.head.proj.weight"].float()
    names, rows = [], []
    with torch.inference_mode():
        for name, prompts in PROMPTS.items():
            emb = torch.nn.functional.normalize(text(tokenizer(prompts)), dim=1)
            names += [name] * len(prompts)
            rows.append(emb)
    torch.save({"names": names, "text": torch.cat(rows).half(), "proj": proj.half()}, ROOT / "models" / "kind.pt")
    print(len(names), "istem yazıldı")


if __name__ == "__main__":
    main()
