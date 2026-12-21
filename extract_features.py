"""Parquet görsellerinden özellik çıkarıp önbelleğe yazar (dosya başına bir .npz).

    python extract_features.py --variant wa external_data/openfake_tiny/core_train-*.parquet

plain  görsel olduğu gibi
aug    rastgele küçültme + JPEG
wa     WhatsApp benzeri: uzun kenar 1280-1600, JPEG 55-75, bazen iki kez iletilmiş
hq     yüksek kaliteyle küçültülmüş (düzenleme programı, bulut paylaşımı): uzun kenar 700-2400, JPEG 88-97
mix    her görselde aug, wa ve hq'dan rastgele biri
"""
import argparse
import io
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from app.detectors import detector_logits, detector_view, load_detectors
from app.features import embed_views, load_backbone, load_state, make_views, open_rgb

SUFFIX = {"plain": "", "aug": ".aug", "wa": ".wa", "hq": ".hq", "mix": ".mix"}


def jpeg(image, quality):
    buf = io.BytesIO()
    image.save(buf, "JPEG", quality=quality)
    return open_rgb(buf)


def degrade(image, rng):
    if rng.random() < 0.6:
        s = rng.uniform(0.4, 1.0)
        image = image.resize((max(64, int(image.width * s)), max(64, int(image.height * s))), rng.choice([2, 3, 1]))
    return jpeg(image, rng.randint(50, 95))


def whatsapp(image, rng):
    for _ in range(rng.choice([1, 1, 2])):
        image = image.copy()
        side = rng.choice([1280, 1600])
        image.thumbnail((side, side), rng.choice([2, 3, 1]))
        image = jpeg(image, rng.randint(55, 75))
    return image


def downscale(image, rng):
    image = image.copy()
    side = rng.randint(700, 2400)
    image.thumbnail((side, side), rng.choice([1, 2, 3]))
    return jpeg(image, rng.randint(88, 97))


def mixed(image, rng):
    return rng.choice([degrade, whatsapp, downscale])(image, rng)


TRANSFORMS = {"plain": lambda im, rng: im, "aug": degrade, "wa": whatsapp, "hq": downscale, "mix": mixed}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--variant", choices=SUFFIX, default="plain")
    ap.add_argument("--detectors-only", action="store_true", help="yalnızca yardımcı dedektör skorları (.det.npz)")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone = None if args.detectors_only else load_backbone(load_state(), device)
    detectors = load_detectors(device)

    def prepare(job):
        i, raw = job
        image = TRANSFORMS[args.variant](open_rgb(io.BytesIO(raw)), random.Random(i))
        return detector_view(image), None if args.detectors_only else make_views(image)

    for path in map(Path, args.files):
        feats, det, labels, models = [], [], [], []
        with ThreadPoolExecutor(5) as pool:
            for rb in pq.ParquetFile(path).iter_batches(batch_size=8, columns=["image", "label", "model"]):
                rows = rb.to_pylist()
                small, views = zip(*pool.map(prepare, [(len(labels) + i, r["image"]["bytes"]) for i, r in enumerate(rows)]))
                det.append(detector_logits(detectors, torch.stack(small)).cpu().numpy())
                if backbone is not None:
                    f = embed_views(backbone, torch.cat(views)).cpu().half().numpy()
                    feats.append(f.reshape(len(rows), len(views[0]), -1))
                labels += [r["label"] for r in rows]
                models += [r["model"] or "" for r in rows]
        common = dict(y=np.array([l == "fake" for l in labels], int), model=np.array(models))
        base = path.with_suffix("").as_posix() + SUFFIX[args.variant]
        np.savez(base + ".det.npz", det=np.concatenate(det), **common)
        if feats:
            np.savez(base + ".npz", x=np.concatenate(feats), **common)
        print(base, len(labels), flush=True)


if __name__ == "__main__":
    main()
