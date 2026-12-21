"""Ticari kullanıma açık lisanslı ek eğitim görsellerini indirir (dosyaların tamamını değil, örneklerini).

    python fetch_extra.py catalog nano gpt commfor

catalog  gerçek fotoğraf, Flickr, CC BY  (common-canvas/commoncatalog-cc-by; künyeler .credits.jsonl dosyasında)
nano     Nano Banana, MIT                (bitmind/nano-banana)
gpt      GPT Image, MIT                  (winrisef/gpt-generated-image-collection)
commfor  ticari üreticiler, CC BY 4.0    (OwensLab/CommunityForensics)

Çıktı: external_data/extra/<ad>.parquet (image, label, model); extract_features.py ile okunur.
"""
import io
import json
import random
import sys
import tarfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem, hf_hub_download

OUT = Path("external_data/extra")
SCHEMA = pa.schema([("image", pa.struct([("bytes", pa.binary())])), ("label", pa.string()), ("model", pa.string())])
fs = HfFileSystem()


def rows(path, n, columns, skip=0):
    """Uzaktaki parquet dosyasının yalnızca gereken kısmını okur (buffer_size olmadan sütunun tamamı iner)."""
    got = []
    with fs.open(path, "rb", block_size=8 << 20) as f:
        for rb in pq.ParquetFile(f, pre_buffer=False, buffer_size=4 << 20).iter_batches(batch_size=8, columns=columns):
            got += rb.to_pylist()
            if len(got) >= skip + n:
                break
    return got[skip:skip + n]


def write(name, items):
    random.Random(0).shuffle(items)
    OUT.mkdir(parents=True, exist_ok=True)
    with pq.ParquetWriter(OUT / f"{name}.parquet", SCHEMA) as w:
        for i in range(0, len(items), 32):
            w.write_table(pa.Table.from_pylist(items[i:i + 32], schema=SCHEMA))
    print(name, len(items), "görsel", round((OUT / f"{name}.parquet").stat().st_size / 1e9, 2), "GB", flush=True)


def parallel(jobs, workers=8):
    done = []
    with ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(*j) for j in jobs]
        for k, f in enumerate(as_completed(futures), 1):
            try:
                done += f.result()
            except Exception as e:
                print("atlandı:", type(e).__name__, str(e)[:120], flush=True)
            if k % 10 == 0:
                print(f"  {k}/{len(jobs)} parça, {len(done)} satır", flush=True)
    return done


def catalog(per_file=16):
    rng, jobs = random.Random(0), []
    cols = ["jpg", "width", "height", "capturedevice", "licensename", "licenseurl", "pageurl", "unickname"]
    for size, files in (("1024-2048", 5), ("2048-4096", 5), ("768-1024", 2)):
        for shard in range(10):
            found = sorted(fs.glob(f"datasets/common-canvas/commoncatalog-cc-by/{shard}/least_dim_range={size}/*/*.parquet"))
            jobs += [(rows, p, per_file, cols) for p in rng.sample(found, min(files, len(found)))]
    got = parallel(jobs)
    write("catalog", [{"image": {"bytes": r["jpg"]}, "label": "real", "model": r["capturedevice"] or "?"} for r in got])
    with open(OUT / "catalog.credits.jsonl", "w", encoding="utf-8") as f:
        for r in got:
            f.write(json.dumps({k: r[k] for k in cols[4:]}, ensure_ascii=False) + "\n")


def nano(per_file=75):
    files = sorted(fs.glob("datasets/bitmind/nano-banana/data/*.parquet"))[::3]
    write("nano", [{"image": {"bytes": r["image"]["bytes"]}, "label": "fake", "model": "nano-banana"}
                   for r in parallel([(rows, p, per_file, ["image"]) for p in files], 4)])


def gpt(archives=("0013", "0049", "0097"), per_archive=270):
    items = []
    for a in archives:
        path = hf_hub_download("winrisef/gpt-generated-image-collection", f"images/GPT/archives/{a}-jpeg.tar.xz",
                               repo_type="dataset", local_dir=OUT / "tmp")
        with tarfile.open(path) as t:
            found = []
            for m in t:  # bellekte okunur, diske açılmaz
                if m.isfile() and m.name.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                    found.append(t.extractfile(m).read())
        found = random.Random(0).sample(found, min(per_archive, len(found)))
        items += [{"image": {"bytes": b}, "label": "fake", "model": "gpt-image"} for b in found]
    write("gpt", items)


def commfor(per_model=200, models=6):
    items, seen = [], {}
    with fs.open("datasets/OwensLab/CommunityForensics/data/commercial/HFCF_Commercial_1.parquet", "rb", block_size=16 << 20) as f:
        for rb in pq.ParquetFile(f, pre_buffer=False, buffer_size=4 << 20).iter_batches(batch_size=16, columns=["image_data", "model_name", "nsfw_flag"]):
            for r in rb.to_pylist():
                m = r["model_name"]
                seen[m] = seen.get(m, 0) + 1
                if str(r["nsfw_flag"]) != "True" and seen[m] <= per_model:
                    items.append({"image": {"bytes": r["image_data"]}, "label": "fake", "model": m})
            # Dosya üreticiye göre sıralı; son üreticinin örnekleri tamamlanınca gerisi okunmaz.
            if len(seen) == models and min(seen.values()) >= per_model:
                break
    print(seen)
    write("commfor", items)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        globals()[name]()
