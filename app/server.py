"""Çalıştırma: python -m app.server"""
import io
import logging
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from .provenance import inspect

STATIC = Path(__file__).parent / "static"
MAX_BYTES = 20 * 1024 * 1024
log = logging.getLogger("uvicorn.error")

state = {"state": "loading", "error": None}
detector = None
gpu_lock = threading.Lock()


def load_detector():
    global detector
    try:
        from .detector import Detector
        detector = Detector()
        state["state"] = "ready"
    except Exception as exc:
        log.exception("Model yüklenemedi")
        state.update(state="error", error=str(exc))


@asynccontextmanager
async def lifespan(_):
    threading.Thread(target=load_detector, daemon=True).start()
    yield


app = FastAPI(title="Sahimi", lifespan=lifespan)


@app.get("/api/status")
def status():
    if detector is None:
        return state
    return {**state, "device": "GPU" if detector.device.type == "cuda" else "CPU", "metrics": detector.metrics}


@app.post("/api/predict")
def predict(file: UploadFile):
    """Hatalar kod olarak döner; metinleri arayüz seçili dilde yazar (static/i18n.js)."""
    from .features import open_rgb
    if detector is None:
        raise HTTPException(503, "not_ready")
    raw = file.file.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "too_large")
    try:
        original = Image.open(io.BytesIO(raw))
        image = open_rgb(io.BytesIO(raw))
    except Exception:
        raise HTTPException(422, "unreadable")
    with gpu_lock:
        result = detector.predict(image)
    return {**result, "width": image.width, "height": image.height,
            "format": original.format, "findings": inspect(raw, original)}


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})


app.mount("/static", StaticFiles(directory=STATIC), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
