"""Local team demo: raw image bytes in /predict; no upload is persisted."""

import io
import os
import threading
import time
import warnings
from contextlib import asynccontextmanager
from pathlib import Path
from PIL import Image, UnidentifiedImageError
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from starlette.concurrency import run_in_threadpool

MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 20_000_000


def create_app(predictor=None):
    @asynccontextmanager
    async def lifespan(app):
        if app.state.predictor is None and os.getenv("MODEL_PATH"):
            from src.predict import Predictor

            app.state.predictor = Predictor(
                os.environ["MODEL_PATH"], os.getenv("DEVICE", "cpu")
            )
        yield

    app = FastAPI(title="Receipt Field Detector", version="0.1.0", lifespan=lifespan)
    app.state.predictor = predictor
    app.state.lock = threading.Lock()

    @app.get("/", response_class=HTMLResponse)
    def home():
        return (Path(__file__).parent / "demo.html").read_text()

    @app.get("/health")
    def health():
        return {"status": "ok", "model_ready": app.state.predictor is not None, "default_score": 0.8, "device": os.getenv("DEVICE", "cpu")}

    @app.post("/predict")
    async def predict(request: Request, score: float = 0.8):
        if not 0 <= score <= 1:
            raise HTTPException(422, "score must be in [0,1]")
        if app.state.predictor is None:
            raise HTTPException(
                503, "Set MODEL_PATH to an evaluated checkpoint and restart"
            )
        started = time.perf_counter()
        body = bytearray()
        async for chunk in request.stream():
            body.extend(chunk)
            if len(body) > MAX_BYTES:
                raise HTTPException(413, "Image exceeds 10 MiB")
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                with Image.open(io.BytesIO(body)) as source:
                    if source.width * source.height > MAX_PIXELS:
                        raise HTTPException(413, "Image exceeds 20 megapixels")
                    from PIL import ImageOps

                    image = ImageOps.exif_transpose(source).convert("RGB")
        except (
            UnidentifiedImageError,
            OSError,
            Image.DecompressionBombError,
            Image.DecompressionBombWarning,
            ValueError,
        ):
            raise HTTPException(400, "Invalid or unsupported image")

        def infer():
            with app.state.lock:
                return app.state.predictor.predict(image, score)

        result = await run_in_threadpool(infer)
        return {**result, "score_threshold": score, "server_ms": (time.perf_counter()-started)*1000}

    return app


app = create_app()
