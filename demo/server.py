"""Run with: python -m uvicorn demo.server:app --host 127.0.0.1 --port 8000."""

from contextlib import asynccontextmanager
import json

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from demo.inference import BaselinePredictor, ROOT

STATIC = ROOT / "demo" / "static"
MAX_BODY_BYTES = 2_000_000


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.predictor = BaselinePredictor()
    yield


app = FastAPI(title="SgSL baseline demo", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/model")
def model(request: Request):
    return request.app.state.predictor.metadata()


@app.post("/api/predict")
async def predict(request: Request):
    # Bound memory use for both ordinary and chunked requests.
    body = bytearray()
    async for chunk in request.stream():
        body.extend(chunk)
        if len(body) > MAX_BODY_BYTES:
            raise HTTPException(413, "Landmark request is too large.")
    try:
        payload = json.loads(body)
        if not isinstance(payload, dict) or "frames" not in payload:
            raise ValueError("Request must contain a frames array.")
        return await run_in_threadpool(request.app.state.predictor.predict, payload["frames"])
    except (ValueError, TypeError, UnicodeDecodeError) as exc:
        raise HTTPException(422, str(exc)) from exc
