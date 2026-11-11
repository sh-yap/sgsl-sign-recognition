"""Local SgSL capture demo. Bind to 127.0.0.1; clips are processed in memory."""
from contextlib import asynccontextmanager
import json
import logging
import os

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from demo.inference import ROOT, BaselinePredictor
from demo.sgsl import FEATURE_CONFIG, SgSLPredictor
from demo.v3 import V3_API_VERSION, V3Predictor

STATIC = ROOT / 'demo/static'
MAX_BODY_BYTES = 2_000_000
MAX_VIDEO_BYTES = 12_000_000


@asynccontextmanager
async def lifespan(app):
    app.state.predictor = app.state.extractor = None
    app.state.startup_error = None
    app.state.capture_busy = False
    app.state.pipeline = os.environ.get('SGSL_PIPELINE', 'v3').lower()
    app.state.asl_predictor = None
    app.state.asl_error = None
    try:
        app.state.asl_predictor = BaselinePredictor()
    except Exception:
        logging.exception('ASL baseline initialization failed')
        app.state.asl_error = 'ASL baseline files could not be loaded. Check the server console.'
    try:
        from demo.extraction import V2Extractor, V3Extractor
        if app.state.pipeline == 'v3':
            app.state.predictor = V3Predictor()
            app.state.extractor = V3Extractor()
        elif app.state.pipeline == 'v2':
            # An explicit historical regression option, never an automatic fallback.
            app.state.predictor = SgSLPredictor()
            app.state.extractor = V2Extractor()
        else:
            raise ValueError('SGSL_PIPELINE must be v3 (default) or v2 (explicit legacy mode).')
    except Exception as exc:
        logging.exception('SgSL demo initialization failed')
        app.state.startup_error = 'SgSL is not configured. Check the server console and model artifacts.'
        if isinstance(exc, ValueError):
            app.state.startup_error = str(exc)
    try:
        yield
    finally:
        if app.state.extractor:
            app.state.extractor.close()


app = FastAPI(title='Sign studio · V3', lifespan=lifespan)
app.mount('/static', StaticFiles(directory=STATIC), name='static')


@app.get('/')
def index():
    return FileResponse(STATIC / 'index.html')


def require_ready(request):
    if request.app.state.startup_error or not request.app.state.predictor or not request.app.state.extractor:
        raise HTTPException(503, request.app.state.startup_error or 'SgSL model unavailable.')
    return request.app.state.predictor


@app.get('/api/model')
def model(request: Request):
    return {**require_ready(request).metadata(), 'pipeline': request.app.state.pipeline}


@app.get('/api/models')
def models(request: Request):
    state = request.app.state
    sgsl = ({**state.predictor.metadata(), 'ready': True, 'pipeline': state.pipeline}
            if state.predictor and state.extractor and not state.startup_error
            else {'ready': False, 'language': 'sgsl', 'pipeline': state.pipeline, 'error': state.startup_error})
    asl = ({**state.asl_predictor.metadata(), 'ready': True, 'language': 'asl',
            'model_name': 'ASL baseline · 3-seed ensemble', 'max_video_bytes': MAX_VIDEO_BYTES,
            'feature_version': 'holistic_browser_v1'}
           if state.asl_predictor else {'ready': False, 'language': 'asl', 'error': state.asl_error})
    return {'sgsl': sgsl, 'asl': asl}


@app.post('/api/predict/asl')
async def predict_asl(request: Request):
    predictor = request.app.state.asl_predictor
    if predictor is None:
        raise HTTPException(503, request.app.state.asl_error or 'ASL model unavailable.')
    body = await bounded_body(request, MAX_BODY_BYTES)
    try:
        payload = json.loads(body)
        if (not isinstance(payload, dict) or payload.get('feature_version') != 'holistic_browser_v1'
                or payload.get('landmark_stage') != 'raw' or 'frames' not in payload):
            raise ValueError('ASL requires raw Holistic landmarks with feature_version="holistic_browser_v1".')
        result = await run_in_threadpool(predictor.predict, payload['frames'])
        return {**result, 'language': 'asl'}
    except (ValueError, TypeError, UnicodeDecodeError) as exc:
        raise HTTPException(422, str(exc)) from exc


async def bounded_body(request, limit):
    body = bytearray()
    async for chunk in request.stream():
        body.extend(chunk)
        if len(body) > limit:
            raise HTTPException(413, 'Capture request is too large.')
    return bytes(body)


@app.post('/api/predict')
async def predict(request: Request):
    predictor = require_ready(request)
    is_v3 = request.app.state.pipeline == 'v3'
    body = await bounded_body(request, 2 * MAX_BODY_BYTES if is_v3 else MAX_BODY_BYTES)
    try:
        payload = json.loads(body)
        version = V3_API_VERSION if is_v3 else FEATURE_CONFIG['feature_version']
        if (not isinstance(payload, dict) or payload.get('feature_version') != version
                or payload.get('landmark_stage') != 'raw' or 'frames' not in payload):
            raise ValueError(f'Provide raw landmarks with feature_version="{version}" and landmark_stage="raw". Holistic input is unsupported.')
        if is_v3:
            if 'reference_frames' not in payload:
                raise ValueError('V3 prediction needs the aligned raw V2 reference_frames for both trimming stages.')
            return await run_in_threadpool(predictor.predict, payload['frames'], payload['reference_frames'])
        return await run_in_threadpool(predictor.predict, payload['frames'])
    except (ValueError, TypeError, UnicodeDecodeError) as exc:
        raise HTTPException(422, str(exc)) from exc


def process_capture(state, content):
    frames, extraction = state.extractor.extract(content)
    if state.pipeline == 'v3':
        return {**state.predictor.predict(**frames), **extraction}
    return {**state.predictor.predict(frames), **extraction}


@app.post('/api/capture')
async def capture(request: Request):
    require_ready(request)
    if request.headers.get('content-type', '').split(';')[0].strip() not in ('video/webm', 'video/mp4'):
        raise HTTPException(415, 'Use a WebM or MP4 video capture.')
    state = request.app.state
    if state.capture_busy:
        raise HTTPException(429, 'Another sign is being processed. Try again shortly.')
    state.capture_busy = True
    try:
        content = await bounded_body(request, MAX_VIDEO_BYTES)
        return await run_in_threadpool(process_capture, state, content)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    finally:
        state.capture_busy = False
