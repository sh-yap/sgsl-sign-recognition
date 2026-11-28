"""Local SgSL capture demo. Bind to 127.0.0.1; clips are processed in memory."""
from contextlib import asynccontextmanager
import json
import logging
import os
import re
from time import monotonic

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from demo.inference import ROOT, BaselinePredictor
from demo.learning import CAPTURE_SECONDS, COUNTDOWN_SECONDS, LearningCatalog
from demo.vlm import VLM_VERSION
from demo.sgsl import FEATURE_CONFIG, SgSLPredictor
from demo.v3 import V3_API_VERSION, V3Predictor
from demo.recognition import AcceptancePolicy

STATIC = ROOT / 'demo/static'
MAX_BODY_BYTES = 2_000_000
MAX_VIDEO_BYTES = 12_000_000


@asynccontextmanager
async def lifespan(app):
    app.state.acceptance = {code: AcceptancePolicy.from_env(code) for code in ('sgsl', 'asl')}
    app.state.learning = LearningCatalog()
    app.state.predictor = app.state.extractor = None
    app.state.startup_error = None
    app.state.capture_busy = False
    app.state.review_progress = {}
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


@app.get('/health/live')
def health_live():
    return {'status': 'alive'}


@app.get('/health/ready')
def health_ready(request: Request):
    state = request.app.state
    if state.startup_error or not state.predictor or not state.extractor:
        raise HTTPException(503, 'SgSL model is not ready.')
    return {'status': 'ready', 'pipeline': state.pipeline}


@app.websocket('/api/live')
async def live(websocket: WebSocket, language: str = 'sgsl'):
    """One acknowledged frame at a time; no recording duration or frame queue."""
    await websocket.accept()
    session = None
    try:
        state = websocket.app.state
        if language not in ('sgsl', 'asl'):
            raise ValueError('Choose SgSL or ASL for live recognition.')
        if language == 'sgsl' and (state.startup_error or not state.predictor or not state.extractor):
            raise ValueError(state.startup_error or 'SgSL recognition is unavailable.')
        if language == 'asl' and not state.asl_predictor:
            raise ValueError(state.asl_error or 'ASL recognition is unavailable.')
        from demo.live import LiveSession
        session = await run_in_threadpool(LiveSession, language,
            state.predictor if language == 'sgsl' else state.asl_predictor,
            state.extractor if language == 'sgsl' else None, state.pipeline, state.acceptance[language])
        await websocket.send_json({'type':'ready', 'language':language,
                                   'input':'jpeg' if language == 'sgsl' else 'landmarks',
                                   'acceptance_policy': state.acceptance[language].metadata()})
        while True:
            message = await websocket.receive()
            if message['type'] == 'websocket.disconnect': break
            content = message.get('bytes') if language == 'sgsl' else message.get('text')
            result = await run_in_threadpool(session.process, content)
            await websocket.send_json(result)
    except WebSocketDisconnect:
        pass
    except (ValueError, TypeError, UnicodeDecodeError) as exc:
        try:
            await websocket.send_json({'type':'error', 'message':str(exc)})
            await websocket.close(code=1008)
        except (WebSocketDisconnect, RuntimeError): pass
    except Exception:
        logging.exception('Live recognition failed')
        try:
            await websocket.send_json({'type':'error', 'message':'Live recognition stopped. Resume live to reconnect.'})
            await websocket.close(code=1011)
        except (WebSocketDisconnect, RuntimeError): pass
    finally:
        if session: await run_in_threadpool(session.close)


@app.get('/')
def index():
    return FileResponse(STATIC / 'index.html', headers={'Cache-Control': 'no-cache'})


def require_ready(request):
    if request.app.state.startup_error or not request.app.state.predictor or not request.app.state.extractor:
        raise HTTPException(503, request.app.state.startup_error or 'SgSL model unavailable.')
    return request.app.state.predictor


@app.get('/api/model')
def model(request: Request):
    return {**require_ready(request).metadata(), 'pipeline': request.app.state.pipeline,
            'acceptance_policy': request.app.state.acceptance['sgsl'].metadata()}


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
    return {code: {**metadata, 'acceptance_policy': state.acceptance[code].metadata()}
            for code, metadata in (('sgsl', sgsl), ('asl', asl))}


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
        return request.app.state.acceptance['asl'].apply({**result, 'language': 'asl'})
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
            result = await run_in_threadpool(predictor.predict, payload['frames'], payload['reference_frames'])
        else:
            result = await run_in_threadpool(predictor.predict, payload['frames'])
        return request.app.state.acceptance['sgsl'].apply(result)
    except (ValueError, TypeError, UnicodeDecodeError) as exc:
        raise HTTPException(422, str(exc)) from exc


def process_capture(state, content, target=None, progress=None):
    if progress:
        progress({'status': 'preparing', 'message': 'Preparing your recorded attempt for review…'})
    frames, extraction = state.extractor.extract(content)
    prediction = state.predictor.predict(**frames) if state.pipeline == 'v3' else state.predictor.predict(frames)
    result = state.acceptance['sgsl'].apply({**prediction, **extraction})
    if target is not None:
        return state.learning.assess(target, result, frames['frames'], extraction['aspect'], extraction,
                                     **({'progress': progress} if progress else {}))
    return result


@app.post('/api/capture')
async def capture(request: Request):
    require_ready(request)
    return await capture_video(request)


@app.get('/api/learning/catalog')
def learning_catalog(request: Request):
    state = request.app.state
    ready = bool(state.pipeline == 'v3' and state.predictor and state.extractor and not state.startup_error)
    assessor = getattr(state.learning, 'vlm', None)
    return {'signs': state.learning.options(), 'ready': ready,
            'countdown_seconds': COUNTDOWN_SECONDS, 'capture_seconds': CAPTURE_SECONDS,
            'vlm': {'enabled': bool(assessor and assessor.enabled),
                    'provider': getattr(assessor, 'provider', None),
                    'provider_name': getattr(assessor, 'display_name', None),
                    'mode': getattr(assessor, 'mode', 'text'),
                    'model': getattr(assessor, 'model', None), 'version': VLM_VERSION}}


@app.get('/api/learning/reference/{target}')
def learning_reference(target: str, request: Request):
    path = request.app.state.learning.video(target)
    if path is None:
        raise HTTPException(404, 'No reference video is available for this sign.')
    return FileResponse(path, media_type='video/mp4', headers={'Cache-Control': 'private, no-store'})


@app.get('/api/learning/progress/{review_id}')
def learning_progress(review_id: str, request: Request):
    entry = getattr(request.app.state, 'review_progress', {}).get(review_id)
    if entry is None or monotonic() - entry['updated_at'] > 180:
        raise HTTPException(404, 'Review progress is unavailable.')
    return {key: value for key, value in entry.items() if key != 'updated_at'}


@app.post('/api/learning/assess/{target}')
async def learning_assess(target: str, request: Request):
    predictor = require_ready(request)
    if request.app.state.pipeline != 'v3':
        raise HTTPException(503, 'Learning mode requires the SgSL V3 model.')
    if target not in predictor.classes:
        raise HTTPException(404, 'Choose a sign from the SgSL vocabulary.')
    return await capture_video(request, target=target)


async def capture_video(request, target=None):
    if request.headers.get('content-type', '').split(';')[0].strip() not in ('video/webm', 'video/mp4'):
        raise HTTPException(415, 'Use a WebM or MP4 video capture.')
    state = request.app.state
    if state.capture_busy:
        raise HTTPException(429, 'Another sign is being processed. Try again shortly.')
    state.capture_busy = True
    progress = None
    review_id = request.headers.get('x-review-id', '') if target is not None else ''
    if re.fullmatch(r'[a-zA-Z0-9_-]{16,64}', review_id):
        entries = state.review_progress
        # Only short-lived status text is retained, never video/image evidence.
        for key in list(entries):
            if monotonic() - entries[key]['updated_at'] > 180:
                entries.pop(key, None)
        if len(entries) >= 64:
            entries.pop(next(iter(entries)), None)
        def progress(event):
            entries[review_id] = {**event, 'updated_at': monotonic()}
        progress({'status': 'preparing', 'message': 'Preparing your recorded attempt for review…'})
    try:
        content = await bounded_body(request, MAX_VIDEO_BYTES)
        result = await run_in_threadpool(process_capture, state, content, target,
                                        **({'progress': progress} if progress else {}))
        return result
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    finally:
        state.capture_busy = False
        if progress:
            progress({'status': 'finished', 'message': 'Review request finished.'})


@app.post('/api/learning/retry/{analysis_id}')
async def retry_landmark_analysis(analysis_id: str, request: Request):
    require_ready(request)
    state = request.app.state
    if state.capture_busy:
        raise HTTPException(429, 'Another attempt is being processed.')
    state.capture_busy = True
    progress = None
    review_id = request.headers.get('x-review-id', '')
    if re.fullmatch(r'[a-zA-Z0-9_-]{16,64}', review_id):
        for key in list(state.review_progress):
            if monotonic() - state.review_progress[key]['updated_at'] > 180:
                state.review_progress.pop(key, None)
        if len(state.review_progress) >= 64:
            state.review_progress.pop(next(iter(state.review_progress)), None)
        def progress(event):
            state.review_progress[review_id] = {**event, 'updated_at': monotonic()}
    try:
        return await run_in_threadpool(state.learning.retry_analysis, analysis_id, progress)
    except ValueError as exc:
        raise HTTPException(410, str(exc)) from exc
    finally:
        state.capture_busy = False
        if progress:
            progress({'status': 'finished', 'message': 'Analysis finished.'})
