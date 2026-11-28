FROM python:3.12-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PORT=8000 \
    SGSL_CHECKPOINT=/app/runtime/checkpoint/best.pt \
    SGSL_MODEL_DIR=/app/runtime/features/models \
    SGSL_LEARNING_FEATURE_DIR=/app/runtime/features
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY demo/requirements.txt /tmp/requirements.txt
RUN python -m pip install --no-cache-dir torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu \
    && sed '/^torch==/d' /tmp/requirements.txt > /tmp/runtime-requirements.txt \
    && python -m pip install --no-cache-dir -r /tmp/runtime-requirements.txt
# MediaPipe's native Linux library needs GLES/EGL even for CPU inference.
# Keep this after pip so existing dependency layers can be reused on rebuild.
RUN apt-get update && apt-get install -y --no-install-recommends libgles2 libegl1 \
    && rm -rf /var/lib/apt/lists/* \
    && python -c "from mediapipe.tasks.python.core.mediapipe_c_bindings import load_raw_library; load_raw_library()"
RUN useradd --create-home --uid 1000 appuser
COPY --chown=appuser:appuser . /app
USER appuser
# Verify packaged weights and native landmark initialization as the runtime user.
RUN python -c "from demo.inference import BaselinePredictor; from demo.v3 import V3Predictor; from demo.extraction import V3Extractor; BaselinePredictor(); V3Predictor(); extractor = V3Extractor(); extractor.close()"
EXPOSE 8000
HEALTHCHECK --start-period=120s --interval=30s --timeout=5s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health/ready', timeout=4)"
# One worker preserves the application's in-process capture lock/progress state.
CMD ["python", "-m", "uvicorn", "demo.server:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--ws-max-size", "2000000"]
