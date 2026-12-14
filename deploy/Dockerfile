# PACE inference image: the 15 released ensemble members, the inference code
# and the clinician dashboard. Nothing for training or cross-validation.
#
# Build from the repository root:
#   docker build -f deploy/Dockerfile -t pace-inference:1.2.0 .
# Run:
#   docker run --rm -p 8000:8000 pace-inference:1.2.0
#   -> dashboard at http://localhost:8000, API at http://localhost:8000/api
#
# Research software, not a medical device.

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    GLOG_minloglevel=2 \
    MPLCONFIGDIR=/tmp/matplotlib \
    PACE_APP_DIR=/app

# OpenCV (pulled in by MediaPipe) needs libGL and glib at import time.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY deploy/requirements.txt /tmp/requirements.txt
RUN pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r /tmp/requirements.txt

# MediaPipe downloads the heavy pose model (model_complexity=2, as in
# training) on first use; fetch it now so the container works offline.
RUN python -c "import numpy as np, mediapipe as mp; \
p = mp.solutions.pose.Pose(static_image_mode=True, model_complexity=2); \
p.process(np.zeros((256, 256, 3), np.uint8)); p.close(); print('pose model ready')"

# Inference code only: the modules PACEPredictor imports.
COPY src/inference_api.py src/model.py src/calibration.py src/sequence.py \
     src/attribution.py src/preprocess.py /app/src/

# The released ensemble: 3 outer folds x 5 seeds = 15 members.
COPY models/release/manifest.json models/release/pace_fold*_seed*.pt /app/models/release/
RUN test "$(ls /app/models/release/*.pt | wc -l)" -eq 15

COPY deploy/server/app.py /app/server/app.py
COPY deploy/frontend/ /app/frontend/

RUN useradd --create-home --uid 10001 pace
USER pace

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=4)"

CMD ["uvicorn", "server.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
