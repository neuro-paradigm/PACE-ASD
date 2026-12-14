"""
PACE inference service (Docker image).

Loads the 15 released ensemble members (models/release, 3 folds x 5 seeds)
once at start-up and scores uploaded recordings, given as one of:

  * a video: MediaPipe Pose runs inside the container;
  * MediaPipe Pose landmarks (.npy, (frames, 33, 2+)): image-normalised x, y
    as MediaPipe returns them, zero rows where no pose was found; extra
    columns (z, visibility) are ignored. The frame width and height in pixels
    are required, for the same pixel-unit conversion preprocessing applies;
  * a prepared PACE array (.npy, (300, 33, 2)) from src/preprocess.py.

An .npy is told apart by its content: prepared arrays are hip-centred, so the
mid-hip point is at the origin in every frame with a pose.

Endpoints
    GET  /api/health      service and model status
    GET  /api/models      the release manifest (one entry per ensemble member)
    POST /api/predict     multipart upload: "file" (video or .npy); for MediaPipe
                          landmarks also "width" and "height" (pixels), and
                          optionally "fps" and "landmarks" (auto | mediapipe | prepared)
    GET  /                the web page (static files)

Uploads are written to a temporary file only for as long as scoring takes and
are deleted afterwards; the service keeps no record of what it has scored.

Research software, not a medical device.
"""

import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

APP_DIR = Path(os.environ.get("PACE_APP_DIR", Path(__file__).resolve().parent.parent))
SRC_DIR = Path(os.environ.get("PACE_SRC_DIR", APP_DIR / "src"))
MODEL_DIR = Path(os.environ.get("PACE_MODEL_DIR", APP_DIR / "models" / "release"))
FRONTEND_DIR = Path(os.environ.get("PACE_FRONTEND_DIR", APP_DIR / "frontend"))
MAX_UPLOAD_MB = float(os.environ.get("PACE_MAX_UPLOAD_MB", "300"))
EXPECTED_MEMBERS = int(os.environ.get("PACE_EXPECTED_MEMBERS", "15"))
VERSION = "1.2.0"

sys.path.insert(0, str(SRC_DIR))
os.environ.setdefault("GLOG_minloglevel", "2")

import torch                                       # noqa: E402
from inference_api import PACEPredictor            # noqa: E402
from preprocess import normalise, pad_or_truncate   # noqa: E402
from sequence import valid_mask                    # noqa: E402

torch.set_num_threads(int(os.environ.get("PACE_TORCH_THREADS", os.cpu_count() or 1)))

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".webm", ".mpg", ".mpeg", ".wmv"}

t_load = time.perf_counter()
PREDICTOR = PACEPredictor(str(MODEL_DIR), device=os.environ.get("PACE_DEVICE", "cpu"))
LOAD_SECONDS = round(time.perf_counter() - t_load, 2)
if len(PREDICTOR.members) != EXPECTED_MEMBERS:
    raise RuntimeError(f"expected {EXPECTED_MEMBERS} ensemble members in {MODEL_DIR}, "
                       f"found {len(PREDICTOR.members)}")
MANIFEST = json.loads((MODEL_DIR / "manifest.json").read_text()) \
    if (MODEL_DIR / "manifest.json").is_file() else []
MEMBER_NAMES = [Path(p).stem for p in PREDICTOR.paths]
LOCK = threading.Lock()        # attribution touches model gradients: score one at a time

app = FastAPI(title="PACE inference", version=VERSION,
              description="Research software, not a medical device.")
origins = [o.strip() for o in os.environ.get("PACE_CORS_ORIGINS", "*").split(",") if o.strip()]
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"],
                   allow_headers=["*"])


def _kinematics(seq: np.ndarray):
    """Speed of selected landmarks per frame, as the network differences them
    (velocity = 10 x first difference, zero across undetected frames)."""
    vm = valid_mask(seq)
    vel = np.zeros_like(seq)
    vel[1:] = (seq[1:] - seq[:-1]) * 10.0
    vel[1:][~(vm[1:] & vm[:-1])] = 0
    speed = np.linalg.norm(vel, axis=-1)                       # (T, 33)
    tracks = {"left_wrist": 15, "right_wrist": 16, "left_ankle": 27, "right_ankle": 28}
    return vm, {k: np.round(speed[:, j], 4).tolist() for k, j in tracks.items()}


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


@app.get("/api/health")
def health():
    return {"status": "ok", "service": "pace-inference", "version": VERSION,
            "n_models": len(PREDICTOR.members), "expected_models": EXPECTED_MEMBERS,
            "device": str(PREDICTOR.device), "threshold": PREDICTOR.threshold,
            "load_seconds": LOAD_SECONDS, "torch_threads": torch.get_num_threads(),
            "accepts": sorted(VIDEO_EXT | {".npy"}), "max_upload_mb": MAX_UPLOAD_MB,
            "intended_use": "Research software, not a medical device."}


@app.get("/api/models")
def models():
    return {"n_models": len(PREDICTOR.members), "members": MANIFEST or
            [{"file": Path(p).name} for p in PREDICTOR.paths]}


def _is_prepared(arr: np.ndarray) -> bool:
    """Prepared arrays are hip-centred: the mid-hip point is (0, 0) in every
    frame with a pose. MediaPipe output is in image coordinates (about 0-1)."""
    vm = valid_mask(arr)
    if not vm.any():
        return arr.shape[0] == 300
    hip = (arr[vm, 23] + arr[vm, 24]) / 2.0
    return float(np.abs(hip).max()) < 1e-3


def _score_npy(tmp: str, name: str, landmarks: str, width, height, fps) -> dict:
    try:
        arr = np.load(tmp, allow_pickle=False)
    except Exception as e:
        raise HTTPException(422, f"could not read the array: {e}")
    if arr.ndim != 3 or arr.shape[1] != 33 or arr.shape[2] < 2 or arr.shape[0] < 1:
        raise HTTPException(422, f"expected landmarks of shape (frames, 33, 2), got {arr.shape}")
    arr = np.nan_to_num(arr[..., :2].astype(np.float32))
    kind = landmarks if landmarks in ("mediapipe", "prepared") else \
        ("prepared" if _is_prepared(arr) else "mediapipe")
    if kind == "prepared":
        if arr.shape[0] != 300:
            raise HTTPException(422, f"a prepared PACE array has 300 frames, got {arr.shape[0]}")
        res = PREDICTOR.predict_array(arr, Path(name).stem, name)
        res["input_type"] = "landmarks"
        return res
    if not width or not height or width <= 0 or height <= 0:
        raise HTTPException(422, "MediaPipe landmarks are in image coordinates: give the frame "
                                 "width and height in pixels of the video they came from")
    positions = pad_or_truncate(normalise(arr, width, height))
    meta = {"format": "mediapipe", "width": int(width), "height": int(height),
            "fps": float(fps) if fps and fps > 0 else None, "frames": int(arr.shape[0]),
            "frames_detected": int(valid_mask(arr).sum()),
            "truncated_frames": max(0, int(arr.shape[0]) - 300)}
    res = PREDICTOR.predict_array(positions, Path(name).stem, name)
    res["input_type"] = "mediapipe"
    res["landmarks"] = meta
    return res


@app.post("/api/predict")
def predict(file: UploadFile = File(...), landmarks: str = Form("auto"),
            width: float | None = Form(None), height: float | None = Form(None),
            fps: float | None = Form(None)):
    name = Path(file.filename or "upload").name
    ext = Path(name).suffix.lower()
    if ext != ".npy" and ext not in VIDEO_EXT:
        raise HTTPException(415, f"unsupported file type '{ext}'; send a video or a .npy landmark array")
    fd, tmp = tempfile.mkstemp(suffix=ext, prefix="pace_")
    size = 0
    try:
        with os.fdopen(fd, "wb") as fh:
            while chunk := file.file.read(1 << 20):
                size += len(chunk)
                if size > MAX_UPLOAD_MB * 1e6:
                    raise HTTPException(413, f"file larger than {MAX_UPLOAD_MB:g} MB")
                fh.write(chunk)
        t0 = time.perf_counter()
        with LOCK:
            try:
                if ext == ".npy":
                    res = _score_npy(tmp, name, landmarks.lower().strip(), width, height, fps)
                else:
                    res = PREDICTOR.predict_video(tmp)
                    res["clip_id"], res["source"] = Path(name).stem, name
                    res["input_type"] = "video"
            except HTTPException:
                raise
            except Exception as e:
                raise HTTPException(422, f"inference failed: {type(e).__name__}: {e}")
        seq = res.pop("_prepared")
        vm, speed = _kinematics(seq)
        res["checkpoints"] = MEMBER_NAMES
        res["upload_bytes"] = size
        res["total_seconds"] = round(time.perf_counter() - t0, 3)
        res["skeleton"] = {"positions": np.round(seq, 3).tolist(), "valid": vm.tolist(),
                           "speed": speed}
        return JSONResponse(_clean(res))
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass


if FRONTEND_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
