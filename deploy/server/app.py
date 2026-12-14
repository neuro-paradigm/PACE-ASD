"""
PACE inference service (Docker image).

Loads the 15 released ensemble members (models/release, 3 folds x 5 seeds)
once at start-up and scores uploaded recordings, given as one of:

  * a video: MediaPipe Pose runs inside the container;
  * MediaPipe Pose image landmarks (.npy): x, y from 0 to 1 as MediaPipe
    returns them; the frame width and height in pixels are required, for the
    pixel-unit conversion preprocessing applies;
  * hip-centred landmarks (.npy): a prepared PACE array from
    src/preprocess.py, or MediaPipe world landmarks (rescaled by shoulder width).

Landmark arrays may be (frames, 33, 2|3|4), flat (frames, 66|99|132) or a
MediaPipe Holistic vector (frames, 258|1662), of any length; rows of zeros or
NaN mean no pose. Hip-centred arrays are recognised by their mid-hip point
being at the origin. With the frame rate given, a recording is resampled to
the 60 frames/s of the training videos (match_fps). The networks see 300
frames. Up to 3 s of pose is scored in one pass, as in the research
pipeline. A longer recording is scored whole (whole=true, the default): 2 s
windows (the length of a typical training clip, zero-padded to 300 frames)
every second, each scored by the 15 members, and the window scores
averaged. With "start" (an input frame number) one 2 s window from that frame
is scored. Videos go through the same steps after
MediaPipe Pose; a video of up to 300 frames scores as in the research
pipeline. The response warns when body proportions or leg movement are
outside what the training videos showed.

Endpoints
    GET  /api/health      service and model status
    GET  /api/models      the release manifest (one entry per ensemble member)
    POST /api/predict     multipart upload: "file" (video or .npy); for MediaPipe
                          landmarks also "width" and "height" (pixels), and
                          optionally "fps", "start", "match_fps", "whole"
                          and "landmarks" (auto | mediapipe | prepared)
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
from fastapi.middleware.gzip import GZipMiddleware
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
from preprocess import extract_keypoints_from_video, normalise, pad_or_truncate  # noqa: E402
from sequence import prepare_sequence, valid_mask  # noqa: E402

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
app.add_middleware(GZipMiddleware, minimum_size=2048)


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


TRAIN_FPS = 60.0          # 109 of the 110 training videos were recorded at 60 frames/s
WINDOW = 300              # frames the networks see

# Saved layouts of MediaPipe Pose output: values per frame -> values per landmark.
# 258 and 1662 are the usual MediaPipe Holistic vectors (pose 33 x 4 first,
# then hands, then face); only the pose part is used.
FLAT_LAYOUTS = {66: 2, 99: 3, 132: 4, 258: 4, 1662: 4}


def _as_landmarks(arr: np.ndarray):
    """Any common saved layout -> (frames, 33, 2) x, y, and a description."""
    if arr.dtype.kind not in "fiu":
        raise HTTPException(422, f"expected a numeric array, got dtype {arr.dtype}")
    if arr.ndim == 3 and arr.shape[1] == 33 and arr.shape[2] >= 2:
        layout = f"(frames, 33, {arr.shape[2]})"
    elif arr.ndim == 2 and arr.shape[1] in FLAT_LAYOUTS:
        k = FLAT_LAYOUTS[arr.shape[1]]
        layout = f"(frames, {arr.shape[1]}): pose as 33 x {k}" + \
            (", MediaPipe Holistic (hands and face ignored)" if arr.shape[1] > 132 else "")
        arr = arr[:, :33 * k].reshape(len(arr), 33, k)
    elif arr.ndim == 3 and arr.shape[0] == 33 and arr.shape[2] >= 2:
        layout = f"(33, frames, {arr.shape[2]}), transposed"
        arr = arr.transpose(1, 0, 2)
    else:
        raise HTTPException(422, f"unrecognised landmark array of shape {arr.shape}: expected "
                                 "(frames, 33, 2|3|4) or (frames, 66|99|132), or a MediaPipe "
                                 "Holistic vector (frames, 258|1662)")
    if len(arr) < 1:
        raise HTTPException(422, "the array has no frames")
    xy = arr[..., :2].astype(np.float32)
    xy[~np.isfinite(xy).all(axis=(1, 2))] = 0.0      # NaN/inf rows = no pose in that frame
    return xy, layout


def _is_hip_centred(arr: np.ndarray) -> bool:
    """Prepared PACE arrays (mid-hip exactly at the origin) and MediaPipe world
    landmarks (origin between the hips; the mid-hip point is a few mm off it)
    are hip-centred. In MediaPipe image landmarks (x, y from 0 to 1) the
    mid-hip point is 0.5 or more from the origin in practice."""
    vm = valid_mask(arr)
    if not vm.any():
        return False
    hip = (arr[vm, 23] + arr[vm, 24]) / 2.0
    return float(np.median(np.linalg.norm(hip, axis=-1))) < 0.05


def _resample(arr: np.ndarray, fps_in: float, fps_out: float) -> np.ndarray:
    """Linear interpolation in time between frames with a pose; an output
    frame whose nearest input frame has no pose stays empty."""
    vm = valid_mask(arr)
    n_out = max(1, int(round((len(arr) - 1) * fps_out / fps_in)) + 1)
    t = np.arange(n_out) * fps_in / fps_out
    i0 = np.clip(np.floor(t).astype(int), 0, len(arr) - 1)
    i1 = np.clip(i0 + 1, 0, len(arr) - 1)
    w = (t - i0)[:, None, None].astype(np.float32)
    out = (1 - w) * arr[i0] + w * arr[i1]
    both = vm[i0] & vm[i1]
    near = np.where(w[:, 0, 0] < 0.5, i0, i1)
    out[~both] = arr[near[~both]]                   # at the edge of a gap: nearest frame
    out[~vm[near]] = 0.0
    return out.astype(np.float32)


# Training clips were short: tracked frames median 105 (TD) and 130 (ASD); no TD
# clip had more than 188, while 15 ASD clips had over 200. A 300-frame window
# filled with walking is therefore outside what the TD clips showed, and the
# models score it towards ASD (TD clips extended to 300 frames: median 0.39,
# 38% above threshold, against 0.15 and 0% as recorded). Recordings longer
# than SINGLE_MAX are therefore scored in training-length windows.
SINGLE_MAX = 180          # up to 3 s of pose: one pass, as the research pipeline
WIN = 120                 # longer: 2 s windows (zero-padded to 300 as the clips were)
STRIDE = 60               # one every second
MAX_WINDOWS = 400         # longer recordings get a wider stride
MIN_POSE = 60             # a window is scored only with at least 1 s of tracked pose
# Ranges seen in the 110 training clips (1st-99th percentile, wider bounds used):
#  torso length / shoulder width in pixels: 0.84-2.91 (all clips 0.66-3.5)
#  mean per-frame movement of knees and ankles at 60 fps: 1st percentile 0.011
RATIO_RANGE = (0.6, 3.6)
MIN_LEG_SPEED = 0.01


def _load_npy(tmp: str, landmarks: str, width, height):
    try:
        raw = np.load(tmp, allow_pickle=False)
    except Exception as e:
        raise HTTPException(422, f"could not read the array: {e}")
    arr, layout = _as_landmarks(raw)
    centred = _is_hip_centred(arr)
    if landmarks == "prepared" and not centred:
        raise HTTPException(422, "this array is not hip-centred: it looks like MediaPipe image "
                                 "landmarks. Choose MediaPipe Pose and give the frame width and height")
    if landmarks == "mediapipe" and centred:
        raise HTTPException(422, "this array is already hip-centred (a prepared array or MediaPipe "
                                 "world landmarks), not MediaPipe image landmarks: choose "
                                 "'Detect automatically'")
    if not valid_mask(arr).any():
        raise HTTPException(422, "no frame of the array contains a pose")
    if not centred and not (width and height and width > 0 and height > 0):
        raise HTTPException(422, "these are MediaPipe image landmarks (x, y from 0 to 1): give the "
                                 "frame width and height in pixels of the video they came from")
    return arr, layout, centred


def _leg_speed(P: np.ndarray, fps_an: float) -> float:
    """Median per-frame movement of knees and ankles, on the 60 fps scale."""
    vm = valid_mask(P)
    ok = vm[1:] & vm[:-1]
    if not ok.any():
        return 0.0
    d = np.linalg.norm(P[1:, [25, 26, 27, 28]] - P[:-1, [25, 26, 27, 28]], axis=-1).mean(1)
    return float(np.median(d[ok])) * fps_an / TRAIN_FPS


def _body_ratio(arr: np.ndarray, width, height) -> float | None:
    """Median torso length / shoulder width, in pixels (image landmarks) or as given."""
    vm = valid_mask(arr)
    if not vm.any():
        return None
    p = arr[vm] * (np.array([width, height], np.float32) if width and height else 1.0)
    sw = np.linalg.norm(p[:, 11] - p[:, 12], axis=1)
    torso = np.linalg.norm((p[:, 11] + p[:, 12]) / 2 - (p[:, 23] + p[:, 24]) / 2, axis=1)
    ok = sw > 1e-6
    return float(np.median(torso[ok] / sw[ok])) if ok.any() else None


def _score_landmarks(arr, name, centred, width, height, fps, start, match_fps, whole,
                     fmt_image="mediapipe", layout="") -> dict:
    """Score (frames, 33, 2) landmarks: one 300-frame window, or the whole
    recording as overlapping windows whose scores are averaged."""
    n_in, det_in = len(arr), int(valid_mask(arr).sum())

    # 1. frame rate: match the training videos (60 frames/s) when the rate is known
    fps_in = float(fps) if fps and fps > 0 else None
    resampled = bool(match_fps and fps_in and abs(fps_in - TRAIN_FPS) / TRAIN_FPS > 0.02)
    fps_an = TRAIN_FPS if resampled else (fps_in or TRAIN_FPS)
    to_in = (fps_in / fps_an) if resampled else 1.0       # analysis frame -> input frame
    ratio = _body_ratio(arr, None if centred else width, None if centred else height)
    if resampled:
        arr = _resample(arr, fps_in, TRAIN_FPS)

    # 2. preparation as in training, per frame: pixel units, mid-hip centring, shoulder scale
    if centred:
        vm = valid_mask(arr)
        sd = np.linalg.norm(arr[vm, 11] - arr[vm, 12], axis=-1)
        scaled = float(np.median(np.abs(sd - 1.0))) < 1e-3
        P = arr if scaled else normalise(arr)
        fmt = "prepared" if scaled else "hip_centred"
    else:
        P = normalise(arr, width, height)
        fmt = fmt_image
    P = P.astype(np.float32)

    # 3. which windows
    idx = np.flatnonzero(valid_mask(P))
    first, last = int(idx[0]), int(idx[-1])
    win = WINDOW if last - first + 1 <= SINGLE_MAX else WIN
    if start is not None and start >= 0:
        s0 = int(round(start / to_in))
        if s0 >= len(P):
            raise HTTPException(422, f"start frame {int(start)} is beyond the end of the recording "
                                     f"({n_in} frames)")
        starts, mode = [s0], "window"
    elif whole and win < WINDOW:
        span = last - win + 1 - first
        stride = max(STRIDE, int(np.ceil(span / (MAX_WINDOWS - 1))))
        starts = list(range(first, last - win + 2, stride))
        if starts[-1] + win - 1 < last:
            starts.append(last - win + 1)
        mode = "whole"
    else:
        starts, mode = [first], "window"

    # 4. score each window (attribution only for the window shown in detail)
    wins = []
    for s in starts:
        pos = pad_or_truncate(P[s:s + win])
        n_pose = int(valid_mask(pos).sum())
        if n_pose == 0 or (mode == "whole" and n_pose < MIN_POSE):
            continue
        r = PREDICTOR.predict_array(pos, Path(name).stem, name, attribution=False)
        wins.append({"s": s, "pos": pos, "r": r, "n": n_pose})
    if not wins:
        raise HTTPException(422, "no pose in the chosen window" if mode == "window" else
                                 "no window has at least 1 s of tracked pose")
    first_win = wins[0]
    res = PREDICTOR.predict_array(first_win["pos"], Path(name).stem, name)   # with attribution

    legs = [_leg_speed(w["pos"], fps_an) for w in wins]
    seg = lambda s, n: (int(round(s * to_in)), int(round((s + n) * to_in)) - 1)
    span_frames = min(win, len(P) - first_win["s"])
    a, b = seg(first_win["s"], span_frames)
    res["landmarks"] = {
        "format": fmt, "layout": layout,
        "width": int(width) if (width and not centred) else None,
        "height": int(height) if (height and not centred) else None,
        "fps": fps_in, "analysis_fps": fps_an, "resampled": resampled,
        "frames": n_in, "frames_detected": det_in,
        "duration_seconds": round(n_in / fps_in, 2) if fps_in else None,
        "window_start_frame": a, "window_end_frame": b,
        "window_start_analysis_frame": first_win["s"],
        "window_frames": span_frames,
        "window_seconds": round(span_frames / fps_an, 2),
        "frames_outside_window": int(n_in - (b - a + 1)) if mode == "window" else 0,
        "truncated_frames": max(0, int(len(P) - first_win["s"] - win)) if mode == "window" else 0,
        "body_ratio": round(ratio, 3) if ratio else None,
    }

    if mode == "whole":
        M = np.array([w["r"]["member_probabilities"] for w in wins])      # (windows, 15)
        L = np.array([w["r"]["member_logits"] for w in wins])
        member = M.mean(0)
        wp = M.mean(1)
        p = float(member.mean())
        res.update({
            "probability": round(p, 6), "probability_sd": round(float(member.std()), 6),
            "member_probabilities": [round(float(v), 6) for v in member],
            "member_logits": [round(float(v), 6) for v in L.mean(0)],
            "above_threshold": bool(p >= PREDICTOR.threshold),
            "n_detected_frames": det_in,
        })
        res["whole"] = {
            "combine": "mean of the window scores (each the mean of the 15 calibrated members)",
            "window_frames": win, "window_seconds": round(win / fps_an, 2),
            "stride_frames": (starts[1] - starts[0]) if len(starts) > 1 else win,
            "n_windows": len(wins), "n_windows_skipped": len(starts) - len(wins),
            "n_above_threshold": int((wp >= PREDICTOR.threshold).sum()),
            "median": round(float(np.median(wp)), 6), "min": round(float(wp.min()), 6),
            "max": round(float(wp.max()), 6), "sd_across_windows": round(float(wp.std()), 6),
            "windows": [{
                "start_frame": seg(w["s"], min(win, len(P) - w["s"]))[0],
                "end_frame": seg(w["s"], min(win, len(P) - w["s"]))[1],
                "start_analysis_frame": w["s"],
                "start_seconds": round(w["s"] / fps_an, 2),
                "end_seconds": round(min(w["s"] + win, len(P)) / fps_an, 2),
                "probability": round(float(w["r"]["probability"]), 6),
                "probability_sd": round(float(w["r"]["probability_sd"]), 6),
                "above_threshold": bool(w["r"]["above_threshold"]),
                "frames_with_pose": w["n"], "onset_frame": w["r"]["onset_frame"],
                "leg_movement": round(lg, 4), "little_leg_movement": bool(lg < MIN_LEG_SPEED),
                "selection": w["r"].get("selection"),
            } for w, lg in zip(wins, legs)],
        }
        # the whole prepared recording, for the replay of any window in the browser
        clean = prepare_sequence(P, PREDICTOR.max_abs, align=False)
        res["recording"] = {"fps": fps_an, "positions": np.round(clean, 3).tolist()}

    # 5. checks against the training videos
    warn = []
    if ratio and not (RATIO_RANGE[0] <= ratio <= RATIO_RANGE[1]):
        warn.append(f"Body proportions look distorted (torso {ratio:.2f} × shoulder width; "
                    f"training videos {RATIO_RANGE[0]}–{RATIO_RANGE[1]})."
                    + (" Check the frame width and height." if not centred and fmt == "mediapipe" else ""))
    still = sum(lg < MIN_LEG_SPEED for lg in legs)
    if still:
        warn.append("The legs barely move" + (f" in {still} of {len(legs)} windows" if len(legs) > 1 else "")
                    + ". The models were trained on children walking; standing or sitting tends to score high.")
    res["warnings"] = warn
    return res


@app.post("/api/predict")
def predict(file: UploadFile = File(...), landmarks: str = Form("auto"),
            width: float | None = Form(None), height: float | None = Form(None),
            fps: float | None = Form(None), start: int | None = Form(None),
            match_fps: bool = Form(True), whole: bool = Form(True)):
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
                    arr, layout, centred = _load_npy(tmp, landmarks.lower().strip(), width, height)
                    res = _score_landmarks(arr, name, centred, width, height, fps, start,
                                           match_fps, whole, layout=layout)
                    res["input_type"] = "landmarks" if centred else "mediapipe"
                else:
                    prep = PREDICTOR.cfg.get("preprocessing", {})
                    raw, meta = extract_keypoints_from_video(tmp, return_meta=True, **{
                        k: prep[k] for k in ("model_complexity", "smooth_landmarks",
                                             "min_detection_confidence", "min_tracking_confidence")
                        if k in prep})
                    meta["pose_seconds"] = round(time.perf_counter() - t0, 3)
                    if not valid_mask(raw).any():
                        raise HTTPException(422, "no person was detected in the video")
                    res = _score_landmarks(raw, name, False, meta["width"], meta["height"],
                                           meta["fps"] if meta["fps"] > 1 else None, start,
                                           match_fps, whole, fmt_image="video", layout="video")
                    meta["truncated_frames"] = res["landmarks"]["truncated_frames"]
                    res["video"] = meta
                    res["input_type"] = "video"
                res["mode"] = "whole" if "whole" in res else "window"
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
