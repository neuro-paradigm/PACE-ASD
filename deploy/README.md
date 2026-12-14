# PACE inference container and web page

A Docker image for inference only. It contains the 15 released ensemble members
(`models/release`, 3 outer folds × 5 seeds), the six source modules that
`PACEPredictor` imports, MediaPipe Pose with its heavy model (pre-fetched, so
the container runs offline) and a simple web page for running it. Training,
cross-validation, data and analysis scripts are left out.

**Research software, not a medical device.** The web page states this
next to every result. The score is not a diagnosis, a screening result or a measure of
severity (see the main README for the cohort's limitations).

## Build and run

From the repository root:

```bash
docker build -f deploy/Dockerfile -t pace-inference:1.2.0 .
docker run --rm -p 8000:8000 pace-inference:1.2.0
```

or `docker compose -f deploy/docker-compose.yml up --build`.

Open <http://localhost:8000>. The same port serves the web page and the API,
so the page talks to the container directly: no other backend is involved.

## Web page

A single page in the style of a product site: a short introduction, one
upload card and how it works. Drop one of the following and press **Analyze**:

* a video (`.mp4 .avi .mov .mkv …`): MediaPipe Pose runs in the container;
* **MediaPipe Pose landmarks** (`.npy`), as recorded, of any length, in any of
  these layouts: `(frames, 33, 2|3|4)` (x, y, then z and visibility, which
  are ignored), flat `(frames, 66|99|132)`, or a MediaPipe Holistic vector
  `(frames, 258|1662)` (only the pose part is used). Rows of zeros or NaN mean
  no pose. Two kinds are accepted:
  * *image landmarks* (x, y from 0 to 1, as in `processed/keypoints/`): enter
    the width and height in pixels of the video they came from, because
    preprocessing converts them to pixels before centring and scaling;
  * *hip-centred landmarks*: MediaPipe world landmarks (metres, origin between
    the hips), rescaled by shoulder width as preprocessing does, or a prepared
    PACE array from `src/preprocess.py`. The models were trained on image
    landmarks, so world landmarks can give slightly different scores (0.910
    against 0.911 on the test recording below).

When a `.npy` is chosen, the page reads it in the browser and shows its
frames, layout and kind, and picks the format.

**Long recordings and frame rate.** The training clips are short (median 124
frames, about 2 s; 3 of 110 longer than 300 frames). 109 of 110 were filmed at
60 frames/s, mostly in portrait. The networks see 300 frames.
* With the frame rate entered, landmarks recorded at another rate are
  resampled to 60 frames/s (linear interpolation between frames with a pose;
  **resample to 60 fps**, on by default), so that per-frame velocity and
  acceleration are on the training scale. 300 frames are then 5 s of the
  recording.
* By default the 300 frames start at the first frame with a pose. **Start at
  frame** (an input frame number) analyzes another part. For a long
  recording, the result says which frames were analyzed and offers **Analyze
  another part**. The models score one 5 s window; parts are not combined.
* Videos follow the research pipeline unchanged: the first 300 frames, no
  resampling.

"Detect automatically" tells the kinds apart: in hip-centred arrays the
mid-hip point is within 0.05 of the origin (about 0.002 m for world
landmarks). In image landmarks it is 0.5 or more away. The result shows:

* the model score (calibrated mean of the 15 members) on a 0–1 bar with the
  threshold, and whether it is above or below it;
* the details: models in agreement, spread across models, frames with the
  body tracked, frames discarded, input, frame rate (and resampling), the
  frames analyzed, and processing time;
* a note when too little of the recording was tracked, only part of it was
  analyzed, or the models disagree;
* a **movement replay**: the tracked skeleton, animated (play, pause, scrub,
  0.5–2× speed), above a timeline of the 15-frame blocks showing what fraction
  of the 15 models selected each one. Click a block to jump to it.

**Download details (JSON)** saves the full output (every member's score, the
selected segments and the attribution shares; the skeleton is left out). The browser keeps nothing
except the server address. The server deletes each upload once it is scored.

To serve the page from somewhere else (another web server, or `index.html`
opened from disk), click the status pill in the top bar and enter the
container's URL. Set `PACE_CORS_ORIGINS` to that origin.

## API

| Method | Path | |
|---|---|---|
| GET | `/api/health` | status, number of members loaded (must be 15), device |
| GET | `/api/models` | the release manifest: fold, seed, validation AUC, Platt parameters per member |
| POST | `/api/predict` | multipart: `file` (video or `.npy`). For `.npy`: `width` and `height` in pixels (image landmarks), `fps`, `start` (input frame where the 300 frames begin; default the first pose), `match_fps` (resample to 60 fps when `fps` is given; default `true`), `landmarks` = `auto` (default), `mediapipe` or `prepared` (hip-centred) |
| GET | `/docs` | interactive OpenAPI page |

```bash
curl -F "file=@processed/features/asd_1.npy" http://localhost:8000/api/predict
curl -F "file=@processed/keypoints/asd_1.npy" -F width=1080 -F height=1920 http://localhost:8000/api/predict
curl -F "file=@recording.npy" -F width=1920 -F height=1080 -F fps=30 -F start=600 http://localhost:8000/api/predict
```

The response carries the fields of `result.json`, `selected_events.json`
(`selection`) and `attribution.json` (`attribution`) described in
`docs/inference.md`. It adds `skeleton`: the prepared positions, the validity
mask and the limb speeds. `input_type` is `video`, `mediapipe` or
`landmarks` (hip-centred). For `.npy` input, `landmarks` records the format
(`mediapipe`, `prepared` or `hip_centred`) and layout, the frame size and rate
given, whether it was resampled, the number of frames and the window
analyzed (`window_start_frame`, `window_frames`, `window_seconds`,
`frames_outside_window`).

## Settings (environment variables)

| Variable | Default | |
|---|---|---|
| `PACE_CORS_ORIGINS` | `*` | comma-separated origins allowed to call the API |
| `PACE_MAX_UPLOAD_MB` | `300` | upload size limit |
| `PACE_TORCH_THREADS` | CPU count | PyTorch intra-op threads |
| `PACE_DEVICE` | `cpu` | the image ships CPU PyTorch |

## Checks done on this image

* `asd_1.npy` scored in the container reproduces
  `examples/expected_output/asd_1` exactly: probability 0.158868, SD 0.09667,
  the same members' scores, selected blocks and attribution shares.
* The raw video of the same child (`video.avi`, 129 frames, 1080 × 1920,
  60 fps) scored from the video in the container also gives 0.158868. Pose
  extraction took about 28 s on CPU and the networks about 1.5 s.
* A long recording made directly with MediaPipe: six walking videos joined
  (1,991 frames at 60 fps, 33 s), copied at 30 fps (996 frames), with MediaPipe
  Pose run in the container. The 30 fps video and its landmarks saved as
  `(T, 33, 2)`, `(T, 33, 4)` with NaN gaps, `(T, 132)`, `(T, 99)`, Holistic
  `(T, 1662)` and float64 all score 0.91106 without resampling. World
  landmarks score 0.910. Resampled to 60 fps, 5 s windows starting every
  5 s across the recording score 0.910–0.916.
* The raw MediaPipe landmarks of the same child (`processed/keypoints/asd_1.npy`,
  1080 × 1920) also give 0.158868, and `td_12` (716 × 1540) gives 0.142281,
  the same as its prepared array.

## Differences from the research environment

MediaPipe 0.10.14, which the reported results used, is no longer on PyPI for
Linux. The image uses **0.10.15**, with the same heavy pose model file (same
SHA-256 as 0.10.14's). On the video checked above, the landmarks and the score
were identical. Other videos may differ slightly. PyTorch is the CPU build of
the same version (2.1.2).
