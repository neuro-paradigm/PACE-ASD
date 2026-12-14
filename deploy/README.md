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
upload card, how it works, and the limitations. Drop a video (`.mp4 .avi
.mov .mkv …`) or a `(300, 33, 2)` landmark array (`.npy`, from
`src/preprocess.py`) and press **Analyze**. The result shows:

* the model score (calibrated mean of the 15 members) on a 0–1 bar with the
  threshold, and whether it is above or below it;
* the details: models in agreement, spread and range across models, frames
  with the body tracked, frames discarded, input size, frame rate and
  processing time;
* a note when too little of the recording was tracked, the video was cut to
  300 frames, or the models disagree;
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
| POST | `/api/predict` | multipart field `file`: a video or a `.npy` landmark array |
| GET | `/docs` | interactive OpenAPI page |

```bash
curl -F "file=@processed/features/asd_1.npy" http://localhost:8000/api/predict
```

The response carries the fields of `result.json`, `selected_events.json`
(`selection`) and `attribution.json` (`attribution`) described in
`docs/inference.md`. It adds `skeleton`: the prepared positions, the validity
mask and the limb speeds.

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

## Differences from the research environment

MediaPipe 0.10.14, which the reported results used, is no longer on PyPI for
Linux. The image uses **0.10.15**, with the same heavy pose model file (same
SHA-256 as 0.10.14's). On the video checked above, the landmarks and the score
were identical. Other videos may differ slightly. PyTorch is the CPU build of
the same version (2.1.2).
