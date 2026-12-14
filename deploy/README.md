# PACE inference container and clinician console

A Docker image for inference only. It contains the 15 released ensemble members
(`models/release`, 3 outer folds × 5 seeds), the six source modules that
`PACEPredictor` imports, MediaPipe Pose with its heavy model (pre-fetched, so
the container runs offline) and a browser dashboard. Training,
cross-validation, data and analysis scripts are left out.

**Research software, not a medical device.** The dashboard states this on
every screen. The score is not a diagnosis, a screening result or a measure of
severity (see the main README for the cohort's limitations).

## Build and run

From the repository root:

```bash
docker build -f deploy/Dockerfile -t pace-inference:1.2.0 .
docker run --rm -p 8000:8000 pace-inference:1.2.0
```

or `docker compose -f deploy/docker-compose.yml up --build`.

Open <http://localhost:8000> for the dashboard. The same port serves the API,
so the dashboard talks to the container directly: no other backend is
involved.

## Dashboard

* **New assessment**: case ID, age, sex, recording date, assessor and notes,
  plus a video (`.mp4 .avi .mov .mkv …`) or a `(300, 33, 2)` landmark array
  (`.npy`, from `src/preprocess.py`). Case details stay in the browser tab
  (`sessionStorage`, cleared when the tab closes). Only the recording is
  uploaded, and the server deletes it once scoring is done.
* **Ensemble model score**: the calibrated mean over the 15 members, with
  the threshold, the members' range and SD, and how many members fall on the
  same side of the threshold.
* **Agreement of the 15 members**: every member's score, grouped by fold.
  Hover a dot for its logit and validation AUC.
* **Recording quality**: detected and rejected frames, onset, resolution,
  frame rate, truncation and timings, with checks flagged (short tracked
  segment, truncated video, members disagreeing, trivial selection).
* **Movement replay**: the prepared skeleton, animated, with the 15-frame
  blocks each member selected. Click a block to jump to it.
* **What the models were sensitive to**: gradient × input by body region,
  signal type and landmark, drawn on the child's mean pose.
* **Limb speed**: wrist and ankle traces, with the segments most members
  selected shaded.
* **Export JSON** and **Print report** for the record.

To serve the dashboard from somewhere else (another web server, or
`index.html` opened from disk), click the connection pill in the top bar and
enter the container's URL. Set `PACE_CORS_ORIGINS` to that origin.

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
mask and the limb speeds the dashboard plots.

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
