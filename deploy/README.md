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

**Long recordings and frame rate.** The training clips are short: tracked
frames median 105 for typically developing (TD) children and 130 for autistic
children. No TD clip had more than 188 tracked frames (about 3 s), while 15
autistic clips had over 200. 109 of 110 clips were filmed at 60 frames/s,
mostly in portrait. The networks see 300 frames, zero-padded as the clips
were.
* With the frame rate entered, a recording at another rate is resampled to
  60 frames/s (linear interpolation between frames with a pose; **resample
  to 60 fps**, on by default), so that per-frame velocity and acceleration
  are on the training scale.
* Up to 3 s of pose (180 frames at 60 fps) is scored in one pass, as in the
  research pipeline.
* A longer recording is **scored whole**: 2 s windows (the length of a
  typical training clip) every second, each scored by the 15 models, and the
  window scores averaged. Windows with under 1 s of tracked pose are
  skipped. The result shows the whole-recording score, how many windows are
  above the threshold and their range, and a **score over the recording**
  chart (one bar per window). Click a bar to replay that window.
* Why not longer windows: when the window is filled with more walking than
  any TD training clip had, the models score it towards autism. TD clips
  extended to 300 frames (played forward then backward, so with no jumps)
  scored median 0.39, with 38% above the threshold, against 0.15 and 0% as
  recorded.
* **Start at frame** (an input frame number) scores one 2 s window from that
  frame instead. **Analyze another part** keeps the file and settings.
* Videos go through the same steps after MediaPipe Pose. A video with up to
  3 s of pose scores as in the research pipeline.

The result warns when:
* body proportions are far from the training videos (torso length / shoulder
  width outside 0.6–3.6; the training clips were 0.66–3.5). This happens when
  image landmarks are given the wrong frame size. TD clips given a landscape
  1920 × 1080 size instead of their portrait size scored median 0.67, with
  58% above the threshold;
* the legs barely move (training clips: 1st percentile of knee and ankle
  movement 0.011 per frame at 60 fps). Standing or sitting scores high: TD
  clips frozen on one frame scored median 0.65.

"Detect automatically" tells the kinds apart: in hip-centred arrays the
mid-hip point is within 0.05 of the origin (about 0.002 m for world
landmarks). In image landmarks it is 0.5 or more away. The result shows:

* the model score (calibrated mean of the 15 members) on a 0–1 bar with the
  threshold, and whether it is above or below it;
* the details: models in agreement, spread across models, frames with the
  body tracked, input, frame rate (and resampling), the frames analyzed,
  processing time, and for a whole recording the windows above threshold and
  the range of window scores;
* the warnings above, and a note when too little of the recording was
  tracked, the score changes along the recording, only part of it was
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
| POST | `/api/predict` | multipart: `file` (video or `.npy`). For `.npy`: `width` and `height` in pixels (image landmarks), `fps`, `start` (input frame where one 2 s window begins), `whole` (score a long recording in windows; default `true`), `match_fps` (resample to 60 fps when `fps` is given; default `true`), `landmarks` = `auto` (default), `mediapipe` or `prepared` (hip-centred) |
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
`frames_outside_window`), and `body_ratio`. Videos have the same `landmarks`
block. `mode` is `window` or `whole`. For a whole recording, `probability`
is the mean of the window scores. `member_probabilities` holds each member's
mean over the windows. `whole` lists every window (frames, seconds, score,
spread, tracked frames, leg movement, selected blocks) and summary figures.
`recording` holds the prepared positions for the replay; the page leaves it
and `skeleton` out of the JSON download. `warnings` lists the checks that
failed.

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
  landmarks score 0.910. Scored whole (resampled to 60 fps, 33 windows of
  2 s), it gives 0.863; 32 of 33 windows are above the threshold.
* A recording alternating TD and autistic clips (prepared arrays of
  `td_12, td_9, td_20, asd_2, asd_3, td_10, td_15, asd_5, asd_8` joined,
  1,671 frames). The 2 s windows over the TD stretches score 0.13–0.19. Over
  the autistic stretches they score 0.30–0.85. The whole-recording score is
  0.378. With 5 s windows, the TD stretches scored 0.32–0.44.
* The raw MediaPipe landmarks of the same child (`processed/keypoints/asd_1.npy`,
  1080 × 1920) also give 0.158868, and `td_12` (716 × 1540) gives 0.142281,
  the same as its prepared array.

## Differences from the research environment

MediaPipe 0.10.14, which the reported results used, is no longer on PyPI for
Linux. The image uses **0.10.15**, with the same heavy pose model file (same
SHA-256 as 0.10.14's). On the video checked above, the landmarks and the score
were identical. Other videos may differ slightly. PyTorch is the CPU build of
the same version (2.1.2).
