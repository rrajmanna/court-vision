# 🏀 Court Vision

Basketball broadcast video analysis: player/ball tracking, automatic team
assignment, court homography (top-down tactical view), ball possession,
pass/interception detection, and speed/distance tracking.

Built as a from-scratch implementation of the pipeline popularized by
[abdullahtarek/basketball_analysis](https://github.com/abdullahtarek/basketball_analysis),
with its own code and a couple of original additions layered on top (see
[Extensions](#-extensions-worth-building) below).

## ✨ Features

- Player and ball detection/tracking (YOLO + ByteTrack)
- Automatic team assignment via jersey-color clustering (K-Means, no hardcoded colors)
- Court keypoint detection + per-frame homography → top-down tactical view in meters
- Ball possession, pass, and interception detection
- Speed and distance covered, per player
- Pickled "stubs" so you're not re-running inference every time you tweak a drawer

## 📁 Project Structure

```
main.py                          orchestrates the full pipeline
configs/                         paths, thresholds, court geometry
trackers/                        PlayerTracker, BallTracker
team_assigner/                   jersey-color K-Means team assignment
court_keypoint_detector/         court landmark detection
tactical_view_converter/         homography math + per-frame court mapping
ball_aquisition/                 possession detection
pass_and_interception_detector/  pass/interception events + possession %
speed_and_distance_calculator/   court-position → speed/distance
drawers/                         overlay rendering (one class per visual element)
utils/                           bbox math, video I/O, stub caching
training_notebooks/              Colab notebooks to train each YOLO model
models/                          put your trained .pt weights here (gitignored)
videos/, output_videos/, stubs/  inputs, outputs, and cached intermediate results
```

## 🔧 Setup

```bash
python -m venv .venv && source .venv/bin/activate   # or conda
pip install -r requirements.txt
```

Or with Docker:

```bash
docker build -t court-vision .
docker run -v $(pwd)/videos:/app/videos -v $(pwd)/output_videos:/app/output_videos \
    court-vision videos/input_video.mp4 --output_video output_videos/out.mp4
```

## 🎓 Datasets & Training

You need three trained models in `models/`: `player_detector.pt`,
`ball_detector.pt`, `court_keypoint_detector.pt`.

**Player + ball detector** — Notebook: `training_notebooks/train_player_ball_detector.ipynb`
Dataset: [basketball-players-fy4c2-vfsuv](https://universe.roboflow.com/workspace-5ujvu/basketball-players-fy4c2-vfsuv)
on Roboflow Universe — CC BY 4.0, 165 images, 7 classes (Ball, Player,
Clock, Hoop, Overlay, Ref, Scoreboard). Public and ready to fork/download
with a free Roboflow account. `player_detector.pt` and `ball_detector.pt`
can both point at the same trained weights, since Ball and Player are two
classes from this one dataset — `configs/configs.py` already filters by
class name (`PLAYER_CLASS_NAMES`, `BALL_CLASS_NAMES`) so one model
serves both trackers.

**Court keypoint detector** — Notebook: `training_notebooks/train_court_keypoint_detector.ipynb`
The original project's court dataset is private, so this points at
[basketball-court-detection-2](https://universe.roboflow.com/samet-mmrat/basketball-court-detection-2-axedc)
instead — a public, actively-maintained 33-landmark dataset with
Roboflow's own [keypoint fine-tuning tutorial](https://blog.roboflow.com/train-rf-detr-keypoint/)
as a reference. **Important:** if your keypoint model's output order
doesn't match the 12-point layout in `configs/configs.py`
(`COURT_KEYPOINTS`), update that list to the matching real-world (x, y)
meters for each keypoint index in your dataset's annotation order — this
is the one piece that has to be hand-aligned to whatever dataset you
train on.

Get a free Roboflow API key at https://app.roboflow.com/settings/api.
Don't commit it — the notebooks leave the key field blank on purpose.

## 🚀 Usage

```bash
python main.py videos/input_video.mp4 --output_video output_videos/out.mp4
```

- `--no_stubs` forces fresh inference instead of using cached pickles in `stubs/`
- `--show_keypoints` overlays raw detected court keypoints (debug the homography before trusting the tactical view)

## 🧭 Build Order

If you're building this up rather than running it end-to-end on day one:

1. Player detection only (draw boxes, no tracking) → sanity-check on a still frame
2. Add ByteTrack, confirm IDs persist across occlusions
3. Team assignment on a single frame before wiring into the loop
4. Ball detection + interpolation
5. Court keypoints + homography — hardest part, validate on a handful of frames first
6. Possession / pass / interception logic (fast once 1–5 work — it's pure geometry)
7. Speed/distance
8. Wire it all into `main.py` with stub caching on

## 💡 Extensions Worth Building

- **Shot detection** — track ball trajectory near the rim keypoint to flag makes/misses; not solved cleanly in any of the open-source forks yet.
- **Shot chart / possession heatmap** — you already have top-down coordinates from `TacticalViewConverter`; a heatmap of where possessions happen is a small addition with a strong payoff.
- **Pose-based rule violations** — add a pose model (YOLO-pose/MediaPipe) on top of player boxes to flag traveling or double-dribble.
- **Auto-generated game report** — feed the possession/pass/speed summary to an LLM to produce a play-by-play recap or scouting note.

## ⚠️ Known Limitations

- `TacticalViewConverter` rebuilds homography per-frame from whatever keypoints were detected; frames with fewer than `MIN_KEYPOINTS_FOR_HOMOGRAPHY` (default 4) confidently visible produce no tactical-view position for that frame.
- `read_video` loads the whole clip into memory — fine for a few minutes of footage; switch to a streaming loop in `main.py` for full games.
- Team assignment fits once on the first frame with enough visible players; if lighting changes dramatically mid-clip, re-fit periodically.
