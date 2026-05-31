# Stationary Person Tracking System

This project detects people in a video, tracks their identities, and reports the person who stays stationary the longest. The final metric uses `GID` identity tracking, but the timer only counts intervals where the person is standing still for at least 2 seconds. Walking time and first-seen presence time are not counted.

## Deliverables

- Source code: `app/`, `stationary_system/`, and `run.sh`
- Notebook version: `stationary_system/stationary_system_colab.ipynb`
- Result video: generated locally as `result.mp4` after running the pipeline, not committed to this repository.
- Result metadata: generated locally as `result.json`, not required for source-code submission.
- Requirements: `requirements.txt`
- Short idea description: `SHORT_IDEA_DESCRIPTION.md`

## Method Summary

1. YOLO detects people in each video frame.
2. BoxMOT BoT-SORT tracks detections and assigns raw track IDs.
3. OSNet ReID features help reconnect short ID fragments and reduce ID switches.
4. The identity guard splits suspicious tracker IDs when appearance, color, or motion changes too much.
5. Each final `GID` is analyzed with a stationary-state machine based on foot-point movement normalized by body height.
6. Only stationary intervals longer than 2 seconds are kept for ranking.

## Current Result

Input video: `entrance.mov`

Output video from the local run: `result.mp4` (not tracked in git)

Best result from `result.json`:

- Winner: `GID 1`
- Longest stationary duration: `42.73s`
- Stationary window: `32.66s` to `75.40s`
- Raw tracklets: `107`
- Final global IDs: `70`
- Analysis mode: `gid`
- Stationary-only threshold: `2.0s`

## Project Structure

```text
.
├── app/
│   ├── main.py                 # FastAPI backend
│   ├── pipeline.py             # Detection, tracking, stitching, stationary timing
│   └── static/index.html       # Web UI
├── stationary_system/
│   ├── identity_guard.py       # ReID/color/motion ID repair logic
│   └── stationary_system_colab.ipynb
├── requirements.txt
└── run.sh                      # Start web server
```

## How to Run

Create and activate a virtual environment:

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Run the web app:

```bash
./run.sh
```

Open:

```text
http://localhost:8000
```

Upload a video and start analysis. The app will generate an annotated video, JSON result, heatmaps, and timelines locally.

## Important Configuration

The current default configuration is in `app/pipeline.py` and mirrored in the notebook:

```python
"analysis_mode": "gid"
"gid_stationary_only": True
"gid_min_stationary_s": 2.00
"draw_moving_tracks": False
```

This means the output uses `GID`, but only draws and ranks people after they have stopped for at least 2 seconds.

## Notes

- `ffmpeg` is recommended for browser-friendly H.264 video export.
- Model weights used by the current run: `yolo26n.pt` and `osnet_x1_0_msmt17.pt`.
- If running on a different machine, set `device` to `cpu`, `cuda`, or `mps` depending on hardware support.
- Large videos, input clips, trained weights, virtual environments, and generated job outputs are intentionally excluded from git.
