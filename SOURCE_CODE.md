# Source Code

Main source files:

```text
app/main.py
app/pipeline.py
app/static/index.html
stationary_system/identity_guard.py
stationary_system/stationary_system_colab.ipynb
run.sh
```

## File Roles

`app/main.py`

FastAPI backend. Handles upload jobs, progress streaming, and serving result files.

`app/pipeline.py`

Main processing pipeline. It performs video loading, YOLO person detection, BoxMOT tracking, ReID embedding extraction, identity stitching, stationary-time analysis, video rendering, heatmap generation, timeline generation, and JSON export.

`stationary_system/identity_guard.py`

Identity repair module. It uses ReID embeddings, HSV color histograms, temporal gaps, foot-point distance, and motion checks to reduce ID switches.

`app/static/index.html`

Frontend web UI for uploading videos, monitoring progress, and viewing result video/tables/heatmaps.

`stationary_system/stationary_system_colab.ipynb`

Notebook version of the same workflow for step-by-step execution and debugging.

`run.sh`

Convenience script to activate the virtual environment and start the FastAPI server.

## Current Core Logic

The final ranking uses `GID` identities, but only stationary intervals are counted:

```python
"analysis_mode": "gid"
"gid_stationary_only": True
"gid_min_stationary_s": 2.00
"draw_moving_tracks": False
```

This means moving people are ignored in the final output, and a person must stop for at least 2 seconds before their stationary time is counted.
