"""
FootTrack Analytics — FastAPI backend
"""
from __future__ import annotations

import asyncio
import json
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from app.pipeline import DEFAULT_CFG, run_pipeline

# ── App setup ──────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent.parent
JOBS_DIR = BASE_DIR / "jobs"
JOBS_DIR.mkdir(exist_ok=True)

app = FastAPI(title="FootTrack Analytics")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

executor = ThreadPoolExecutor(max_workers=2)

# in-memory job store: job_id -> state dict
_jobs: dict[str, dict[str, Any]] = {}


def _state_path(job_dir: Path) -> Path:
    return job_dir / "state.json"


def _save_state(job_id: str, job_dir: Path):
    """Persist job state to disk so it survives server restarts."""
    state = {k: v for k, v in _jobs[job_id].items() if k != "result"}
    if _jobs[job_id].get("result"):
        state["has_result"] = True
    _state_path(job_dir).write_text(json.dumps(state))


def _load_existing_jobs():
    """On startup, rebuild _jobs from completed job dirs on disk."""
    for job_dir in sorted(JOBS_DIR.iterdir()):
        if not job_dir.is_dir():
            continue
        state_file = _state_path(job_dir)
        result_file = job_dir / "result.json"
        job_id = job_dir.name
        if result_file.exists():
            try:
                result = json.loads(result_file.read_text())
                _jobs[job_id] = {"status": "done", "progress": 100.0,
                                  "message": "Done!", "result": result, "error": None}
            except Exception:
                pass
        elif state_file.exists():
            try:
                state = json.loads(state_file.read_text())
                if state.get("status") in ("running", "queued"):
                    state["status"] = "error"
                    state["error"] = "Server restarted while job was running"
                _jobs[job_id] = {**{"result": None, "error": None}, **state}
            except Exception:
                pass


_load_existing_jobs()


def _make_job() -> dict:
    return {"status": "queued", "progress": 0.0, "message": "Queued", "result": None, "error": None}


def _run_job(job_id: str, source: Path, cfg: dict, job_dir: Path):
    def cb(msg: str, pct: float):
        _jobs[job_id]["message"]  = msg
        _jobs[job_id]["progress"] = float(pct)

    _jobs[job_id]["status"] = "running"
    _save_state(job_id, job_dir)
    try:
        result = run_pipeline(source, cfg, job_dir, progress_cb=cb)
        _jobs[job_id]["status"]   = "done"
        _jobs[job_id]["progress"] = 100.0
        _jobs[job_id]["result"]   = result
        _save_state(job_id, job_dir)
    except Exception as exc:
        _jobs[job_id]["status"] = "error"
        _jobs[job_id]["error"]  = str(exc)
        _save_state(job_id, job_dir)


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.post("/jobs")
async def create_job(
    video: UploadFile,
    config: str = Form("{}"),
):
    job_id  = str(uuid.uuid4())
    job_dir = JOBS_DIR / job_id
    job_dir.mkdir(parents=True)

    # Save uploaded video
    video_path = job_dir / (video.filename or "video.mp4")
    content = await video.read()
    video_path.write_bytes(content)

    # Merge user config with defaults — resolve weight paths to absolute
    user_cfg = json.loads(config)
    cfg = {**DEFAULT_CFG, **user_cfg}
    for key in ("weights", "reid_weights"):
        p = Path(cfg[key])
        if not p.is_absolute():
            cfg[key] = str(BASE_DIR / p)

    _jobs[job_id] = _make_job()
    asyncio.get_running_loop().run_in_executor(executor, _run_job, job_id, video_path, cfg, job_dir)

    return {"job_id": job_id}


@app.get("/jobs/{job_id}")
async def get_job(job_id: str):
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "Job not found")
    return job


@app.get("/jobs/{job_id}/stream")
async def stream_job(job_id: str):
    """Server-Sent Events stream for live progress."""
    if job_id not in _jobs:
        raise HTTPException(404, "Job not found")

    async def generate():
        while True:
            job = _jobs.get(job_id, {})
            yield f"data: {json.dumps(job)}\n\n"
            if job.get("status") in ("done", "error"):
                break
            await asyncio.sleep(0.8)

    return StreamingResponse(generate(), media_type="text/event-stream",
                              headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


def _job_file(job_id: str, filename: str) -> Path:
    path = JOBS_DIR / job_id / filename
    if not path.exists():
        raise HTTPException(404, f"{filename} not found")
    return path


@app.get("/jobs/{job_id}/video")
async def get_video(job_id: str):
    path = _job_file(job_id, "result.mp4")
    return FileResponse(str(path), media_type="video/mp4",
                        headers={"Accept-Ranges": "bytes"})


@app.get("/jobs/{job_id}/heatmap/{mode}")
async def get_heatmap(job_id: str, mode: str):
    if mode not in ("gid", "site"):
        raise HTTPException(400, "mode must be 'gid' or 'site'")
    path = _job_file(job_id, f"heatmap_{mode}.png")
    return FileResponse(str(path), media_type="image/png")


@app.get("/jobs/{job_id}/timeline/{mode}")
async def get_timeline(job_id: str, mode: str):
    if mode not in ("gid", "site"):
        raise HTTPException(400, "mode must be 'gid' or 'site'")
    path = _job_file(job_id, f"timeline_{mode}.png")
    return FileResponse(str(path), media_type="image/png")


@app.get("/jobs/{job_id}/json")
async def get_json(job_id: str):
    path = _job_file(job_id, "result.json")
    return JSONResponse(json.loads(path.read_text()))


# ── Static frontend ────────────────────────────────────────────────────────────
app.mount("/", StaticFiles(directory=str(BASE_DIR / "app" / "static"), html=True), name="static")
