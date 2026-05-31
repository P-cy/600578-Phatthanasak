"""
Two-pass person-tracking pipeline.
Pass 1: YOLO + BoT-SORT/StrongSORT + OSNet ReID → raw tracklet rows in RAM.
Pass 2: stitch → GID presence + stationary-site dwell → video + heatmap + timeline.
"""
from __future__ import annotations

import json
import subprocess
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from enum import Enum, auto
from pathlib import Path
from statistics import median
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ultralytics import YOLO
from boxmot import BotSort, StrongSort
from stationary_system.identity_guard import (
    crop_color_hist,
    _norm_embedding,
    _row_unit_id,
    split_identity_segments,
    stitch_tracklets,
)

# ── Default config (matches stationary_system_colab.ipynb) ────────────────────
DEFAULT_CFG: dict = {
    "weights":      "yolo26n.pt",
    "reid_weights": "osnet_x1_0_msmt17.pt",
    "tracker_type": "botsort",
    "device":       "mps",
    "conf":   0.30,
    "imgsz":  832,
    "stride": 1,
    # stitching (identity_guard thresholds)
    "appearance_threshold":           0.60,
    "stitch_color_threshold":         0.42,
    "max_gap_s":                      1.00,
    "max_walking_speed_px_per_s":     250,
    "max_walking_speed_body_heights_s": 1.50,
    "stitch_max_jump_body_heights":   1.00,
    "occlusion_max_gap_s":            0.00,
    "occlusion_appearance_threshold": 0.92,
    "occlusion_max_jump_body_heights": 0.35,
    "occlusion_max_speed_body_heights_s": 0.00,
    "overlap_eps_s": 0.25,
    # identity guard (enable by default — key improvement over old notebook)
    "enable_identity_split":                True,
    "segment_min_cosine":                   0.54,
    "segment_min_color_similarity":         0.45,
    "segment_combined_min_similarity":      0.58,
    "segment_hard_embedding_min":           0.30,
    "segment_hard_color_min":               0.28,
    "segment_max_gap_s":                    1.20,
    "segment_max_speed_body_heights_s":     8.00,
    "segment_max_center_jump_body_heights": 1.20,
    "segment_max_area_ratio":               4.00,
    "segment_warmup_rows":                  8,
    "segment_bad_streak":                   4,
    # switch repair
    "switch_repair_max_gap_s":              0.80,
    "switch_repair_max_overlap_s":          0.35,
    "switch_repair_max_dist_body_heights":  0.85,
    "switch_repair_appearance_threshold":   0.55,
    "switch_repair_color_threshold":        0.38,
    "same_spot_reentry_max_gap_s":          0.85,
    "same_spot_reentry_max_dist_body_heights": 0.12,
    "same_spot_reentry_color_threshold":    0.52,
    "same_spot_reentry_embedding_threshold": 0.35,
    # BoT-SORT
    "botsort_track_high_thresh":   0.50,
    "botsort_new_track_thresh":    0.70,
    "botsort_track_buffer":        120,
    "botsort_match_thresh":        0.80,
    "botsort_proximity_thresh":    0.70,
    "botsort_appearance_thresh":   0.25,
    "botsort_fuse_first_associate": False,
    # StrongSORT
    "strongsort_min_conf":      0.25,
    "strongsort_max_cos_dist":  0.23,
    "strongsort_max_iou_dist":  0.80,
    "strongsort_max_age":       90,
    "strongsort_n_init":        2,
    "strongsort_nn_budget":     100,
    "strongsort_mc_lambda":     0.995,
    "strongsort_ema_alpha":     0.90,
    "show_realtime_leader": False,
    "leader_min_s":         5.00,
    "analysis_mode":       "gid",
    "gid_stationary_only": True,
    "gid_min_stationary_s": 2.00,
    "draw_moving_tracks":  False,
    "site_label":         "DID",
    "site_min_interval_s":  0.80,
    "site_min_total_s":     1.50,
    "site_match_max_gap_s": 12.00,
    "site_match_radius_body_heights":   0.32,
    "site_match_drift_body_heights_s":  0.03,
    "site_appearance_threshold":        0.20,
    "site_overlap_eps_s":               0.25,
    "speed_thresh_enter": 0.20,
    "speed_thresh_exit":  0.30,
    "smooth_window_s":    0.60,
    "stationary_entry_window_s": 0.50,
    "max_gap_dwell_s":    1.00,
    "min_presence_s":     1.00,
    "min_box_h":         40.0,
}

# ── Dwell state machine ────────────────────────────────────────────────────────

class State(Enum):
    MOVING     = auto()
    STATIONARY = auto()
    EXITED     = auto()


@dataclass
class Interval:
    t_start: float
    t_end:   float
    @property
    def duration(self): return self.t_end - self.t_start


@dataclass
class DwellResult:
    global_id: int
    intervals: List[Interval] = field(default_factory=list)
    total_stationary_s: float = 0.0
    @property
    def longest_interval(self):
        return max(self.intervals, key=lambda i: i.duration) if self.intervals else None
    @property
    def longest_duration(self):
        iv = self.longest_interval
        return iv.duration if iv else 0.0


def _foot_speed(window: list) -> float:
    if len(window) < 2: return 0.0
    dt = window[-1]["t"] - window[0]["t"]
    if dt <= 1e-6: return 0.0
    dx = window[-1]["foot_x"] - window[0]["foot_x"]
    dy = window[-1]["foot_y"] - window[0]["foot_y"]
    dist  = (dx * dx + dy * dy) ** 0.5
    h_ref = median(r["y2"] - r["y1"] for r in window) or 1.0
    return (dist / h_ref) / dt


def compute_dwell(rows: List[dict], cfg: dict) -> DwellResult:
    spd_enter = cfg["speed_thresh_enter"]
    spd_exit  = cfg["speed_thresh_exit"]
    smooth_w  = cfg["smooth_window_s"]
    entry_w   = cfg.get("stationary_entry_window_s", min(0.5, smooth_w))
    max_gap   = cfg["max_gap_dwell_s"]
    min_box_h = cfg["min_box_h"]

    result  = DwellResult(global_id=rows[0]["global_id"])
    state   = State.MOVING
    window: deque = deque()
    run_start = None

    for i, row in enumerate(rows):
        if (row["y2"] - row["y1"]) < min_box_h:
            continue
        if i > 0 and (row["t"] - rows[i - 1]["t"]) > max_gap:
            if state == State.STATIONARY and run_start is not None:
                result.intervals.append(Interval(run_start, rows[i - 1]["t"]))
                run_start = None
            state = State.MOVING
            window.clear()
        window.append(row)
        while window and (row["t"] - window[0]["t"]) > smooth_w:
            window.popleft()
        speed = _foot_speed(list(window))
        window_span = row["t"] - window[0]["t"] if window else 0.0
        if state == State.MOVING and window_span >= entry_w and speed <= spd_enter:
            state, run_start = State.STATIONARY, row["t"]
        elif state == State.STATIONARY and speed > spd_exit:
            result.intervals.append(Interval(run_start, row["t"]))
            run_start, state = None, State.MOVING

    if state == State.STATIONARY and run_start is not None and rows:
        result.intervals.append(Interval(run_start, rows[-1]["t"]))
    result.total_stationary_s = sum(iv.duration for iv in result.intervals)
    return result


def _mean_embedding(rows: List[dict]):
    embs = [_norm_embedding(r.get("embedding")) for r in rows]
    embs = [e for e in embs if e is not None]
    if not embs:
        return None
    mu = np.stack(embs).mean(axis=0)
    n = np.linalg.norm(mu)
    return mu / n if n > 1e-8 else mu


def _merge_intervals(intervals: List[Interval], max_gap_s: float) -> List[Interval]:
    merged: List[Interval] = []
    for iv in sorted(intervals, key=lambda x: x.t_start):
        if not merged or iv.t_start - merged[-1].t_end > max_gap_s:
            merged.append(Interval(iv.t_start, iv.t_end))
        else:
            merged[-1].t_end = max(merged[-1].t_end, iv.t_end)
    return merged


def _append_site_segment(site: dict, seg: dict):
    w0 = site.get("weight", 0.0)
    w1 = max(0.1, seg["duration"])
    wt = w0 + w1
    site["center_x"] = (site["center_x"] * w0 + seg["center_x"] * w1) / wt
    site["center_y"] = (site["center_y"] * w0 + seg["center_y"] * w1) / wt
    site["h"]        = (site["h"] * w0 + seg["h"] * w1) / wt
    site["weight"]   = wt
    site["t_start"]  = min(site["t_start"], seg["t_start"])
    site["t_end"]    = max(site["t_end"],   seg["t_end"])
    site["intervals"].append(Interval(seg["t_start"], seg["t_end"]))
    site["rows"].extend(seg["rows"])
    site["gids"].update(seg["gids"])
    if seg["mean_emb"] is not None:
        if site["mean_emb"] is None:
            site["mean_emb"] = seg["mean_emb"]
        else:
            site["mean_emb"] = site["mean_emb"] * 0.85 + seg["mean_emb"] * 0.15
            n = np.linalg.norm(site["mean_emb"])
            site["mean_emb"] = site["mean_emb"] / n if n > 1e-8 else site["mean_emb"]


def build_stationary_sites(by_gid: Dict[int, List[dict]], cfg: dict):
    for rows in by_gid.values():
        for row in rows:
            row.pop("stationary_site_id", None)
            row.pop("stationary_site_start_s", None)

    min_interval = cfg.get("site_min_interval_s", 0.8)
    min_total    = cfg.get("site_min_total_s", 1.5)
    max_gap      = cfg.get("site_match_max_gap_s", 2.5)
    radius_bh    = cfg.get("site_match_radius_body_heights", 0.32)
    drift_bh_s   = cfg.get("site_match_drift_body_heights_s", 0.03)
    app_thr      = cfg.get("site_appearance_threshold", 0.20)
    overlap_eps  = cfg.get("site_overlap_eps_s", 0.25)
    min_box_h    = cfg["min_box_h"]

    segments: list = []
    for gid, rows in by_gid.items():
        rows = sorted(rows, key=lambda r: r["t"])
        if not rows or rows[-1]["t"] - rows[0]["t"] < cfg["min_presence_s"]:
            continue
        dwell = compute_dwell(rows, cfg)
        for iv in dwell.intervals:
            seg_rows = [r for r in rows if iv.t_start <= r["t"] <= iv.t_end and
                        (r["y2"] - r["y1"]) >= min_box_h]
            if len(seg_rows) < 2:
                continue
            t_start, t_end = seg_rows[0]["t"], seg_rows[-1]["t"]
            duration = t_end - t_start
            if duration < min_interval:
                continue
            h_vals = [max(1.0, r["y2"] - r["y1"]) for r in seg_rows]
            segments.append({
                "gid": gid, "gids": {gid}, "t_start": t_start, "t_end": t_end,
                "duration": duration,
                "center_x": float(median(r["foot_x"] for r in seg_rows)),
                "center_y": float(median(r["foot_y"] for r in seg_rows)),
                "h": float(median(h_vals) or 1.0),
                "rows": seg_rows, "mean_emb": _mean_embedding(seg_rows),
            })

    sites: list = []
    next_site_id = 1
    for seg in sorted(segments, key=lambda s: (s["t_start"], s["t_end"])):
        best = None
        for site in sites:
            gap = seg["t_start"] - site["t_end"]
            if gap < -overlap_eps or gap > max_gap:
                continue
            dist = ((seg["center_x"] - site["center_x"]) ** 2 +
                    (seg["center_y"] - site["center_y"]) ** 2) ** 0.5
            dist_bh = dist / max(1.0, (seg["h"] + site["h"]) / 2.0)
            allowed = radius_bh + max(0.0, gap) * drift_bh_s
            if dist_bh > allowed:
                continue
            sim = None
            if seg["mean_emb"] is not None and site["mean_emb"] is not None:
                sim = float(np.dot(seg["mean_emb"], site["mean_emb"]))
                if sim < app_thr and dist_bh > radius_bh * 0.5:
                    continue
            score = dist_bh + 0.05 * max(0.0, gap) - 0.10 * (sim if sim is not None else 0.0)
            if best is None or score < best[0]:
                best = (score, site)

        if best is None:
            site = {
                "site_id": next_site_id, "center_x": seg["center_x"], "center_y": seg["center_y"],
                "h": seg["h"], "weight": 0.0, "t_start": seg["t_start"], "t_end": seg["t_end"],
                "intervals": [], "rows": [], "gids": set(), "mean_emb": None,
            }
            next_site_id += 1
            sites.append(site)
        else:
            site = best[1]
        _append_site_segment(site, seg)

    site_results: Dict[int, DwellResult] = {}
    site_meta: Dict[int, dict] = {}
    by_site: Dict[int, List[dict]] = defaultdict(list)

    for site in sites:
        site_id = site["site_id"]
        intervals = _merge_intervals(site["intervals"], max_gap)
        result = DwellResult(global_id=site_id, intervals=intervals)
        result.total_stationary_s = sum(iv.duration for iv in intervals)
        if result.longest_duration < min_total:
            continue
        site_results[site_id] = result
        site_meta[site_id] = {
            "gids": sorted(site["gids"]),
            "center": (site["center_x"], site["center_y"]),
            "rows": len(site["rows"]),
        }
        for row in site["rows"]:
            row["stationary_site_id"] = site_id
            by_site[site_id].append(row)

    for site_id, rows in by_site.items():
        rows.sort(key=lambda r: r["t"])
        intervals = site_results[site_id].intervals
        for row in rows:
            for iv in intervals:
                if iv.t_start - 1e-6 <= row["t"] <= iv.t_end + 1e-6:
                    row["stationary_site_start_s"] = iv.t_start
                    break

    site_presence_start_s = {
        site_id: result.intervals[0].t_start
        for site_id, result in site_results.items()
        if result.intervals
    }
    return site_results, by_site, site_presence_start_s, site_meta


def compute_presence(rows: List[dict], cfg: dict) -> DwellResult:
    rows = sorted(rows, key=lambda r: r["t"])
    result = DwellResult(global_id=rows[0]["global_id"])
    max_gap = cfg.get("max_gap_dwell_s", 1.0)
    start = prev = rows[0]["t"]
    for row in rows[1:]:
        if row["t"] - prev > max_gap:
            result.intervals.append(Interval(start, prev))
            start = row["t"]
        prev = row["t"]
    result.intervals.append(Interval(start, prev))
    result.total_stationary_s = sum(iv.duration for iv in result.intervals)
    return result


def _filter_short_intervals(result: DwellResult, min_duration_s: float) -> DwellResult:
    result.intervals = [iv for iv in result.intervals if iv.duration >= min_duration_s]
    result.total_stationary_s = sum(iv.duration for iv in result.intervals)
    return result


def _active_interval(result: DwellResult | None, t: float) -> Interval | None:
    if result is None:
        return None
    for iv in result.intervals:
        if iv.t_start <= t <= iv.t_end:
            return iv
    return None


# ── Visualisation ──────────────────────────────────────────────────────────────

def annotate_frame(frame, frame_rows, dwell_results, global_id_map, presence_start_s, t, cfg=None):
    cfg = cfg or {}
    use_sites    = cfg.get("analysis_mode", "gid") == "stationary_site"
    gid_stationary_only = (
        not use_sites and cfg.get("gid_stationary_only", False)
    )
    min_stationary_s = cfg.get("gid_min_stationary_s", 2.0)
    draw_moving  = cfg.get("draw_moving_tracks", True)
    site_label   = cfg.get("site_label", "DID")

    elapsed_by_id: dict = {}
    for row in frame_rows:
        if use_sites:
            sid = row.get("stationary_site_id")
            if sid is None:
                continue
            first_seen = row.get("stationary_site_start_s", presence_start_s.get(sid, row["t"]))
            elapsed_by_id[sid] = max(0.0, t - first_seen)
        elif gid_stationary_only:
            gid = row.get("global_id", global_id_map.get(_row_unit_id(row), row["track_id"]))
            iv = _active_interval(dwell_results.get(gid), t)
            if iv is None:
                continue
            elapsed = max(0.0, t - iv.t_start)
            if elapsed >= min_stationary_s:
                elapsed_by_id[gid] = elapsed
        else:
            gid = row.get("global_id", global_id_map.get(_row_unit_id(row), row["track_id"]))
            first_seen = presence_start_s.get(gid, row["t"])
            elapsed_by_id[gid] = max(0.0, t - first_seen)

    leader_id = None
    if cfg.get("show_realtime_leader", False) and elapsed_by_id:
        ranked_now = sorted(elapsed_by_id.items(), key=lambda x: x[1], reverse=True)
        top_id, top_s = ranked_now[0]
        second_s = ranked_now[1][1] if len(ranked_now) > 1 else -1.0
        if top_s >= cfg.get("leader_min_s", 5.0) and top_s > second_s + 0.25:
            leader_id = top_id

    for row in frame_rows:
        gid = row.get("global_id", global_id_map.get(_row_unit_id(row), row["track_id"]))
        sid = row.get("stationary_site_id") if use_sites else None

        if use_sites and sid is None:
            if not draw_moving:
                continue
            obj_id = gid
            label  = f"TID {obj_id}"
            color, thick = (170, 170, 170), 1
        elif gid_stationary_only:
            iv = _active_interval(dwell_results.get(gid), t)
            if iv is None or gid not in elapsed_by_id:
                if not draw_moving:
                    continue
                obj_id = gid
                label = f"TID {obj_id}"
                color, thick = (170, 170, 170), 1
            else:
                obj_id = gid
                dur = elapsed_by_id[obj_id]
                is_leader = obj_id == leader_id
                color, thick = ((0, 0, 255), 3) if is_leader else ((0, 200, 0), 2)
                label = ("LEADER  " if is_leader else "") + f"GID {obj_id}  stop {dur:.1f}s"
        else:
            obj_id = sid if use_sites else gid
            dur = elapsed_by_id.get(obj_id, 0.0)
            is_leader = obj_id == leader_id
            color, thick = ((0, 0, 255), 3) if is_leader else \
                           ((0, 200, 0), 2) if dur >= cfg.get("min_presence_s", 1.0) else \
                           ((180, 180, 180), 1)
            prefix = site_label if use_sites else "GID"
            label  = ("LEADER  " if is_leader else "") + f"{prefix} {obj_id}  time {dur:.1f}s"

        x1, y1, x2, y2 = int(row["x1"]), int(row["y1"]), int(row["x2"]), int(row["y2"])
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thick)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.rectangle(frame, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
        cv2.putText(frame, label, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)

    cv2.rectangle(frame, (0, 0), (360, 30), (0, 0, 0), -1)
    cv2.putText(frame, f"t={t:6.2f}s", (8, 21),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return frame


def render_heatmap(ref_frame, rows_by_id, dwell_results, output_path: str, sigma: int = 35):
    H, W = ref_frame.shape[:2]
    heat = np.zeros((H, W), dtype=np.float32)
    for obj_id, result in dwell_results.items():
        if result.total_stationary_s < 0.5:
            continue
        for row in rows_by_id.get(obj_id, []):
            x = int(np.clip(row["foot_x"], 0, W - 1))
            y = int(np.clip(row["foot_y"], 0, H - 1))
            heat[y, x] += result.total_stationary_s
    heat = cv2.GaussianBlur(heat, (sigma * 2 + 1, sigma * 2 + 1), sigma)
    if heat.max() > 0:
        heat /= heat.max()
    colormap = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_JET)
    overlay  = cv2.addWeighted(ref_frame, 0.5, colormap, 0.5, 0)
    cv2.imwrite(output_path, overlay)


def render_timeline(dwell_results, output_path: str, top_n: int = 12, label: str = "GID"):
    ranked = sorted(dwell_results.values(), key=lambda r: r.longest_duration, reverse=True)[:top_n]
    colors = plt.cm.tab10.colors
    fig, ax = plt.subplots(figsize=(14, max(3, len(ranked) * 0.7)))
    for i, result in enumerate(ranked):
        for iv in result.intervals:
            ax.barh(i, iv.duration, left=iv.t_start, height=0.6,
                    color=colors[i % 10], alpha=0.85)
    ax.set_xlabel("Time (s)")
    ax.set_title(f"Time Intervals per {label}")
    ax.set_yticks(range(len(ranked)))
    ax.set_yticklabels([f"{label} {r.global_id}  ({r.longest_duration:.1f}s)" for r in ranked])
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


# ── Pass-1 embedding extractor ─────────────────────────────────────────────────

def _get_embeddings(tracker) -> Dict[int, np.ndarray]:
    out: Dict[int, np.ndarray] = {}
    for owner in (tracker, getattr(tracker, "tracker", None)):
        if owner is None or not hasattr(owner, "active_tracks"):
            continue
        try:
            for tr in owner.active_tracks:
                for attr in ("smooth_feat", "curr_feat"):
                    val = getattr(tr, attr, None)
                    if val is not None:
                        feat = np.array(val, dtype=np.float32).ravel()
                        n = np.linalg.norm(feat)
                        out[int(tr.track_id)] = feat / n if n > 1e-8 else feat
                        break
        except Exception:
            pass
        if out:
            return out
    owner = getattr(tracker, "tracker", None)
    try:
        for tr in getattr(owner, "tracks", []):
            if getattr(tr, "time_since_update", 1) != 0:
                continue
            feats = getattr(tr, "features", [])
            if feats:
                feat = np.array(feats[-1], dtype=np.float32).ravel()
                n = np.linalg.norm(feat)
                out[int(getattr(tr, "id", getattr(tr, "track_id", -1)))] = feat / n if n > 1e-8 else feat
    except Exception:
        pass
    return out


def _get_output_embeddings(
    tracker,
    out: np.ndarray,
    frame,
    cached: Dict[int, np.ndarray],
    debug: bool = False,
) -> Dict[int, np.ndarray]:
    """Return ReID vectors keyed by visible track id, computing missing output boxes directly."""
    out_embs = dict(cached or {})
    if out is None or not len(out):
        return out_embs

    missing = []
    missing_tids = []
    for row in out[:, [0, 1, 2, 3, 4]]:
        x1, y1, x2, y2, tid = row
        tid = int(tid)
        if tid in out_embs:
            continue
        missing.append([x1, y1, x2, y2])
        missing_tids.append(tid)

    model = getattr(tracker, "model", None)
    if missing and model is not None and hasattr(model, "get_features"):
        try:
            feats = model.get_features(np.asarray(missing, dtype=np.float32), frame)
            for tid, feat in zip(missing_tids, feats):
                feat = np.asarray(feat, dtype=np.float32).ravel()
                n = np.linalg.norm(feat)
                out_embs[tid] = feat / n if n > 1e-8 else feat
        except Exception as exc:
            if debug:
                print("embedding fallback failed:", exc)
    return out_embs


# ── Public pipeline entry point ────────────────────────────────────────────────

def run_pipeline(
    source: Path,
    cfg: dict,
    out_dir: Path,
    progress_cb: Callable[[str, float], None] | None = None,
) -> dict:
    """
    Run the full two-pass pipeline on `source` video.
    Outputs are written to `out_dir`.
    Returns the result report dict (same schema as result.json).
    """
    if progress_cb is None:
        progress_cb = lambda msg, pct: None

    source = Path(source)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Video metadata ──────────────────────────────────────────────────────────
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {source}")
    fps   = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W     = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H     = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    # ── Pass 1: Detect + Track → RAM ──────────────────────────────────────────
    progress_cb("Pass 1: Loading model…", 2)
    weights_path = Path(cfg.get("weights", DEFAULT_CFG["weights"]))
    reid_path    = Path(cfg.get("reid_weights", DEFAULT_CFG["reid_weights"]))
    tracker_type = cfg.get("tracker_type", "botsort").lower()
    device       = cfg.get("device", "mps")

    detector = YOLO(str(weights_path), task="detect")

    if tracker_type == "strongsort":
        tracker = StrongSort(
            reid_weights=reid_path, device=device, half=False,
            min_conf=cfg["strongsort_min_conf"], max_cos_dist=cfg["strongsort_max_cos_dist"],
            max_iou_dist=cfg["strongsort_max_iou_dist"], max_age=cfg["strongsort_max_age"],
            n_init=cfg["strongsort_n_init"], nn_budget=cfg["strongsort_nn_budget"],
            mc_lambda=cfg["strongsort_mc_lambda"], ema_alpha=cfg["strongsort_ema_alpha"],
        )
    else:
        tracker = BotSort(
            reid_weights=reid_path, device=device, half=False,
            track_high_thresh=cfg["botsort_track_high_thresh"],
            new_track_thresh=cfg["botsort_new_track_thresh"],
            track_buffer=cfg["botsort_track_buffer"],
            match_thresh=cfg["botsort_match_thresh"],
            proximity_thresh=cfg["botsort_proximity_thresh"],
            appearance_thresh=cfg["botsort_appearance_thresh"],
            fuse_first_associate=cfg["botsort_fuse_first_associate"],
            with_reid=True,
        )

    cap = cv2.VideoCapture(str(source))
    stride    = cfg.get("stride", 1)
    conf      = cfg.get("conf", 0.30)
    imgsz     = cfg.get("imgsz", 832)
    tracklet_rows: List[dict] = []
    frame_idx = processed = 0
    t0 = time.time()

    progress_cb("Pass 1: Detecting & tracking…", 3)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % stride == 0:
            t_cur = frame_idx / fps
            res = detector.predict(frame, classes=[0], conf=conf,
                                   imgsz=imgsz, device=device, verbose=False)[0]
            if res.boxes is not None and len(res.boxes):
                xyxy = res.boxes.xyxy.cpu().numpy()
                conf_arr = res.boxes.conf.cpu().numpy().reshape(-1, 1)
                cls_arr  = res.boxes.cls.cpu().numpy().reshape(-1, 1)
                dets = np.hstack([xyxy, conf_arr, cls_arr]).astype(np.float32)
            else:
                dets = np.empty((0, 6), dtype=np.float32)
            out = tracker.update(dets, frame)
            embeddings = _get_output_embeddings(
                tracker,
                out,
                frame,
                _get_embeddings(tracker),
                debug=cfg.get("debug_embedding_failures", False),
            )
            if out is not None and len(out):
                for row in out[:, [0, 1, 2, 3, 4]]:
                    x1, y1, x2, y2, tid = row
                    tid = int(tid)
                    tracklet_rows.append({
                        "frame_idx": int(frame_idx), "t": float(t_cur), "track_id": tid,
                        "x1": float(x1), "y1": float(y1), "x2": float(x2), "y2": float(y2),
                        "foot_x": float((x1 + x2) / 2), "foot_y": float(y2),
                        "embedding":  embeddings.get(tid),
                        "color_hist": crop_color_hist(frame, (x1, y1, x2, y2)),
                    })
            processed += 1
            pct = 3 + 57 * (processed / max(1, total // stride))
            if processed % 100 == 0:
                progress_cb(f"Pass 1: frame {processed}/{total // stride}  ({processed / max(1, time.time()-t0):.1f} fps)", pct)
        frame_idx += 1

    cap.release()
    progress_cb(f"Pass 1 done — {len(tracklet_rows)} tracklet rows", 62)

    # ── Pass 2a: Stitch ────────────────────────────────────────────────────────
    progress_cb("Pass 2a: Stitching identity segments…", 63)
    raw_ids = {r["track_id"] for r in tracklet_rows}

    if cfg.get("enable_identity_split", False):
        tracklets, segment_meta = split_identity_segments(tracklet_rows, cfg)
    else:
        tracklets = []
        segment_meta: Dict[int, dict] = {}
        for row in tracklet_rows:
            uid = row["track_id"]
            new_row = dict(row)
            new_row.update({"raw_track_id": uid, "unit_id": uid, "display_id": uid})
            tracklets.append(new_row)
            if uid not in segment_meta:
                segment_meta[uid] = {"raw_track_id": uid, "segment_index": 0,
                                     "display_id": uid, "t_start": row["t"], "t_end": row["t"], "n_rows": 0}
            segment_meta[uid]["t_end"] = row["t"]
            segment_meta[uid]["n_rows"] += 1

    unit_ids = {_row_unit_id(r) for r in tracklets}
    global_id_map, n_merges = stitch_tracklets(tracklets, cfg)
    for row in tracklets:
        row["global_id"] = global_id_map.get(_row_unit_id(row), _row_unit_id(row))

    # Compact GIDs to sequential 1..N ordered by first appearance (matches notebook)
    gid_first_seen: Dict[int, float] = {}
    for row in tracklets:
        gid = row["global_id"]
        gid_first_seen[gid] = min(gid_first_seen.get(gid, row["t"]), row["t"])
    compact_gid = {
        gid: i + 1
        for i, gid in enumerate(sorted(gid_first_seen, key=lambda g: (gid_first_seen[g], g)))
    }
    global_id_map = {uid: compact_gid.get(gid, gid) for uid, gid in global_id_map.items()}
    for row in tracklets:
        row["global_id"] = compact_gid.get(row["global_id"], row["global_id"])

    global_ids = {r["global_id"] for r in tracklets}

    by_gid: Dict[int, List[dict]] = defaultdict(list)
    for row in tracklets:
        by_gid[row["global_id"]].append(row)
    for rows in by_gid.values():
        rows.sort(key=lambda r: r["t"])

    progress_cb(f"Stitch done — {len(global_ids)} global IDs, {n_merges} merges", 65)

    # ── Pass 2b: GID stationary dwell ──────────────────────────────────────────
    gid_stationary_only = cfg.get("gid_stationary_only", False)
    gid_min_stationary_s = cfg.get("gid_min_stationary_s", 2.0)
    progress_cb("Pass 2b: Computing GID stationary time…", 67)
    gid_dwell: Dict[int, DwellResult] = {}
    for gid, rows in by_gid.items():
        if rows[-1]["t"] - rows[0]["t"] < cfg["min_presence_s"]:
            continue
        result = compute_dwell(rows, cfg) if gid_stationary_only else compute_presence(rows, cfg)
        if gid_stationary_only:
            result = _filter_short_intervals(result, gid_min_stationary_s)
        if result.longest_duration <= 0:
            continue
        gid_dwell[gid] = result
    gid_presence_start = {
        gid: (result.intervals[0].t_start if gid_stationary_only and result.intervals else rows[0]["t"])
        for gid, rows in by_gid.items()
        if rows and (result := gid_dwell.get(gid)) is not None
    }
    gid_ranked = sorted(gid_dwell.values(), key=lambda r: r.longest_duration, reverse=True)

    # ── Pass 2b: Stationary-site dwell ────────────────────────────────────────
    progress_cb("Pass 2b: Computing stationary dwell sites…", 69)
    site_results, by_site, site_presence_start, site_meta = build_stationary_sites(by_gid, cfg)
    site_ranked = sorted(site_results.values(), key=lambda r: r.longest_duration, reverse=True)

    # ── Pass 2c: Render annotated video ────────────────────────────────────────
    progress_cb("Pass 2c: Rendering annotated video…", 71)
    out_fps   = max(1.0, fps / stride)
    raw_video = str(out_dir / "result_raw.mp4")
    analysis_mode = cfg.get("analysis_mode", "stationary_site")
    if analysis_mode == "stationary_site":
        render_results = site_results
        render_presence_start = site_presence_start
    else:
        analysis_mode = "gid"
        render_results = gid_dwell
        render_presence_start = gid_presence_start
    render_cfg = {**cfg, "analysis_mode": analysis_mode}

    frame_index: Dict[int, List[dict]] = defaultdict(list)
    for row in tracklets:
        frame_index[row["frame_idx"]].append(row)

    cap    = cv2.VideoCapture(str(source))
    writer = cv2.VideoWriter(raw_video, cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (W, H))
    frame_idx = written = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % stride == 0:
            t_cur = frame_idx / fps
            annotate_frame(frame, frame_index.get(frame_idx, []),
                           render_results, global_id_map, render_presence_start, t_cur, render_cfg)
            writer.write(frame)
            written += 1
            if written % 100 == 0:
                pct = 71 + 16 * (written / max(1, total // stride))
                progress_cb(f"Rendering frame {written}/{total // stride}", pct)
        frame_idx += 1
    cap.release()
    writer.release()

    # Re-encode to H.264 for browser playback
    final_video = str(out_dir / "result.mp4")
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-i", raw_video, "-c:v", "libx264",
             "-preset", "fast", "-crf", "23", "-movflags", "+faststart", final_video],
            check=True, capture_output=True,
        )
        Path(raw_video).unlink(missing_ok=True)
    except Exception:
        Path(raw_video).rename(final_video)

    # ── Pass 2d: Heatmap + Timeline ────────────────────────────────────────────
    progress_cb("Pass 2d: Generating heatmap & timeline…", 88)
    cap = cv2.VideoCapture(str(source))
    cap.set(cv2.CAP_PROP_POS_FRAMES, total // 2)
    _, ref_frame = cap.read()
    cap.release()

    render_heatmap(ref_frame, by_gid,  gid_dwell,    str(out_dir / "heatmap_gid.png"))
    render_timeline(gid_dwell,          str(out_dir / "timeline_gid.png"),  label="GID")
    render_heatmap(ref_frame, by_site,  site_results, str(out_dir / "heatmap_site.png"))
    render_timeline(site_results,       str(out_dir / "timeline_site.png"), label="DID")

    # ── Build report ───────────────────────────────────────────────────────────
    progress_cb("Saving results…", 96)

    def _rank_entry(r: DwellResult, mode: str, meta: dict) -> dict:
        iv = r.longest_interval
        label = "did" if mode == "dwell" else "gid"
        return {
            f"{label}_id": r.global_id,
            "source_global_ids": meta.get(r.global_id, {}).get("gids"),
            f"longest_{mode}_s": round(r.longest_duration, 2),
            f"{mode}_window_s":  [round(iv.t_start, 2), round(iv.t_end, 2)] if iv else [0, 0],
            f"total_{mode}_s":   round(r.total_stationary_s, 2),
        }

    gid_winner  = gid_ranked[0]  if gid_ranked  else None
    site_winner = site_ranked[0] if site_ranked else None
    gid_metric = "stationary" if gid_stationary_only else "presence"

    report: dict = {
        "backend": f"{cfg.get('weights')} + BoxMOT {cfg.get('tracker_type')} + {cfg.get('reid_weights')}",
        "source":  str(source.name),
        "analysis_mode": analysis_mode,
        "video":   {"width": W, "height": H, "fps": fps, "frames_total": total},
        "stats": {
            "raw_tracklets":      len(raw_ids),
            "identity_segments":  len(unit_ids),
            "global_ids":         len(global_ids),
            "merges":             n_merges,
            "gid_analysed":       len(gid_dwell),
            "stationary_dwell_ids": len(site_results),
        },
        "gid_result": {
            "winner_gid": gid_winner.global_id if gid_winner else None,
            "longest_presence_s": round(gid_winner.longest_duration, 2) if gid_winner and not gid_stationary_only else 0,
            "longest_stationary_s": round(gid_winner.longest_duration, 2) if gid_winner and gid_stationary_only else 0,
            "window_s": ([round(gid_winner.longest_interval.t_start, 2),
                          round(gid_winner.longest_interval.t_end, 2)]
                         if gid_winner and gid_winner.longest_interval else [0, 0]),
            "ranking": [_rank_entry(r, gid_metric, {}) for r in gid_ranked[:10]],
        },
        "site_result": {
            "winner_did": site_winner.global_id if site_winner else None,
            "longest_dwell_s": round(site_winner.longest_duration, 2) if site_winner else 0,
            "window_s": ([round(site_winner.longest_interval.t_start, 2),
                          round(site_winner.longest_interval.t_end, 2)]
                         if site_winner and site_winner.longest_interval else [0, 0]),
            "ranking": [_rank_entry(r, "dwell", site_meta) for r in site_ranked[:10]],
        },
    }

    (out_dir / "result.json").write_text(json.dumps(report, indent=2))
    progress_cb("Done!", 100)
    return report
