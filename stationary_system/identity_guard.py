from collections import defaultdict
from statistics import median
from typing import Dict, List, Tuple

import cv2
import numpy as np


class UnionFind:
    def __init__(self):
        self._p = {}

    def find(self, x):
        if x not in self._p:
            self._p[x] = x
        if self._p[x] != x:
            self._p[x] = self.find(self._p[x])
        return self._p[x]

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self._p[rb] = ra


def row_unit_id(row: Dict):
    return row.get("unit_id", row["track_id"])


def _row_unit_id(row: Dict):
    return row_unit_id(row)


def _norm_embedding(emb):
    if emb is None:
        return None
    vec = np.asarray(emb, dtype=np.float32).ravel()
    n = np.linalg.norm(vec)
    return vec / n if n > 1e-8 else None


def _norm_hist(hist):
    if hist is None:
        return None
    vec = np.asarray(hist, dtype=np.float32).ravel()
    s = float(vec.sum())
    return vec / s if s > 1e-8 else None


def crop_color_hist(frame, xyxy):
    """Compact HSV crop histogram used as a color veto for bad ReID switches."""
    h_img, w_img = frame.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in xyxy]
    x1 = int(np.clip(x1, 0, w_img - 1))
    y1 = int(np.clip(y1, 0, h_img - 1))
    x2 = int(np.clip(x2, x1 + 1, w_img))
    y2 = int(np.clip(y2, y1 + 1, h_img))
    if x2 - x1 < 8 or y2 - y1 < 16:
        return None

    # Focus on the body center. Edges often contain other people during crossings.
    bw, bh = x2 - x1, y2 - y1
    cx1 = int(x1 + 0.15 * bw)
    cx2 = int(x2 - 0.15 * bw)
    cy1 = int(y1 + 0.12 * bh)
    cy2 = int(y2 - 0.08 * bh)
    crop = frame[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        return None

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [12, 8, 4], [0, 180, 0, 256, 0, 256])
    return _norm_hist(hist)


def _hist_similarity(a, b):
    a, b = _norm_hist(a), _norm_hist(b)
    if a is None or b is None:
        return None
    return float(np.minimum(a, b).sum())


def _embedding_similarity(a, b):
    a, b = _norm_embedding(a), _norm_embedding(b)
    if a is None or b is None:
        return None
    return float(np.dot(a, b))


def _appearance_similarity(emb_a, hist_a, emb_b, hist_b):
    emb_sim = _embedding_similarity(emb_a, emb_b)
    color_sim = _hist_similarity(hist_a, hist_b)
    if emb_sim is None and color_sim is None:
        return None, emb_sim, color_sim
    if emb_sim is None:
        return color_sim, emb_sim, color_sim
    if color_sim is None:
        return emb_sim, emb_sim, color_sim
    return 0.65 * emb_sim + 0.35 * color_sim, emb_sim, color_sim


def _update_mean_embedding(mean, emb, alpha=0.12):
    emb = _norm_embedding(emb)
    if emb is None:
        return mean
    if mean is None:
        return emb
    out = mean * (1.0 - alpha) + emb * alpha
    n = np.linalg.norm(out)
    return out / n if n > 1e-8 else out


def _update_mean_hist(mean, hist, alpha=0.12):
    hist = _norm_hist(hist)
    if hist is None:
        return mean
    if mean is None:
        return hist
    return _norm_hist(mean * (1.0 - alpha) + hist * alpha)


def split_identity_segments(tracklets: List[Dict], cfg: dict) -> Tuple[List[Dict], Dict[int, Dict]]:
    """Split a raw tracker ID when the visible person clearly changes."""
    by_tid = defaultdict(list)
    for row in tracklets:
        by_tid[row["track_id"]].append(row)

    raw_ids = sorted(by_tid.keys())
    next_unit_id = (max(raw_ids) + 1) if raw_ids else 1
    out_rows: List[Dict] = []
    meta: Dict[int, Dict] = {}

    min_combined = cfg.get("segment_combined_min_similarity", 0.64)
    min_emb = cfg.get("segment_min_cosine", 0.62)
    min_color = cfg.get("segment_min_color_similarity", 0.58)
    hard_emb = cfg.get("segment_hard_embedding_min", 0.42)
    hard_color = cfg.get("segment_hard_color_min", 0.42)
    max_gap = cfg.get("segment_max_gap_s", 1.2)
    max_speed_bh = cfg.get("segment_max_speed_body_heights_s", 6.0)
    max_jump_bh = cfg.get("segment_max_center_jump_body_heights", 0.85)
    max_area_ratio = cfg.get("segment_max_area_ratio", 2.75)
    warmup_rows = cfg.get("segment_warmup_rows", 5)
    bad_streak_needed = cfg.get("segment_bad_streak", 2)

    for raw_tid in raw_ids:
        rows = sorted(by_tid[raw_tid], key=lambda r: (r["frame_idx"], r["t"]))
        seg_idx = -1
        unit_id = None
        emb_mean = None
        hist_mean = None
        emb_count = 0
        hist_count = 0
        last_row = None
        bad_streak = 0

        def start_segment(row, reason):
            nonlocal seg_idx, unit_id, next_unit_id, emb_mean, hist_mean, emb_count, hist_count, last_row, bad_streak
            seg_idx += 1
            if seg_idx == 0:
                unit_id = raw_tid
                display_id = raw_tid
            else:
                unit_id = next_unit_id
                display_id = next_unit_id
                next_unit_id += 1
            emb_mean = None
            hist_mean = None
            emb_count = 0
            hist_count = 0
            last_row = None
            bad_streak = 0
            meta[unit_id] = {
                "raw_track_id": raw_tid,
                "segment_index": seg_idx,
                "display_id": display_id,
                "split_reason": reason,
                "t_start": row["t"],
                "t_end": row["t"],
                "n_rows": 0,
            }

        for row in rows:
            emb = _norm_embedding(row.get("embedding"))
            hist = _norm_hist(row.get("color_hist"))
            split = unit_id is None
            reason = "start"

            if last_row is not None:
                dt = row["t"] - last_row["t"]
                h_ref = max(1.0, ((last_row["y2"] - last_row["y1"]) + (row["y2"] - row["y1"])) / 2.0)
                cx0 = (last_row["x1"] + last_row["x2"]) / 2.0
                cy0 = (last_row["y1"] + last_row["y2"]) / 2.0
                cx1 = (row["x1"] + row["x2"]) / 2.0
                cy1 = (row["y1"] + row["y2"]) / 2.0
                dist = ((cx1 - cx0) ** 2 + (cy1 - cy0) ** 2) ** 0.5
                dist_bh = dist / h_ref
                speed_bh = dist_bh / max(dt, 1e-6)
                area0 = max(1.0, (last_row["x2"] - last_row["x1"]) * (last_row["y2"] - last_row["y1"]))
                area1 = max(1.0, (row["x2"] - row["x1"]) * (row["y2"] - row["y1"]))
                area_ratio = max(area0 / area1, area1 / area0)
                combined, emb_sim, color_sim = _appearance_similarity(emb_mean, hist_mean, emb, hist)

                if dt > max_gap:
                    split, reason = True, "gap"
                elif emb_count >= warmup_rows or hist_count >= warmup_rows:
                    very_bad = (
                        (combined is not None and combined < min_combined)
                        or (emb_sim is not None and emb_sim < hard_emb)
                        or (color_sim is not None and color_sim < hard_color)
                        or (
                            emb_sim is not None and color_sim is not None
                            and emb_sim < min_emb and color_sim < min_color
                        )
                    )
                    suspicious_motion = speed_bh > max_speed_bh or dist_bh > max_jump_bh or area_ratio > max_area_ratio
                    if very_bad:
                        bad_streak += 1
                    else:
                        bad_streak = 0
                    if suspicious_motion and (combined is None or combined < 0.78):
                        split, reason = True, "motion_appearance"
                    elif bad_streak >= bad_streak_needed:
                        split, reason = True, "appearance"

            if split:
                start_segment(row, reason)

            new_row = dict(row)
            new_row["raw_track_id"] = raw_tid
            new_row["unit_id"] = unit_id
            new_row["display_id"] = meta[unit_id]["display_id"]
            out_rows.append(new_row)

            meta[unit_id]["t_end"] = row["t"]
            meta[unit_id]["n_rows"] += 1
            if emb is not None:
                emb_mean = _update_mean_embedding(emb_mean, emb)
                emb_count += 1
            if hist is not None:
                hist_mean = _update_mean_hist(hist_mean, hist)
                hist_count += 1
            last_row = row

    return out_rows, meta


def _tracklet_signatures(tracklets: List[Dict]) -> Dict[int, Dict]:
    by_tid = defaultdict(list)
    for row in tracklets:
        by_tid[row_unit_id(row)].append(row)

    sigs = {}
    for tid, rows in by_tid.items():
        rows = sorted(rows, key=lambda r: r["t"])
        embs = [_norm_embedding(r.get("embedding")) for r in rows]
        embs = [e for e in embs if e is not None]
        hists = [_norm_hist(r.get("color_hist")) for r in rows]
        hists = [h for h in hists if h is not None]
        mean_emb = None
        mean_hist = None
        if embs:
            mean_emb = np.stack(embs).mean(axis=0)
            n = np.linalg.norm(mean_emb)
            mean_emb = mean_emb / n if n > 1e-8 else mean_emb
        if hists:
            mean_hist = _norm_hist(np.stack(hists).mean(axis=0))

        duration = max(1e-6, rows[-1]["t"] - rows[0]["t"])
        travel = ((rows[-1]["foot_x"] - rows[0]["foot_x"]) ** 2 + (rows[-1]["foot_y"] - rows[0]["foot_y"]) ** 2) ** 0.5
        h_ref = median([max(1.0, r["y2"] - r["y1"]) for r in rows]) or 1.0
        sigs[tid] = {
            "t_start": rows[0]["t"],
            "t_end": rows[-1]["t"],
            "foot_start": (rows[0]["foot_x"], rows[0]["foot_y"]),
            "foot_end": (rows[-1]["foot_x"], rows[-1]["foot_y"]),
            "h_start": max(1.0, rows[0]["y2"] - rows[0]["y1"]),
            "h_end": max(1.0, rows[-1]["y2"] - rows[-1]["y1"]),
            "duration": duration,
            "avg_speed_bh": (travel / h_ref) / duration,
            "display_id": rows[0].get("display_id", rows[0].get("raw_track_id", rows[0]["track_id"])),
            "raw_track_id": rows[0].get("raw_track_id", rows[0]["track_id"]),
            "mean_emb": mean_emb,
            "mean_hist": mean_hist,
        }
    return sigs


def stitch_tracklets(tracklets: List[Dict], cfg: dict) -> Tuple[Dict[int, int], int]:
    """Return (unit_id -> global_id, n_merges) using strict appearance and location gates."""
    app_thr = cfg.get("appearance_threshold", 0.64)
    color_thr = cfg.get("stitch_color_threshold", 0.50)
    max_gap = cfg.get("max_gap_s", 0.80)
    max_spd_bh = cfg.get("max_walking_speed_body_heights_s", 1.25)
    max_jump_bh = cfg.get("stitch_max_jump_body_heights", 0.80)
    eps = cfg.get("overlap_eps_s", 0.25)
    repair_gap = cfg.get("switch_repair_max_gap_s", 0.60)
    repair_overlap = cfg.get("switch_repair_max_overlap_s", 0.35)
    repair_dist_bh = cfg.get("switch_repair_max_dist_body_heights", 0.70)
    repair_app_thr = cfg.get("switch_repair_appearance_threshold", 0.58)
    repair_color_thr = cfg.get("switch_repair_color_threshold", 0.45)
    same_spot_gap = cfg.get("same_spot_reentry_max_gap_s", 0.85)
    same_spot_dist_bh = cfg.get("same_spot_reentry_max_dist_body_heights", 0.12)
    same_spot_color_thr = cfg.get("same_spot_reentry_color_threshold", 0.52)
    same_spot_emb_thr = cfg.get("same_spot_reentry_embedding_threshold", 0.35)

    sigs = _tracklet_signatures(tracklets)
    uf = UnionFind()
    candidates = []
    tids = sorted(sigs.keys())

    for i, a in enumerate(tids):
        sa = sigs[a]
        for b in tids[i + 1:]:
            sb = sigs[b]

            if sa["t_start"] <= sb["t_start"]:
                early, late, se, sl = a, b, sa, sb
            else:
                early, late, se, sl = b, a, sb, sa

            overlap = max(0.0, se["t_end"] - sl["t_start"])
            gap = max(0.0, sl["t_start"] - se["t_end"])
            if overlap > max(eps, repair_overlap) or gap > max(max_gap, repair_gap):
                continue

            fa, fb = se["foot_end"], sl["foot_start"]
            ha, hb = se["h_end"], sl["h_start"]
            dist = ((fa[0] - fb[0]) ** 2 + (fa[1] - fb[1]) ** 2) ** 0.5
            dist_bh = dist / max(1.0, (ha + hb) / 2.0)
            combined, emb_sim, color_sim = _appearance_similarity(
                se["mean_emb"], se["mean_hist"], sl["mean_emb"], sl["mean_hist"]
            )
            if combined is None:
                continue

            normal_ok = (
                overlap <= eps
                and gap <= max_gap
                and dist_bh <= max_jump_bh + gap * max_spd_bh
                and combined >= app_thr
                and (color_sim is None or color_sim >= color_thr)
            )
            switch_repair_ok = (
                overlap <= repair_overlap
                and gap <= repair_gap
                and dist_bh <= repair_dist_bh + gap * max_spd_bh
                and combined >= repair_app_thr
                and (color_sim is None or color_sim >= repair_color_thr)
            )
            same_spot_reentry_ok = (
                overlap <= repair_overlap
                and gap <= same_spot_gap
                and dist_bh <= same_spot_dist_bh
                and color_sim is not None
                and color_sim >= same_spot_color_thr
                and (emb_sim is None or emb_sim >= same_spot_emb_thr)
            )
            if not (normal_ok or switch_repair_ok or same_spot_reentry_ok):
                continue

            # Do not undo an appearance split inside the same raw tracker ID unless it is extremely convincing.
            if se["raw_track_id"] == sl["raw_track_id"] and combined < max(0.88, app_thr):
                continue

            score = combined - 0.14 * dist_bh - 0.03 * gap - 0.08 * overlap
            candidates.append((score, early, late))

    prev_link, next_link = {}, {}
    n_merges = 0
    for score, early, late in sorted(candidates, reverse=True):
        if early in next_link or late in prev_link:
            continue
        if uf.find(early) == uf.find(late):
            continue
        uf.union(early, late)
        next_link[early] = late
        prev_link[late] = early
        n_merges += 1

    roots = {tid: uf.find(tid) for tid in tids}
    component_labels = defaultdict(list)
    for tid, root in roots.items():
        s = sigs[tid]
        component_labels[root].append((s["t_start"], s["display_id"]))

    root_to_gid = {
        root: sorted(items, key=lambda x: (x[0], x[1]))[0][1]
        for root, items in component_labels.items()
    }
    return {tid: root_to_gid[root] for tid, root in roots.items()}, n_merges
