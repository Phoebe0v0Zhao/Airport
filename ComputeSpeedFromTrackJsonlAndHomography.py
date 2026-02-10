#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ComputeSpeedFromTrackJsonlAndHomography.py

根据 TrackConsecutiveBrackYOLO.py / TrackConsecutiveBrackYOLO_pass2.py 生成的 jsonl
(每行一个 JSON：包含 frame_idx/time_sec/trucks)，以及 verify_homography_grid_v3.py
生成的 homography_calib.json，把车辆在图像中的位置(bbox)反投影到地面坐标，计算速度。

输出：CSV（每条观测一行，包含：track_id、time_sec、ground_xy、speed）。

用法：
  1) 修改 CONFIG 区域的 TRACK_JSONL / CALIB_JSON / OUT_CSV
  2) 运行：
       python ComputeSpeedFromTrackJsonlAndHomography.py

注意：
- 速度单位取决于你标定时 DST_W/DST_H 的单位；如果你用的是“米”，则速度为 m/s。
- bbox 到地面点的选取默认用“底边中心点”(更像轮胎接地点)，可在 POINT_MODE 调整。
"""

from __future__ import annotations

from pathlib import Path
import csv
import json
import math
from typing import Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np


# =========================
# Brake rule (PlotVelocity-like)
# =========================

BRAKE_SPEED_SMOOTH_ALPHA = 0.04
BRAKE_SPEED_THRESHOLD = 0.6  # in ground units per second (e.g. m/s if your ground unit is meters)
BRAKE_DECEL_MIN = 0.0        # require continuous slowing-down (decel > this)
BRAKE_DECEL_CONSEC = 2
BRAKE_RELEASE_HYST = 0.5     # hysteresis in same unit as speed


# =========================
# CONFIG (edit these only)
# =========================

# Track jsonl produced by TrackConsecutiveBrackYOLO*.py
TRACK_JSONL = r"E:\Airport\truck_speed_brake_stitched_pass2.jsonl"

# Homography calib produced by verify_homography_grid_v3.py
CALIB_JSON = r"E:\Airport\homography_check_out\homography_calib.json"

# Output CSV
OUT_CSV = r"E:\Airport\truck_speed_from_homography.csv"

# Optional: write an annotated video with bbox + speed overlay
VIDEO_PATH = r"E:\Airport\videos\Airportvideo.mp4"
OUT_VIDEO = r"E:\Airport\Airportvideo_truck_speed_from_homography.mp4"

# If True and SPEED_EMA_ALPHA>0, draw EMA speed; else draw instantaneous speed
DRAW_SPEED_USE_EMA = True

# Which point to represent the truck position from bbox
# - "bottom_center": ( (x1+x2)/2, y2 )
# - "center":        ( (x1+x2)/2, (y1+y2)/2 )
POINT_MODE = "bottom_center"

# Optional: only compute for these track IDs (empty => all)
ONLY_TRACK_IDS: List[int] = []

# EMA smoothing for speed (0..1). Set to 0 to disable smoothing column.
SPEED_EMA_ALPHA = 0.25

# Ground unit name (affects CSV header only)
GROUND_UNIT_NAME = "unit"

# Optional: plot speed+brake for a specific ID (like PlotVelocity.py)
PLOT_TRACK_ID = 5
PLOT_OUT_PNG = r"E:\Airport\truck_5_speed_brake_from_homography.png"
PLOT_OUT_CSV = r"E:\Airport\truck_5_speed_brake_from_homography.csv"


# =========================
# Helpers
# =========================

def _auto_pick_track_jsonl() -> str:
    base = Path(r"E:\Airport")
    cand = [
        base / "truck_speed_brake_stitched_pass2.jsonl",
        base / "truck_speed_brake_stitched.jsonl",
    ]
    for p in cand:
        if p.exists():
            return str(p)
    raise FileNotFoundError("Cannot find default track jsonl; set TRACK_JSONL.")


def _load_calib_h_img_from_ground(calib_path: Path) -> np.ndarray:
    data = json.loads(calib_path.read_text(encoding="utf-8"))
    H = np.array(data["H_img_from_ground"], dtype=np.float64)
    if H.shape != (3, 3):
        raise ValueError(f"Invalid H shape: {H.shape}")
    return H


def _homography_ground_from_img(H_img_from_ground: np.ndarray) -> np.ndarray:
    try:
        H_g = np.linalg.inv(H_img_from_ground)
    except np.linalg.LinAlgError as e:
        raise RuntimeError("Homography not invertible.") from e
    return H_g


def _apply_homography(H: np.ndarray, pts_xy: np.ndarray) -> np.ndarray:
    """Apply 3x3 homography to Nx2 points."""
    if pts_xy.ndim != 2 or pts_xy.shape[1] != 2:
        raise ValueError("pts_xy must be Nx2")
    ones = np.ones((pts_xy.shape[0], 1), dtype=np.float64)
    pts_h = np.concatenate([pts_xy.astype(np.float64), ones], axis=1)  # Nx3
    out_h = (H @ pts_h.T).T  # Nx3
    w = out_h[:, 2:3]
    # avoid divide by zero
    w = np.where(np.abs(w) < 1e-12, np.nan, w)
    out = out_h[:, 0:2] / w
    return out


def _bbox_to_point_xy(bbox: List[int], mode: str) -> Tuple[float, float]:
    x1, y1, x2, y2 = [float(v) for v in bbox]
    if mode == "bottom_center":
        return ((x1 + x2) * 0.5, y2)
    if mode == "center":
        return ((x1 + x2) * 0.5, (y1 + y2) * 0.5)
    raise ValueError(f"Unknown POINT_MODE: {mode}")


def _iter_track_obs(jsonl_path: Path) -> Iterable[Dict]:
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            fi = rec.get("frame_idx", None)
            ts = rec.get("time_sec", None)
            trucks = rec.get("trucks", None)
            if fi is None or ts is None or not isinstance(trucks, list):
                continue
            for d in trucks:
                if not isinstance(d, dict):
                    continue
                bbox = d.get("bbox", None)
                if not (isinstance(bbox, list) and len(bbox) == 4):
                    continue

                # prefer stitched track_id; fallback to temp_id
                tid = d.get("track_id", None)
                if tid is None:
                    tid = d.get("temp_id", None)
                if tid is None:
                    continue

                yield {
                    "frame_idx": int(fi),
                    "time_sec": float(ts),
                    "track_id": int(tid),
                    "bbox": [int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])],
                }


def _load_frames_for_video(jsonl_path: Path) -> Dict[int, Dict]:
    """Return mapping: frame_idx -> {time_sec: float, trucks: [{track_id,bbox}, ...]}"""
    frames: Dict[int, Dict] = {}
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            fi = rec.get("frame_idx", None)
            ts = rec.get("time_sec", None)
            trucks_in = rec.get("trucks", None)
            if fi is None or ts is None or not isinstance(trucks_in, list):
                continue

            trucks: List[Dict] = []
            for d in trucks_in:
                if not isinstance(d, dict):
                    continue
                bbox = d.get("bbox", None)
                if not (isinstance(bbox, list) and len(bbox) == 4):
                    continue
                tid = d.get("track_id", None)
                if tid is None:
                    tid = d.get("temp_id", None)
                if tid is None:
                    continue
                trucks.append(
                    {
                        "track_id": int(tid),
                        "bbox": [int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])],
                    }
                )

            frames[int(fi)] = {"time_sec": float(ts), "trucks": trucks}

    return frames


def _format_speed_text(speed: Optional[float], unit_name: str) -> str:
    if speed is None:
        return ""
    u = str(unit_name or "unit").strip().lower()
    if u in {"m", "meter", "meters"}:
        return f"{float(speed) * 3.6:.1f} km/h"
    return f"{float(speed):.2f} {unit_name}/s"


def _plot_speed_and_brake(rows: List[Dict], out_png: Path, title: str) -> None:
    """rows elements: {time_sec, speed, brake_speed_smooth, braking, brake_state}.

    Uses matplotlib if available; otherwise prints a warning.
    """
    try:
        import matplotlib  # type: ignore

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore
    except ModuleNotFoundError:
        print("[WARN] matplotlib not installed; skip plot output.")
        return

    xs: List[float] = []
    sp_raw: List[Optional[float]] = []
    sp_smooth: List[Optional[float]] = []
    braking: List[bool] = []

    for r in rows:
        t = r.get("time_sec", None)
        if t is None:
            continue
        xs.append(float(t))
        sp_raw.append(r.get("speed", None))
        sp_smooth.append(r.get("brake_speed_smooth", None))
        braking.append(bool(r.get("braking", False)))

    if not xs:
        print("[WARN] no data for plot")
        return

    def _mask_none(vals: List[Optional[float]]) -> List[float]:
        out: List[float] = []
        for v in vals:
            out.append(float(v) if v is not None else float("nan"))
        return out

    y_raw = _mask_none(sp_raw)
    y_smooth = _mask_none(sp_smooth)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(12, 5))
    plt.plot(xs, y_raw, label="speed(raw)", linewidth=1.2)
    plt.plot(xs, y_smooth, label="speed(smooth for brake)", linewidth=2.0)

    # mark braking points explicitly
    bx: List[float] = []
    by: List[float] = []
    for t, b, ys in zip(xs, braking, y_smooth):
        if b and (not math.isnan(float(ys))):
            bx.append(float(t))
            by.append(float(ys))
    if bx:
        plt.scatter(bx, by, s=18, color="red", label="BRAKING")

    # shade braking segments
    in_seg = False
    seg_start = None  # type: Optional[float]
    for t, b in zip(xs, braking):
        if b and not in_seg:
            in_seg = True
            seg_start = t
        elif (not b) and in_seg:
            in_seg = False
            if seg_start is not None:
                plt.axvspan(seg_start, t, color="red", alpha=0.15)
            seg_start = None
    if in_seg and seg_start is not None:
        plt.axvspan(seg_start, xs[-1], color="red", alpha=0.15)

    plt.title(title)
    plt.xlabel("time (s)")
    plt.ylabel(f"speed ({GROUND_UNIT_NAME}/s)")
    plt.grid(True, alpha=0.3)
    plt.legend(loc="best")
    plt.tight_layout()
    plt.savefig(str(out_png), dpi=160)
    plt.close()
    print(f"[OK] wrote plot: {out_png}")


def _compute_brake_series(rows: List[Dict]) -> List[Dict]:
    """Add PlotVelocity-like brake fields based on rows' instantaneous speed."""
    smooth: Optional[float] = None
    prev_t: Optional[float] = None
    prev_smooth: Optional[float] = None
    decel_streak = 0
    in_brake_segment = False

    for r in rows:
        sp = r.get("speed", None)
        t = r.get("time_sec", None)

        if sp is None or t is None:
            r["brake_speed_smooth"] = None
            r["brake_decel"] = None
            r["brake_decel_streak"] = int(0)
            r["brake_state"] = "NO_DATA"
            r["braking"] = False
            prev_t = float(t) if t is not None else prev_t
            prev_smooth = None
            smooth = None
            decel_streak = 0
            in_brake_segment = False
            continue

        if smooth is None:
            smooth = float(sp)
            prev_smooth = float(smooth)
            prev_t = float(t)
            decel_streak = 0
            in_brake_segment = False
            r["brake_speed_smooth"] = float(smooth)
            r["brake_decel"] = None
            r["brake_decel_streak"] = int(0)
            r["brake_state"] = "CRUISE"
            r["braking"] = False
            continue

        a = float(BRAKE_SPEED_SMOOTH_ALPHA)
        smooth = a * float(sp) + (1.0 - a) * float(smooth)

        # dt
        dt = 1.0
        if prev_t is not None:
            dt_v = float(t) - float(prev_t)
            if dt_v > 1e-6:
                dt = float(dt_v)

        decel = None
        if prev_smooth is not None:
            decel = float((float(prev_smooth) - float(smooth)) / float(dt))

        if decel is not None and decel > float(BRAKE_DECEL_MIN):
            decel_streak += 1
        else:
            decel_streak = 0

        thr = float(BRAKE_SPEED_THRESHOLD)
        release_thr = thr + float(BRAKE_RELEASE_HYST)
        v_s = float(smooth)
        if not in_brake_segment:
            if (decel_streak >= int(BRAKE_DECEL_CONSEC)) and (v_s <= thr):
                in_brake_segment = True
        else:
            if v_s > release_thr:
                in_brake_segment = False

        if in_brake_segment:
            state = "BRAKING"
        else:
            state = "DECEL" if decel_streak > 0 else "CRUISE"

        r["brake_speed_smooth"] = float(smooth)
        r["brake_decel"] = (float(decel) if decel is not None else None)
        r["brake_decel_streak"] = int(decel_streak)
        r["brake_state"] = state
        r["braking"] = bool(in_brake_segment)

        prev_smooth = float(smooth)
        prev_t = float(t)

    return rows


def _write_annotated_video(
    video_path: Path,
    out_video_path: Path,
    frames: Dict[int, Dict],
    H_ground_from_img: np.ndarray,
) -> None:
    if not frames:
        raise RuntimeError("No frames loaded from jsonl for video.")
    if not video_path.exists():
        raise FileNotFoundError(video_path)

    start_frame = int(min(frames.keys()))
    end_frame = int(max(frames.keys())) + 1

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps <= 0.0:
        fps = 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    out_video_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_video_path), fourcc, float(fps), (int(w), int(h)))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Cannot open video writer: {out_video_path}")

    # per-track state for speed computation
    # tid -> (prev_t, prev_xy_ground, ema)
    state: Dict[int, Tuple[Optional[float], Optional[Tuple[float, float]], Optional[float]]] = {}

    cap.set(cv2.CAP_PROP_POS_FRAMES, int(start_frame))
    fi = int(start_frame)
    while fi < int(end_frame):
        ok, frame = cap.read()
        if not ok:
            break

        rec = frames.get(int(fi), None)
        if rec is not None:
            t_s = float(rec.get("time_sec", fi / fps))
            trucks = rec.get("trucks", []) if isinstance(rec.get("trucks", []), list) else []
        else:
            t_s = float(fi / fps)
            trucks = []

        # overlay frame header
        cv2.putText(
            frame,
            f"frame={fi}  t={t_s:.3f}s",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        for d in trucks:
            if not isinstance(d, dict):
                continue
            tid = int(d.get("track_id", -1))
            bbox = d.get("bbox", None)
            if tid < 0 or not (isinstance(bbox, list) and len(bbox) == 4):
                continue

            x1, y1, x2, y2 = [int(v) for v in bbox]
            x_img, y_img = _bbox_to_point_xy([x1, y1, x2, y2], POINT_MODE)
            xy_g = _apply_homography(H_ground_from_img, np.array([[x_img, y_img]], dtype=np.float64))[0]
            x_g, y_g = float(xy_g[0]), float(xy_g[1])

            prev_t, prev_xy_g, ema = state.get(tid, (None, None, None))
            speed = None  # type: Optional[float]
            if prev_t is not None and prev_xy_g is not None:
                dt = float(t_s) - float(prev_t)
                if dt > 1e-6 and math.isfinite(x_g) and math.isfinite(y_g) and math.isfinite(prev_xy_g[0]) and math.isfinite(prev_xy_g[1]):
                    dist = math.hypot(float(x_g) - float(prev_xy_g[0]), float(y_g) - float(prev_xy_g[1]))
                    speed = float(dist / dt)

            if speed is not None and SPEED_EMA_ALPHA > 0:
                a = float(SPEED_EMA_ALPHA)
                if ema is None:
                    ema = float(speed)
                else:
                    ema = a * float(speed) + (1.0 - a) * float(ema)

            state[tid] = (float(t_s), (x_g, y_g), ema)

            # choose what to draw
            draw_speed = None
            if DRAW_SPEED_USE_EMA and SPEED_EMA_ALPHA > 0 and ema is not None:
                draw_speed = float(ema)
            else:
                draw_speed = speed

            # draw bbox and label
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            sp_txt = _format_speed_text(draw_speed, GROUND_UNIT_NAME)
            label = f"ID{tid} {sp_txt}".strip()
            if label:
                cv2.putText(
                    frame,
                    label,
                    (x1, max(0, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA,
                )

        writer.write(frame)
        fi += 1

    writer.release()
    cap.release()
    print(f"[OK] wrote video: {out_video_path}  frames=[{start_frame},{fi}) fps={fps:.3f}")


def main() -> None:
    jsonl_path = Path(TRACK_JSONL) if TRACK_JSONL else Path(_auto_pick_track_jsonl())
    calib_path = Path(CALIB_JSON)
    out_csv_path = Path(OUT_CSV)

    if not jsonl_path.exists():
        raise FileNotFoundError(jsonl_path)
    if not calib_path.exists():
        raise FileNotFoundError(calib_path)

    H_img_from_ground = _load_calib_h_img_from_ground(calib_path)
    H_ground_from_img = _homography_ground_from_img(H_img_from_ground)

    # collect and group by track_id
    by_tid: Dict[int, List[Dict]] = {}
    for obs in _iter_track_obs(jsonl_path):
        tid = int(obs["track_id"])
        if ONLY_TRACK_IDS and tid not in set(int(x) for x in ONLY_TRACK_IDS):
            continue
        by_tid.setdefault(tid, []).append(obs)

    if not by_tid:
        raise RuntimeError("No observations found (check jsonl format / ONLY_TRACK_IDS).")

    # sort each track by time
    for tid in list(by_tid.keys()):
        by_tid[tid].sort(key=lambda r: (float(r["time_sec"]), int(r["frame_idx"])))

    out_csv_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "track_id",
        "frame_idx",
        "time_sec",
        "x_img",
        "y_img",
        f"x_ground_{GROUND_UNIT_NAME}",
        f"y_ground_{GROUND_UNIT_NAME}",
        f"speed_{GROUND_UNIT_NAME}_per_s",
        "speed_km_per_h",
        f"speed_ema_{GROUND_UNIT_NAME}_per_s",
        "speed_ema_km_per_h",
    ]

    rows_written = 0
    plot_rows: List[Dict] = []
    with out_csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()

        for tid in sorted(by_tid.keys()):
            track = by_tid[tid]

            prev_t: Optional[float] = None
            prev_xy_g: Optional[Tuple[float, float]] = None
            ema: Optional[float] = None

            for obs in track:
                bbox = obs["bbox"]
                x_img, y_img = _bbox_to_point_xy(bbox, POINT_MODE)

                xy_g = _apply_homography(H_ground_from_img, np.array([[x_img, y_img]], dtype=np.float64))[0]
                x_g, y_g = float(xy_g[0]), float(xy_g[1])

                speed = None  # type: Optional[float]
                if prev_t is not None and prev_xy_g is not None:
                    dt = float(obs["time_sec"]) - float(prev_t)
                    if dt > 1e-6 and math.isfinite(x_g) and math.isfinite(y_g) and math.isfinite(prev_xy_g[0]) and math.isfinite(prev_xy_g[1]):
                        dx = float(x_g) - float(prev_xy_g[0])
                        dy = float(y_g) - float(prev_xy_g[1])
                        dist = math.hypot(dx, dy)
                        speed = float(dist / dt)

                if speed is not None and SPEED_EMA_ALPHA > 0:
                    a = float(SPEED_EMA_ALPHA)
                    if ema is None:
                        ema = float(speed)
                    else:
                        ema = a * float(speed) + (1.0 - a) * float(ema)

                w.writerow(
                    {
                        "track_id": int(tid),
                        "frame_idx": int(obs["frame_idx"]),
                        "time_sec": float(obs["time_sec"]),
                        "x_img": float(x_img),
                        "y_img": float(y_img),
                        f"x_ground_{GROUND_UNIT_NAME}": (x_g if math.isfinite(x_g) else ""),
                        f"y_ground_{GROUND_UNIT_NAME}": (y_g if math.isfinite(y_g) else ""),
                        f"speed_{GROUND_UNIT_NAME}_per_s": (speed if speed is not None else ""),
                        "speed_km_per_h": (float(speed) * 3.6 if speed is not None else ""),
                        f"speed_ema_{GROUND_UNIT_NAME}_per_s": (ema if ema is not None else ""),
                        "speed_ema_km_per_h": (float(ema) * 3.6 if ema is not None else ""),
                    }
                )
                rows_written += 1

                if int(tid) == int(PLOT_TRACK_ID):
                    plot_rows.append(
                        {
                            "frame_idx": int(obs["frame_idx"]),
                            "time_sec": float(obs["time_sec"]),
                            "speed": (float(speed) if speed is not None else None),
                        }
                    )

                prev_t = float(obs["time_sec"])
                prev_xy_g = (x_g, y_g)

    print(f"[OK] wrote: {out_csv_path}  rows={rows_written}  tracks={len(by_tid)}")
    print(f"[INFO] point mode: {POINT_MODE} | units: {GROUND_UNIT_NAME} | ema alpha: {SPEED_EMA_ALPHA}")

    if plot_rows:
        plot_rows.sort(key=lambda r: (float(r["time_sec"]), int(r["frame_idx"])))
        _compute_brake_series(plot_rows)

        # write CSV for the plotted series
        out_plot_csv = Path(PLOT_OUT_CSV)
        out_plot_csv.parent.mkdir(parents=True, exist_ok=True)
        with out_plot_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(
                f,
                fieldnames=[
                    "frame_idx",
                    "time_sec",
                    f"speed_{GROUND_UNIT_NAME}_per_s",
                    f"brake_speed_smooth_{GROUND_UNIT_NAME}_per_s",
                    "brake_decel",
                    "brake_decel_streak",
                    "brake_state",
                    "braking",
                ],
            )
            w.writeheader()
            for r in plot_rows:
                w.writerow(
                    {
                        "frame_idx": r.get("frame_idx", ""),
                        "time_sec": r.get("time_sec", ""),
                        f"speed_{GROUND_UNIT_NAME}_per_s": r.get("speed", ""),
                        f"brake_speed_smooth_{GROUND_UNIT_NAME}_per_s": r.get("brake_speed_smooth", ""),
                        "brake_decel": r.get("brake_decel", ""),
                        "brake_decel_streak": r.get("brake_decel_streak", ""),
                        "brake_state": r.get("brake_state", ""),
                        "braking": r.get("braking", ""),
                    }
                )
        print(f"[OK] wrote plot csv: {out_plot_csv}")

        out_png = Path(PLOT_OUT_PNG)
        _plot_speed_and_brake(
            plot_rows,
            out_png,
            title=(
                f"track_id={int(PLOT_TRACK_ID)} speed+brake (thr={BRAKE_SPEED_THRESHOLD} {GROUND_UNIT_NAME}/s)"
            ),
        )
    else:
        print(f"[WARN] No observations for PLOT_TRACK_ID={PLOT_TRACK_ID}; skip plot.")

    if OUT_VIDEO:
        video_path = Path(VIDEO_PATH)
        out_video_path = Path(OUT_VIDEO)
        frames = _load_frames_for_video(jsonl_path)
        _write_annotated_video(video_path, out_video_path, frames, H_ground_from_img)


if __name__ == "__main__":
    main()
