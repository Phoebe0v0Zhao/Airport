#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verify_homography_grid_v3.py

Hard-coded configuration version (no need to type CLI parameters every time).

What it does:
  - If CALIB_IN exists: load calibration and overlay grid on EXPORT_FRAMES.
  - Else: open PICK_FRAME for manual clicking 4 ground points, compute homography,
          save calibration to CALIB_OUT, then overlay grid on EXPORT_FRAMES.

How to use:
  1) Edit the CONFIG section below (VIDEO_PATH, OUTDIR, CALIB_OUT, etc.).
  2) Run:
       python verify_homography_grid_v3.py
"""

from pathlib import Path
import json
import cv2
import numpy as np


# =========================
# CONFIG (edit these only)
# =========================

# Video to process
VIDEO_PATH = r"E:\Airport\videos\Airportvideo.mp4"

# Where to write outputs (PNGs + calib json)
OUTDIR = r"E:\Airport\homography_check_out"

# If you already calibrated before, set this to the existing json path.
# If file exists, script will NOT ask you to click points again.
CALIB_IN = r"E:\Airport\homography_check_out\homography_calib.json"

# Where to save calibration after clicking (used only if CALIB_IN does not exist).
CALIB_OUT = r"E:\Airport\homography_check_out\homography_calib.json"

# Frame index used for clicking points (only used if CALIB_IN does not exist)
PICK_FRAME = 0



# Times (seconds from video start) to export for visual verification
# Example: [0.0, 2.0, 5.5] exports frames at t=0s, 2s, 5.5s.
EXPORT_TIMES_S = [150.0, 160.0, 165.0]

# Destination rectangle size in ground units (or meters if you truly know the size)
DST_W = 10.0
DST_H = 20.0

# Grid settings (in same units as DST_W/DST_H)
GRID_STEP = 1.0
GRID_XMAX = 30.0
GRID_YMAX = 30.0


# =========================
# Implementation
# =========================

class Clicker:
    def __init__(self, win_name: str):
        self.win_name = win_name
        self.pts = []

    def callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.pts.append((float(x), float(y)))


def pick_four_points(frame, win_name="Pick 4 ground points"):
    clicker = Clicker(win_name)
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win_name, clicker.callback)

    instructions = (
        "Click 4 GROUND points (coplanar) in consistent order (clockwise/CCW).\n"
        "Keys: [u]=undo last, [r]=reset, [c]=confirm (when 4 points), [q]=quit"
    )

    while True:
        disp = frame.copy()
        for i, (x, y) in enumerate(clicker.pts):
            cv2.circle(disp, (int(round(x)), int(round(y))), 6, (0, 255, 255), -1)
            cv2.putText(disp, f"{i+1}", (int(round(x))+8, int(round(y))-8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)

        y0 = 30
        for line in instructions.splitlines():
            cv2.putText(disp, line, (20, y0),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            y0 += 26

        cv2.imshow(win_name, disp)
        key = cv2.waitKey(20) & 0xFF

        if key == ord('q') or key == 27:
            cv2.destroyWindow(win_name)
            raise SystemExit("User quit.")
        elif key == ord('u'):
            if clicker.pts:
                clicker.pts.pop()
        elif key == ord('r'):
            clicker.pts = []
        elif key == ord('c'):
            if len(clicker.pts) == 4:
                cv2.destroyWindow(win_name)
                return np.array(clicker.pts, dtype=np.float32)
            else:
                print(f"[WARN] Need 4 points, currently {len(clicker.pts)}.")


def make_dst_rect(width_units: float, height_units: float):
    return np.array([[0.0, 0.0],
                     [float(width_units), 0.0],
                     [float(width_units), float(height_units)],
                     [0.0, float(height_units)]], dtype=np.float32)


def project_points(H, pts_xy):
    pts = pts_xy.reshape(-1, 1, 2).astype(np.float32)
    out = cv2.perspectiveTransform(pts, H).reshape(-1, 2)
    return out


def draw_grid_overlay(img, H, x_max, y_max, step=1.0, thick_major=2, thick_minor=1):
    out = img.copy()

    x_vals = np.arange(0.0, x_max + 1e-6, step, dtype=np.float32)
    y0, y1 = 0.0, float(y_max)

    for x in x_vals:
        pts_ground = np.array([[x, y0], [x, y1]], dtype=np.float32)
        pts_img = project_points(H, pts_ground)
        p0 = tuple(np.round(pts_img[0]).astype(int))
        p1 = tuple(np.round(pts_img[1]).astype(int))
        is_major = (abs((x / step) % 5) < 1e-6) if step > 0 else False
        thickness = thick_major if is_major else thick_minor
        cv2.line(out, p0, p1, (0, 255, 0), thickness, cv2.LINE_AA)

    y_vals = np.arange(0.0, y_max + 1e-6, step, dtype=np.float32)
    x0, x1 = 0.0, float(x_max)

    for y in y_vals:
        pts_ground = np.array([[x0, y], [x1, y]], dtype=np.float32)
        pts_img = project_points(H, pts_ground)
        p0 = tuple(np.round(pts_img[0]).astype(int))
        p1 = tuple(np.round(pts_img[1]).astype(int))
        is_major = (abs((y / step) % 5) < 1e-6) if step > 0 else False
        thickness = thick_major if is_major else thick_minor
        cv2.line(out, p0, p1, (0, 255, 0), thickness, cv2.LINE_AA)

    return out


def load_calib(calib_path: Path):
    data = json.loads(calib_path.read_text(encoding="utf-8"))
    H = np.array(data["H_img_from_ground"], dtype=np.float64)
    src_pts = np.array(data["src_pts_image_xy"], dtype=np.float32)
    dst_pts = np.array(data["dst_pts_ground_XY"], dtype=np.float32)
    return data, H, src_pts, dst_pts


def main():
    video_path = Path(VIDEO_PATH)
    if not video_path.exists():
        raise FileNotFoundError(video_path)

    outdir = Path(OUTDIR)
    outdir.mkdir(parents=True, exist_ok=True)

    calib_in_path = Path(CALIB_IN) if CALIB_IN else None
    calib_out_path = Path(CALIB_OUT) if CALIB_OUT else (outdir / "homography_calib.json")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    print(f"[INFO] video={video_path} fps={fps:.3f} frames={total}")

    if fps <= 0.0:
        raise RuntimeError("Invalid FPS from video; cannot convert seconds -> frames.")

    if calib_in_path is not None and calib_in_path.exists():
        calib_data, H, src_pts, dst_pts = load_calib(calib_in_path)
        print(f"[INFO] Loaded calibration from: {calib_in_path}")
    else:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(PICK_FRAME))
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError(f"Cannot read PICK_FRAME={PICK_FRAME}")

        print("[STEP] Click 4 coplanar GROUND points on the displayed frame.")
        src_pts = pick_four_points(frame, win_name="Pick 4 ground points (clockwise/CCW)")
        dst_pts = make_dst_rect(float(DST_W), float(DST_H))

        H, _ = cv2.findHomography(dst_pts, src_pts, method=0)
        if H is None:
            raise RuntimeError("findHomography failed.")

        calib = {
            "video": str(video_path),
            "pick_frame": int(PICK_FRAME),
            "fps": fps,
            "src_pts_image_xy": src_pts.tolist(),
            "dst_pts_ground_XY": dst_pts.tolist(),
            "H_img_from_ground": H.tolist(),
            "dst_rect_units": {"w": float(DST_W), "h": float(DST_H)},
            "grid": {"step": float(GRID_STEP), "xmax": float(GRID_XMAX), "ymax": float(GRID_YMAX)},
        }
        calib_out_path.parent.mkdir(parents=True, exist_ok=True)
        calib_out_path.write_text(json.dumps(calib, indent=2), encoding="utf-8")
        print(f"[INFO] Saved calibration to: {calib_out_path}")

    export_items = []  # list of (time_s, frame_index)
    for t in EXPORT_TIMES_S:
        t_s = float(t)
        fi = int(round(t_s * fps))
        export_items.append((t_s, fi))

    for t_s, fi in export_items:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
        ok, fr = cap.read()
        if not ok:
            print(f"[WARN] Cannot read t={t_s:.3f}s (frame {fi}), skip.")
            continue

        over = draw_grid_overlay(
            fr, H,
            x_max=float(GRID_XMAX),
            y_max=float(GRID_YMAX),
            step=float(GRID_STEP),
            thick_major=2,
            thick_minor=1,
        )

        quad = src_pts.reshape(-1, 1, 2).astype(np.int32)
        cv2.polylines(over, [quad], isClosed=True, color=(0, 255, 255), thickness=3, lineType=cv2.LINE_AA)

        cv2.putText(over, f"t={t_s:.3f}s  frame={fi}  fps={fps:.2f}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)

        out_path = outdir / f"frame_{int(fi):06d}_grid.png"
        cv2.imwrite(str(out_path), over)
        print(f"[OK] wrote {out_path}")

    cap.release()
    print("[DONE] Open the exported PNGs and verify the grid lines lie on the ground.")


if __name__ == "__main__":
    main()
