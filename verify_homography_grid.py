#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verify_homography_grid.py

Purpose:
  Quick sanity-check for ground-plane homography (perspective -> bird's-eye coordinates)
  by overlaying a "1-unit grid" (or 1-meter grid if you define units as meters) on a few frames.

Workflow:
  1) Provide a video path.
  2) The script shows the first frame you choose; click 4 ground points (coplanar on tarmac)
     in a consistent order (e.g., clockwise around a rectangle).
  3) It builds a homography that maps those 4 image points to a rectangle in ground coordinates.
  4) It overlays a grid in ground coordinates and projects it into the image.
  5) It saves a few annotated frames so you can visually verify the grid lies on the ground.

Notes:
  - If you don't have true metric distances, you can still use "units" and later scale to meters.
  - Best points: crisp corners of painted markings, intersections, rectangle corners, etc.
  - DO NOT click points on the airplane, vehicles, people, shadows, or raised objects.
"""

import argparse
import os
from pathlib import Path
import cv2
import numpy as np


def parse_frames(s: str):
    # e.g. "0,60,120" or "0 60 120"
    parts = [p.strip() for p in s.replace(" ", ",").split(",") if p.strip()]
    out = []
    for p in parts:
        out.append(int(p))
    return out


class Clicker:
    def __init__(self, win_name: str):
        self.win_name = win_name
        self.pts = []

    def callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.pts.append((float(x), float(y)))


def pick_four_points(frame, win_name="Pick 4 ground points"):
    disp = frame.copy()
    clicker = Clicker(win_name)
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win_name, clicker.callback)

    instructions = (
        "Click 4 GROUND points (coplanar) in consistent order (clockwise/CCW).\n"
        "Keys: [u]=undo last, [r]=reset, [c]=confirm (when 4 points), [q]=quit"
    )

    while True:
        disp = frame.copy()
        # draw points
        for i, (x, y) in enumerate(clicker.pts):
            cv2.circle(disp, (int(round(x)), int(round(y))), 6, (0, 255, 255), -1)
            cv2.putText(disp, f"{i+1}", (int(round(x))+8, int(round(y))-8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)

        # put instruction text (top-left)
        y0 = 30
        for line in instructions.splitlines():
            cv2.putText(disp, line, (20, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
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
    # Order must match your clicked order. If you click clockwise, keep clockwise here.
    # Here we use: (0,0) -> (W,0) -> (W,H) -> (0,H)
    return np.array([[0.0, 0.0],
                     [float(width_units), 0.0],
                     [float(width_units), float(height_units)],
                     [0.0, float(height_units)]], dtype=np.float32)


def project_points(H, pts_xy):
    # pts_xy: (N,2) in ground coords -> image coords via H
    pts = pts_xy.reshape(-1, 1, 2).astype(np.float32)
    out = cv2.perspectiveTransform(pts, H).reshape(-1, 2)
    return out


def draw_grid_overlay(img, H, x_max, y_max, step=1.0, thick_major=2, thick_minor=1):
    """
    Draw grid lines in ground plane coordinates (X,Y) with given extents and project to image with H.
    """
    out = img.copy()
    h, w = out.shape[:2]

    # draw vertical lines X = k
    x_vals = np.arange(0.0, x_max + 1e-6, step, dtype=np.float32)
    y0, y1 = 0.0, float(y_max)

    for x in x_vals:
        pts_ground = np.array([[x, y0], [x, y1]], dtype=np.float32)
        pts_img = project_points(H, pts_ground)
        p0 = tuple(np.round(pts_img[0]).astype(int))
        p1 = tuple(np.round(pts_img[1]).astype(int))

        # choose thickness: every 5 units draw thicker (major grid)
        is_major = (abs((x / step) % 5) < 1e-6) if step > 0 else False
        thickness = thick_major if is_major else thick_minor
        cv2.line(out, p0, p1, (0, 255, 0), thickness, cv2.LINE_AA)

    # draw horizontal lines Y = k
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True, help="Path to input video")
    ap.add_argument("--pick_frame", type=int, default=0, help="Frame index used for clicking points")
    ap.add_argument("--frames", type=str, default="0,60,120", help="Frame indices to export, e.g. '0,60,120'")
    ap.add_argument("--outdir", type=str, default="homography_check_out", help="Output directory")
    ap.add_argument("--dst_w", type=float, default=10.0, help="Destination rectangle width in ground units (or meters)")
    ap.add_argument("--dst_h", type=float, default=20.0, help="Destination rectangle height in ground units (or meters)")
    ap.add_argument("--grid_step", type=float, default=1.0, help="Grid spacing in ground units (or meters)")
    ap.add_argument("--grid_xmax", type=float, default=30.0, help="Grid extent X (0..xmax) in ground units")
    ap.add_argument("--grid_ymax", type=float, default=30.0, help="Grid extent Y (0..ymax) in ground units")
    args = ap.parse_args()

    video_path = Path(args.video)
    if not video_path.exists():
        raise FileNotFoundError(video_path)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    print(f"[INFO] video={video_path} fps={fps:.3f} frames={total}")

    # grab pick_frame
    cap.set(cv2.CAP_PROP_POS_FRAMES, args.pick_frame)
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError(f"Cannot read pick_frame={args.pick_frame}")

    # click 4 image points
    print("[STEP] Click 4 coplanar GROUND points on the displayed frame.")
    src_pts = pick_four_points(frame, win_name="Pick 4 ground points (clockwise/CCW)")
    dst_pts = make_dst_rect(args.dst_w, args.dst_h)

    # compute H that maps dst->src? We want ground->image projection for drawing grid.
    # If we define correspondences: image(src) <-> ground(dst), then:
    #   H_img_from_ground maps ground -> image.
    # We clicked src=image points and defined dst=ground points, so:
    #   findHomography(dst, src) gives H_img_from_ground.
    H, mask = cv2.findHomography(dst_pts, src_pts, method=0)
    if H is None:
        raise RuntimeError("findHomography failed.")

    # Save calibration
    calib = {
        "video": str(video_path),
        "pick_frame": int(args.pick_frame),
        "fps": fps,
        "src_pts_image_xy": src_pts.tolist(),
        "dst_pts_ground_XY": dst_pts.tolist(),
        "H_img_from_ground": H.tolist(),
        "dst_rect_units": {"w": args.dst_w, "h": args.dst_h},
        "grid": {"step": args.grid_step, "xmax": args.grid_xmax, "ymax": args.grid_ymax},
    }
    (outdir / "homography_calib.json").write_text(
        __import__("json").dumps(calib, indent=2), encoding="utf-8"
    )
    print(f"[INFO] Saved calib to: {outdir/'homography_calib.json'}")

    # Export frames with grid overlay
    export_frames = parse_frames(args.frames)
    for fi in export_frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, fr = cap.read()
        if not ok:
            print(f"[WARN] Cannot read frame {fi}, skip.")
            continue

        over = draw_grid_overlay(
            fr, H,
            x_max=float(args.grid_xmax),
            y_max=float(args.grid_ymax),
            step=float(args.grid_step),
            thick_major=2,
            thick_minor=1
        )

        # also draw clicked quad for sanity
        quad = src_pts.reshape(-1, 1, 2).astype(np.int32)
        cv2.polylines(over, [quad], isClosed=True, color=(0, 255, 255), thickness=3, lineType=cv2.LINE_AA)

        cv2.putText(over, f"frame={fi}  fps={fps:.2f}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)

        out_path = outdir / f"frame_{fi:06d}_grid.png"
        cv2.imwrite(str(out_path), over)
        print(f"[OK] wrote {out_path}")

    cap.release()
    print("[DONE] Open the exported PNGs and verify the grid lines lie on the ground markings.")


if __name__ == "__main__":
    main()
