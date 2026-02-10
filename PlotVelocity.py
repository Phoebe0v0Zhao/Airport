
import argparse
import csv
import json
import os
from typing import Any, Dict, List, Optional, Tuple


# =========================
# Brake rule (analysis/plot)
# =========================
BRAKE_SPEED_SMOOTH_ALPHA = 0.04
BRAKE_SPEED_THRESHOLD_PX_S = 25.0
# 先连续“在减速”(减速度>0)若干帧，随后平滑速度降到阈值以下，才进入刹车段
BRAKE_DECEL_MIN_PX_S2 = 0.0
BRAKE_DECEL_CONSEC_FRAMES = 2
# 进入刹车段后，速度回升到 (阈值 + hysteresis) 才退出（防止抖动）
BRAKE_RELEASE_HYST_PX_S = 5.0


def _to_int(v) -> Optional[int]:
	if v is None or v == "":
		return None
	try:
		return int(float(v))
	except Exception:
		return None


def _to_float(v) -> Optional[float]:
	if v is None or v == "":
		return None
	try:
		return float(v)
	except Exception:
		return None


def _to_bool(v) -> Optional[bool]:
	if v is None or v == "":
		return None
	return str(v).strip().lower() in {"1", "true", "t", "yes", "y"}


def _export_speed_csv_from_jsonl(
	jsonl_path: str,
	out_csv_path: str,
	track_id: int,
	cls_name: str = "truck",
) -> int:
	rows: List[Dict[str, Any]] = []
	with open(jsonl_path, "r", encoding="utf-8") as f:
		for line in f:
			line = line.strip()
			if not line:
				continue
			rec = json.loads(line)
			t = rec.get("time_sec", None)
			frame_idx = rec.get("frame_idx", None)
			# 兼容两种 jsonl：
			# 1) 旧版：{"detections": [{"cls":"truck", "track_id":.., "speed_px_s":..}]}
			# 2) 新版(离线 stitch 输出)：{"trucks": [{"track_id":.., "speed_px_s":.., "braking":..}]}
			dets = rec.get("detections", None)
			if dets is None:
				dets = rec.get("trucks", [])
			if dets is None:
				dets = []
			for d in dets:
				if not isinstance(d, dict):
					continue
				if "cls" in d:
					# old format
					if d.get("cls") != cls_name:
						continue
				else:
					# new format has only trucks list; cls_name is ignored
					pass
				if int(d.get("track_id", -1)) != int(track_id):
					continue
				rows.append({
					"frame_idx": _to_int(frame_idx),
					"time_sec": _to_float(t),
					"speed_px_s": _to_float(d.get("speed_px_s", None)),
					"speed_kmh": _to_float(d.get("speed_kmh", None)),
					# 如果 jsonl 里已经有平滑速度/刹车字段，也先带出来（后续仍会按本脚本规则重算）
					"brake_speed_smooth_px_s": _to_float(d.get("brake_speed_smooth_px_s", None)),
					"braking": _to_bool(d.get("braking", None)),
				})

	rows = [r for r in rows if r.get("frame_idx") is not None]
	rows.sort(key=lambda r: int(r["frame_idx"]))

	# recompute braking per the latest rule (smoothed speed threshold)
	brake_speed_smooth_px_s = None  # type: Optional[float]
	prev_t = None  # type: Optional[float]
	prev_smooth = None  # type: Optional[float]
	decel_streak = 0
	in_brake_segment = False
	for r in rows:
		sp = r.get("speed_px_s", None)
		t = r.get("time_sec", None)
		if sp is None:
			r["brake_speed_smooth_px_s"] = None
			r["brake_decel_px_s2"] = None
			r["braking"] = False
			prev_t = t
			prev_smooth = None
			decel_streak = 0
			in_brake_segment = False
			continue

		if brake_speed_smooth_px_s is None:
			brake_speed_smooth_px_s = float(sp)
			prev_smooth = float(brake_speed_smooth_px_s)
			prev_t = t
			decel_streak = 0
			in_brake_segment = False
			braking = False
			r["brake_speed_smooth_px_s"] = float(brake_speed_smooth_px_s)
			r["brake_decel_px_s2"] = None
			r["braking"] = False
			continue
		else:
			a = float(BRAKE_SPEED_SMOOTH_ALPHA)
			brake_speed_smooth_px_s = a * float(sp) + (1.0 - a) * float(brake_speed_smooth_px_s)

			# compute decel on smoothed speed: decel = (prev_v - v)/dt
			dt = None
			if t is not None and prev_t is not None:
				try:
					dt_v = float(t) - float(prev_t)
					if dt_v > 1e-6:
						dt = dt_v
				except Exception:
					dt = None
			if dt is None:
				dt = 1.0

			decel = None
			if prev_smooth is not None:
				decel = float((float(prev_smooth) - float(brake_speed_smooth_px_s)) / float(dt))

			# decel streak (require continuous slowing-down)
			if decel is not None and decel > float(BRAKE_DECEL_MIN_PX_S2):
				decel_streak += 1
			else:
				decel_streak = 0

			# state machine
			thr = float(BRAKE_SPEED_THRESHOLD_PX_S)
			release_thr = thr + float(BRAKE_RELEASE_HYST_PX_S)
			v_s = float(brake_speed_smooth_px_s)
			if not in_brake_segment:
				# enter brake segment only if it has been decelerating for a while AND now slow enough
				if (decel_streak >= int(BRAKE_DECEL_CONSEC_FRAMES)) and (v_s <= thr):
					in_brake_segment = True
			else:
				# exit if speed recovers above threshold + hysteresis
				if v_s > release_thr:
					in_brake_segment = False

			braking = bool(in_brake_segment)

			prev_smooth = float(brake_speed_smooth_px_s)
			prev_t = t
			r["brake_decel_px_s2"] = (float(decel) if decel is not None else None)
			r["brake_decel_streak"] = int(decel_streak)
			r["brake_state"] = ("BRAKING" if in_brake_segment else ("DECEL" if decel_streak > 0 else "CRUISE"))

		r["brake_speed_smooth_px_s"] = float(brake_speed_smooth_px_s)
		r["braking"] = bool(braking)

	os.makedirs(os.path.dirname(os.path.abspath(out_csv_path)) or ".", exist_ok=True)
	fieldnames = [
		"frame_idx",
		"time_sec",
		"speed_px_s",
		"speed_kmh",
		"brake_speed_smooth_px_s",
		"brake_decel_px_s2",
		"brake_decel_streak",
		"brake_state",
		"braking",
	]

	def _write_csv(path: str) -> None:
		with open(path, "w", newline="", encoding="utf-8") as f:
			w = csv.DictWriter(f, fieldnames=fieldnames)
			w.writeheader()
			w.writerows(rows)

	try:
		_write_csv(out_csv_path)
	except PermissionError:
		# 常见原因：CSV 正被 Excel/其他程序占用；换一个文件名兜底。
		base, ext = os.path.splitext(out_csv_path)
		alt = f"{base}_{os.getpid()}{ext or '.csv'}"
		_write_csv(alt)
		print(f"[warn] Permission denied writing: {out_csv_path}")
		print(f"[warn] Wrote to alternate path: {alt}")
		out_csv_path = alt

	return len(rows)


def _read_speed_csv(csv_path: str) -> Dict[str, List[Any]]:
	cols: Dict[str, List[Any]] = {
		"frame_idx": [],
		"time_sec": [],
		"speed_px_s": [],
		"speed_kmh": [],
		"brake_speed_smooth_px_s": [],
		"brake_decel_px_s2": [],
		"brake_decel_streak": [],
		"brake_state": [],
		"braking": [],
	}

	with open(csv_path, "r", encoding="utf-8") as f:
		reader = csv.DictReader(f)
		for row in reader:
			cols["frame_idx"].append(_to_int(row.get("frame_idx")))
			cols["time_sec"].append(_to_float(row.get("time_sec")))
			cols["speed_px_s"].append(_to_float(row.get("speed_px_s")))
			cols["speed_kmh"].append(_to_float(row.get("speed_kmh")))
			cols["brake_speed_smooth_px_s"].append(_to_float(row.get("brake_speed_smooth_px_s")))
			cols["brake_decel_px_s2"].append(_to_float(row.get("brake_decel_px_s2")))
			cols["brake_decel_streak"].append(_to_int(row.get("brake_decel_streak")))
			cols["brake_state"].append(row.get("brake_state"))
			cols["braking"].append(_to_bool(row.get("braking")))

	return cols


def _plot_with_matplotlib(cols: Dict[str, List[Any]], x_key: str, y_key: str, out_path: str, title: str):
	import matplotlib

	matplotlib.use("Agg")
	import matplotlib.pyplot as plt

	x = cols.get(x_key, [])
	sp_raw = cols.get("speed_px_s", [])
	sp_smooth = cols.get("brake_speed_smooth_px_s", [])
	braking = cols.get("braking", [])

	# y axis selection
	if y_key == "speed_px_s":
		y = sp_raw
	elif y_key == "brake_speed_smooth_px_s":
		y = sp_smooth
	else:
		y = cols.get(y_key, [])

	x2 = []
	y2 = []
	for xi, yi, bi in zip(x, y, braking):
		if xi is None or yi is None:
			continue
		x2.append(float(xi))
		y2.append(float(yi))

	if not x2:
		raise RuntimeError(f"No valid points for plot: x={x_key}, y={y_key}")

	plt.figure(figsize=(12, 5), dpi=160)
	plt.plot(x2, y2, color="#1f77b4", linewidth=1.6, label=y_key)
	# If plotting raw speed, also overlay smoothed speed (brake rule base)
	if y_key == "speed_px_s":
		xs2 = []
		ys2 = []
		for xi, yi in zip(x, sp_smooth):
			if xi is None or yi is None:
				continue
			xs2.append(float(xi))
			ys2.append(float(yi))
		if xs2:
			plt.plot(xs2, ys2, color="#ff7f0e", linewidth=1.6, label="brake_speed_smooth_px_s")

	# braking markers: always mark on raw speed when available (更直观)
	brake_marker = []
	for xi, yi_raw, bi in zip(x, sp_raw, braking):
		if xi is None or yi_raw is None:
			continue
		if bool(bi):
			brake_marker.append((float(xi), float(yi_raw)))
	if brake_marker:
		bx = [p[0] for p in brake_marker]
		by = [p[1] for p in brake_marker]
		plt.scatter(bx, by, s=18, color="#d62728", label="braking")

	plt.title(title)
	plt.xlabel(x_key)
	plt.ylabel(y_key)
	plt.grid(True, alpha=0.25)
	plt.legend(loc="best")
	plt.tight_layout()
	plt.savefig(out_path)
	plt.close()


def _plot_with_opencv(cols: Dict[str, List[Any]], x_key: str, y_key: str, out_path: str, title: str):
	import cv2
	import numpy as np

	x = cols.get(x_key, [])
	y = cols.get(y_key, [])
	sp_raw = cols.get("speed_px_s", [])
	braking = cols.get("braking", [])

	pts = []
	brake_pts = []
	for xi, yi, yi_raw, bi in zip(x, y, sp_raw, braking):
		if xi is None or yi is None:
			continue
		pts.append((float(xi), float(yi)))
		if bool(bi):
			# marker on raw speed if available
			if yi_raw is None:
				brake_pts.append((float(xi), float(yi)))
			else:
				brake_pts.append((float(xi), float(yi_raw)))

	if len(pts) < 2:
		raise RuntimeError("Not enough points to plot")

	xs = np.array([p[0] for p in pts], dtype=np.float32)
	ys = np.array([p[1] for p in pts], dtype=np.float32)

	w, h = 1200, 520
	pad_l, pad_r, pad_t, pad_b = 70, 30, 50, 60
	img = np.full((h, w, 3), 255, dtype=np.uint8)

	x_min, x_max = float(xs.min()), float(xs.max())
	y_min, y_max = float(ys.min()), float(ys.max())
	if abs(x_max - x_min) < 1e-6:
		x_max = x_min + 1.0
	if abs(y_max - y_min) < 1e-6:
		y_max = y_min + 1.0

	def map_pt(xv: float, yv: float) -> Tuple[int, int]:
		xx = pad_l + (xv - x_min) / (x_max - x_min) * (w - pad_l - pad_r)
		yy = (h - pad_b) - (yv - y_min) / (y_max - y_min) * (h - pad_t - pad_b)
		return int(round(xx)), int(round(yy))

	# axes
	cv2.line(img, (pad_l, pad_t), (pad_l, h - pad_b), (0, 0, 0), 2)
	cv2.line(img, (pad_l, h - pad_b), (w - pad_r, h - pad_b), (0, 0, 0), 2)

	# polyline
	poly = np.array([map_pt(xv, yv) for xv, yv in pts], dtype=np.int32).reshape(-1, 1, 2)
	cv2.polylines(img, [poly], isClosed=False, color=(31, 119, 180), thickness=2)

	# braking points
	for xv, yv in brake_pts:
		px, py = map_pt(xv, yv)
		cv2.circle(img, (px, py), 4, (39, 39, 214), -1)

	cv2.putText(img, title, (pad_l, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
	cv2.putText(img, f"x: {x_key}", (pad_l, h - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
	cv2.putText(img, f"y: {y_key}", (w - 220, h - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

	cv2.imwrite(out_path, img)


def main():
	parser = argparse.ArgumentParser(description="Export truck speed CSV and plot curve")
	parser.add_argument(
		"--jsonl",
		default=r"E:\Airport\truck_speed_brake_stitched_pass2.jsonl",
		help="input jsonl path (supports old detections_by_frame.jsonl and new truck_speed_brake_stitched*.jsonl)",
	)
	parser.add_argument("--track-id", type=int, default=5, help="truck track_id")
	parser.add_argument("--cls", default="truck", help="class name in jsonl detections")
	parser.add_argument("--csv", default=r"E:\Airport\truck_5_speed.csv", help="output csv path")
	parser.add_argument("--out", default=r"E:\Airport\truck_5_speed.png", help="output image path")
	parser.add_argument("--x", default="time_sec", choices=["time_sec", "frame_idx"], help="x axis")
	parser.add_argument("--y", default="speed_px_s", choices=["speed_px_s", "brake_speed_smooth_px_s", "speed_kmh"], help="y axis")
	parser.add_argument("--title", default="Truck ID5 speed curve", help="plot title")
	args = parser.parse_args()

	csv_path = os.path.abspath(args.csv)
	out_path = os.path.abspath(args.out)
	jsonl_path = os.path.abspath(args.jsonl)

	# Export CSV from jsonl if available
	if os.path.exists(jsonl_path):
		pts = _export_speed_csv_from_jsonl(jsonl_path, csv_path, track_id=int(args.track_id), cls_name=str(args.cls))
		print(f"exported csv: {csv_path} (points={pts})")
	else:
		print(f"jsonl not found, will plot existing csv: {jsonl_path}")

	cols = _read_speed_csv(csv_path)

	os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

	try:
		_plot_with_matplotlib(cols, args.x, args.y, out_path, args.title)
		backend = "matplotlib"
	except Exception as e:
		# fallback: no matplotlib installed
		_plot_with_opencv(cols, args.x, args.y, out_path, args.title)
		backend = f"opencv (fallback, matplotlib error: {type(e).__name__})"

	print(f"saved: {out_path}")
	print(f"backend: {backend}")


if __name__ == "__main__":
	main()

