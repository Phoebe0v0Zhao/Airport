"""TrackConsecutiveBrackYOLO.py

精简版：仅保留 truck 的速度估计与刹车(减速)判定，并在“跑完视频后”做一次 tracklet 拼接后处理，
用于修复类似 ID5/ID10 这种同车断轨。

实现方式：
1) 第1遍：YOLO 检测 + 轻量 IoU 在线追踪，生成临时 temp_track_id 的 tracklets（不做最终速度/刹车）。
2) 离线：对 tracklets 做拼接（运动外推 + 尺寸一致性 + 时间间隔），得到 stitched_id。
3) 第2遍：用 stitched_id 重算速度/刹车，并输出 jsonl + 标注视频。
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
import time
from typing import Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np
import torch

try:
    import yaml  # type: ignore
except ModuleNotFoundError:
    yaml = None

# ============================================================
# Torch compatibility patch (YOLOv7 / older torch)
# Fix: torch<1.10 nn.Upsample has no attribute recompute_scale_factor
# ============================================================
import torch.nn as nn


if not hasattr(nn.Upsample, "_patched_for_recompute_scale_factor"):
    _old_forward = nn.Upsample.forward

    def _patched_forward(self, input):
        if not hasattr(self, "recompute_scale_factor"):
            self.recompute_scale_factor = None
        return _old_forward(self, input)

    nn.Upsample.forward = _patched_forward
    nn.Upsample._patched_for_recompute_scale_factor = True


# ============================================================
# 0) 配置
# ============================================================

# YOLOv7 仓库路径（根目录里必须有 models/ utils/）
YOLOV7_DIR = r"E:/YOLO/yolov7"
# YOLOv7 权重路径
YOLO_WEIGHTS = r"E:/YOLO/yolov7/weights/yolov7.pt"

# 处理视频的时间窗（秒）
START_SEC = 150
END_SEC = 165

# 推理/性能
AUTO_USE_CUDA = True
USE_FP16_ON_CUDA = True
YOLO_IMG_SIZE = 640
YOLO_CONF_THRES = 0.25
YOLO_IOU_THRES = 0.45

# 仅保留 truck
TRUCK_CLASS_NAME = "truck"

# 在线追踪（生成 tracklets 的临时 ID）
TRUCK_MATCH_IOU_THR = 0.30
TRUCK_MAX_AGE_FRAMES = 30

# 离线 tracklet 拼接（修复断轨）
ENABLE_STITCHING = True
STITCH_MAX_GAP_FRAMES = 90  # 允许断开最大帧数（例如 45 帧 @30fps ≈ 1.5s）
STITCH_VELOCITY_POINTS = 4  # 用末尾多少个点估计速度
STITCH_MAX_DIST_RATIO = 0.70  # 允许的外推误差：min(short_side)*ratio
STITCH_MAX_DIST_PX_MIN = 60.0
STITCH_MAX_SIZE_RATIO = 1.8  # bbox short-side 比例不能差太多

# 速度与刹车判定
# EMA alpha 越小越平滑（更慢响应、更抗抖）
SPEED_SMOOTH_ALPHA = 0.25
METERS_PER_PIXEL: Optional[float] = None  # 已知比例（米/像素）才填，否则输出 px/s

# 速度估计用哪个点代表车辆位置：
# - "center": bbox 几何中心（容易被升降台/吊装导致的高度变化影响）
# - "bottom_center": bbox 底边中心（更接近车辆与地面的接触点，通常更稳）
SPEED_POINT_MODE = "bottom_center"

# 如果遇到“升降台抬起导致 bbox 变高、中心点上移，速度被误判很大”的情况：
# 开启该抑制逻辑：当检测到 bbox 高度显著增加、且横向几乎不动但垂直速度很大时，忽略垂直分量。
SUPPRESS_VERTICAL_LIFT = True
LIFT_HEIGHT_INCREASE_RATIO_THR = 0.18  # 高度相对增幅阈值，例如 0.18=18%
LIFT_DX_PX_S_MAX = 15.0               # 横向速度很小
LIFT_DY_PX_S_MIN = 80.0               # 但垂向速度很大

ENABLE_TRUCK_BRAKE_DETECT = True
BRAKE_SPEED_SMOOTH_ALPHA = 0.08
BRAKE_SPEED_THRESHOLD_PX_S = 25.0
BRAKE_CONSEC_FRAMES = 2
BRAKE_TEXT = "BRAKE"
BRAKE_TEXT_COLOR = (0, 0, 255)

# 输出
SHOW_PREVIEW = True  # 运行时是否弹窗预览（按 q 退出）
PASS1_SHOW_PREVIEW = False  # Pass1 也弹窗（只画检测框+temp_id，用于确认在跑）
PROGRESS_EVERY_N_FRAMES = 30  # Pass1 每多少帧打印一次进度（0=不打印）
SAVE_RAW_JSONL = False  # 是否保存第一遍（未 stitch）的 jsonl


# ============================================================
# 1) YOLOv7 imports（通过 sys.path 注入）
# ============================================================
sys.path.insert(0, YOLOV7_DIR)

from utils.datasets import letterbox  # noqa: E402
from utils.general import non_max_suppression, scale_coords  # noqa: E402


# ============================================================
# 2) 数据结构
# ============================================================


@dataclass(frozen=True)
class Det:
    bbox: Tuple[int, int, int, int]
    conf: float
    temp_id: int


@dataclass(frozen=True)
class Obs:
    frame_idx: int
    time_sec: float
    bbox: Tuple[int, int, int, int]
    center: Tuple[float, float]
    conf: float


# ============================================================
# 3) 几何/工具函数
# ============================================================


def load_class_names(yolov7_dir: str) -> List[str]:
    candidates = [
        os.path.join(yolov7_dir, "data", "coco.names"),
        os.path.join(yolov7_dir, "data", "names", "coco.names"),
        os.path.join(yolov7_dir, "cfg", "coco.names"),
        os.path.join(yolov7_dir, "coco.names"),
    ]
    for p in candidates:
        if os.path.exists(p):
            with open(p, "r", encoding="utf-8") as f:
                return [line.strip() for line in f if line.strip()]

    if yaml is not None:
        yaml_candidates = [
            os.path.join(yolov7_dir, "data", "coco.yaml"),
            os.path.join(yolov7_dir, "data", "coco128.yaml"),
        ]
        for p in yaml_candidates:
            if os.path.exists(p):
                with open(p, "r", encoding="utf-8") as f:
                    data = yaml.safe_load(f)
                names = data.get("names", None)
                if isinstance(names, dict):
                    return [names[i] for i in sorted(names.keys())]
                if isinstance(names, list):
                    return names

    raise FileNotFoundError(f"找不到 coco.names / coco.yaml。请确认 YOLOV7_DIR 是否正确：{yolov7_dir}")


def bbox_iou_xyxy(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    iw = max(0, inter_x2 - inter_x1)
    ih = max(0, inter_y2 - inter_y1)
    inter = iw * ih
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    denom = area_a + area_b - inter
    if denom <= 0:
        return 0.0
    return float(inter / denom)


def bbox_center_xyxy(b: Tuple[int, int, int, int]) -> Tuple[float, float]:
    x1, y1, x2, y2 = b
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def bbox_anchor_xyxy(b: Tuple[int, int, int, int], mode: str) -> Tuple[float, float]:
    """给定 bbox，返回用于速度/拼接的代表点。"""
    x1, y1, x2, y2 = b
    if mode == "center":
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
    if mode == "bottom_center":
        return ((x1 + x2) / 2.0, float(y2))
    raise ValueError(f"Unknown SPEED_POINT_MODE: {mode}")


def bbox_height_xyxy(b: Tuple[int, int, int, int]) -> float:
    x1, y1, x2, y2 = b
    return float(max(1, y2 - y1))


def bbox_short_side(b: Tuple[int, int, int, int]) -> float:
    x1, y1, x2, y2 = b
    return float(max(1, min(x2 - x1, y2 - y1)))


def _euclid(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return float(((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5)


def _estimate_velocity(track: List[Obs], n: int) -> Tuple[float, float]:
    """用最后 n 个点估计速度向量（像素/秒）。"""
    if len(track) < 2:
        return (0.0, 0.0)

    pts = track[-max(2, int(n)) :]
    t0 = float(pts[0].time_sec)
    t1 = float(pts[-1].time_sec)
    dt = t1 - t0
    if dt <= 1e-6:
        return (0.0, 0.0)

    x0, y0 = pts[0].center
    x1, y1 = pts[-1].center
    return ((x1 - x0) / dt, (y1 - y0) / dt)


class _DSU:
    def __init__(self, items: Iterable[int]):
        self.parent = {int(x): int(x) for x in items}

    def find(self, x: int) -> int:
        x = int(x)
        p = self.parent.get(x, x)
        if p != x:
            p = self.find(p)
            self.parent[x] = p
        return p

    def union(self, a: int, b: int) -> None:
        ra = self.find(a)
        rb = self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def stitch_tracklets(tracklets: Dict[int, List[Obs]]) -> Tuple[Dict[int, int], List[Tuple[int, int, float]]]:
    """离线拼接 tracklets，返回 temp_id -> stitched_id 以及 (end_id,start_id,score) 连接列表。"""
    if not ENABLE_STITCHING:
        ids = sorted(tracklets.keys())
        return ({tid: tid for tid in ids}, [])

    tids = sorted(tracklets.keys())
    if len(tids) <= 1:
        return ({tid: tid for tid in tids}, [])

    # 准备每个 tracklet 的摘要
    summary = {}
    for tid in tids:
        tr = sorted(tracklets[tid], key=lambda o: o.frame_idx)
        summary[tid] = {
            "start_frame": tr[0].frame_idx,
            "end_frame": tr[-1].frame_idx,
            "start_time": tr[0].time_sec,
            "end_time": tr[-1].time_sec,
            "start_center": tr[0].center,
            "end_center": tr[-1].center,
            "start_bbox": tr[0].bbox,
            "end_bbox": tr[-1].bbox,
            "end_v": _estimate_velocity(tr, STITCH_VELOCITY_POINTS),
        }

    # 枚举候选连接 (i -> j)
    edges: List[Tuple[float, int, int]] = []  # (score, end_id, start_id)
    for i in tids:
        ei = summary[i]
        for j in tids:
            if i == j:
                continue
            sj = summary[j]
            if sj["start_frame"] <= ei["end_frame"]:
                continue
            gap = int(sj["start_frame"] - ei["end_frame"])
            if gap <= 0 or gap > int(STITCH_MAX_GAP_FRAMES):
                continue

            dt = float(sj["start_time"] - ei["end_time"])
            vx, vy = ei["end_v"]
            pred = (ei["end_center"][0] + vx * dt, ei["end_center"][1] + vy * dt)
            dist = _euclid(pred, sj["start_center"])

            s_end = bbox_short_side(ei["end_bbox"])
            s_start = bbox_short_side(sj["start_bbox"])
            size_ratio = max(s_end, s_start) / max(1e-6, min(s_end, s_start))

            dist_thr = max(float(STITCH_MAX_DIST_PX_MIN), float(min(s_end, s_start) * float(STITCH_MAX_DIST_RATIO)))
            if dist > dist_thr:
                continue
            if size_ratio > float(STITCH_MAX_SIZE_RATIO):
                continue

            # score 越小越像同一辆车
            score = float(dist + 10.0 * abs(np.log(size_ratio)))
            edges.append((score, i, j))

    edges.sort(key=lambda x: x[0])

    # one-to-one greedy matching
    end_used = set()
    start_used = set()
    chosen: List[Tuple[int, int, float]] = []
    for score, i, j in edges:
        if i in end_used or j in start_used:
            continue
        # 防止时间倒流的链式冲突：确保 i 的结束早于 j 的开始（已保证）
        end_used.add(i)
        start_used.add(j)
        chosen.append((i, j, float(score)))

    # 以 chosen 边做并查集合并
    dsu = _DSU(tids)
    for i, j, _ in chosen:
        dsu.union(i, j)

    # 为每个连通分量分配新的 stitched_id：按最早出现顺序编号 1..N
    comp_to_ids: Dict[int, List[int]] = {}
    for tid in tids:
        r = dsu.find(tid)
        comp_to_ids.setdefault(r, []).append(tid)

    comps = list(comp_to_ids.items())
    comps.sort(key=lambda kv: min(summary[tid]["start_frame"] for tid in kv[1]))

    temp_to_stitched: Dict[int, int] = {}
    for stitched_id, (_, members) in enumerate(comps, start=1):
        for tid in members:
            temp_to_stitched[int(tid)] = int(stitched_id)

    return temp_to_stitched, chosen


def _run_first_pass(
    cap: cv2.VideoCapture,
    model,
    device: torch.device,
    class_names: List[str],
    fps: float,
    start_frame: int,
    end_frame: int,
) -> List[Dict]:
    """第1遍：检测 + 临时在线追踪，输出每帧的 truck det（带 temp_id）。"""
    img_size = int(YOLO_IMG_SIZE)

    t0 = time.perf_counter()
    total = max(1, int(end_frame) - int(start_frame))

    # temp tracking state
    # temp_id -> {bbox, center, last_frame, age}
    tracks: Dict[int, Dict] = {}
    next_id = 1

    cap.set(cv2.CAP_PROP_POS_FRAMES, int(start_frame))
    frame_idx = int(start_frame)
    frame_records: List[Dict] = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx >= int(end_frame):
            break

        # age all tracks
        for tid in list(tracks.keys()):
            tracks[tid]["age"] = int(tracks[tid].get("age", 0)) + 1

        img = letterbox(frame, new_shape=img_size)[0]
        img = img[:, :, ::-1].transpose(2, 0, 1)
        img = np.ascontiguousarray(img)

        img_t = torch.from_numpy(img).to(device)
        if device.type == "cuda" and USE_FP16_ON_CUDA:
            img_t = img_t.half() / 255.0
        else:
            img_t = img_t.float() / 255.0
        if img_t.ndimension() == 3:
            img_t = img_t.unsqueeze(0)

        with torch.no_grad():
            pred = model(img_t)[0]
            det = non_max_suppression(pred, float(YOLO_CONF_THRES), float(YOLO_IOU_THRES))[0]

        truck_boxes: List[Tuple[int, int, int, int]] = []
        truck_confs: List[float] = []
        if det is not None and len(det):
            det[:, :4] = scale_coords(img_t.shape[2:], det[:, :4], frame.shape).round()
            for *xyxy, conf, cls in det:
                cls_id = int(cls.item())
                cls_name = class_names[cls_id] if 0 <= cls_id < len(class_names) else f"id{cls_id}"
                if cls_name != TRUCK_CLASS_NAME:
                    continue
                x1, y1, x2, y2 = [int(v.item()) for v in xyxy]
                truck_boxes.append((x1, y1, x2, y2))
                truck_confs.append(float(conf.item()))

        # IoU greedy matching
        unmatched = set(range(len(truck_boxes)))
        det_temp_ids: Dict[int, int] = {}

        for tid, tinfo in list(tracks.items()):
            best_j: Optional[int] = None
            best_iou = 0.0
            for j in unmatched:
                iou = bbox_iou_xyxy(tinfo["bbox"], truck_boxes[j])
                if iou > best_iou:
                    best_iou = iou
                    best_j = j
            if best_j is None or best_iou < float(TRUCK_MATCH_IOU_THR):
                continue
            b = truck_boxes[best_j]
            tracks[tid].update(
                {
                    "bbox": b,
                    "center": bbox_anchor_xyxy(b, str(SPEED_POINT_MODE)),
                    "last_frame": int(frame_idx),
                    "age": 0,
                }
            )
            det_temp_ids[best_j] = int(tid)
            unmatched.remove(best_j)

        # new tracks
        for j in list(unmatched):
            tid = int(next_id)
            next_id += 1
            b = truck_boxes[j]
            tracks[tid] = {
                "bbox": b,
                "center": bbox_anchor_xyxy(b, str(SPEED_POINT_MODE)),
                "last_frame": int(frame_idx),
                "age": 0,
            }
            det_temp_ids[j] = tid

        # prune
        for tid in list(tracks.keys()):
            if int(tracks[tid].get("age", 0)) > int(TRUCK_MAX_AGE_FRAMES):
                del tracks[tid]

        # record
        t = float(frame_idx) / float(fps)
        dets: List[Dict] = []
        for j, b in enumerate(truck_boxes):
            dets.append(
                {
                    "bbox": [int(b[0]), int(b[1]), int(b[2]), int(b[3])],
                    "conf": float(truck_confs[j]),
                    "temp_id": int(det_temp_ids[j]),
                }
            )
        frame_records.append({"frame_idx": int(frame_idx), "time_sec": float(t), "trucks": dets})

        # progress / preview
        if PROGRESS_EVERY_N_FRAMES and ((frame_idx - start_frame) % int(PROGRESS_EVERY_N_FRAMES) == 0):
            done = int(frame_idx - start_frame)
            elapsed = max(1e-6, time.perf_counter() - t0)
            fps_eff = float(done) / float(elapsed)
            eta = float(total - done) / max(1e-6, fps_eff)
            print(f"Pass1 progress: {done}/{total} frames | {fps_eff:.2f} fps | ETA {eta:.1f}s")

        if PASS1_SHOW_PREVIEW:
            vis = frame.copy()
            for j, b in enumerate(truck_boxes):
                x1, y1, x2, y2 = [int(v) for v in b]
                cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 0, 0), 2)
                tid = int(det_temp_ids.get(j, 0))
                cv2.putText(
                    vis,
                    f"T{tid}",
                    (x1, max(0, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 0, 0),
                    2,
                )
            cv2.imshow("Pass1 Tracklets", vis)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        frame_idx += 1

    return frame_records


def _build_tracklets(frame_records: List[Dict]) -> Dict[int, List[Obs]]:
    tracklets: Dict[int, List[Obs]] = {}
    for fr in frame_records:
        fi = int(fr["frame_idx"])
        ts = float(fr["time_sec"])
        for d in fr.get("trucks", []):
            b = d.get("bbox", None)
            if not (isinstance(b, list) and len(b) == 4):
                continue
            bbox = (int(b[0]), int(b[1]), int(b[2]), int(b[3]))
            temp_id = int(d.get("temp_id", -1))
            if temp_id <= 0:
                continue
            obs = Obs(
                frame_idx=fi,
                time_sec=ts,
                bbox=bbox,
                center=bbox_anchor_xyxy(bbox, str(SPEED_POINT_MODE)),
                conf=float(d.get("conf", 0.0)),
            )
            tracklets.setdefault(temp_id, []).append(obs)

    for tid in list(tracklets.keys()):
        tracklets[tid].sort(key=lambda o: o.frame_idx)
    return tracklets


def _compute_speed_and_brake(
    frame_records: List[Dict],
    tracklets: Dict[int, List[Obs]],
    temp_to_stitched: Dict[int, int],
    fps: float,
) -> Dict[int, List[Dict]]:
    """在 stitched 轨迹上重算速度/刹车，输出 frame_idx -> det_records。"""

    # 先把每条 stitched 轨迹的观测合并
    stitched_obs: Dict[int, List[Tuple[int, int, Obs]]] = {}  # stitched_id -> [(frame_idx,temp_id,obs)]
    for temp_id, obs_list in tracklets.items():
        sid = int(temp_to_stitched.get(int(temp_id), int(temp_id)))
        for obs in obs_list:
            stitched_obs.setdefault(sid, []).append((obs.frame_idx, int(temp_id), obs))

    for sid in list(stitched_obs.keys()):
        stitched_obs[sid].sort(key=lambda x: x[0])

    # 计算每条 stitched 的速度与刹车状态，并回写到 frame 级别
    out: Dict[int, List[Dict]] = {int(fr["frame_idx"]): [] for fr in frame_records}

    for sid, items in stitched_obs.items():
        speed_ema = 0.0
        brake_speed_ema: Optional[float] = None
        brake_streak = 0

        prev_center: Optional[Tuple[float, float]] = None
        prev_time: Optional[float] = None
        prev_bbox: Optional[Tuple[int, int, int, int]] = None

        for frame_idx, temp_id, obs in items:
            inst_speed = 0.0
            if prev_center is not None and prev_time is not None:
                dt = float(obs.time_sec - prev_time)
                if dt > 1e-6:
                    dx = float(obs.center[0] - prev_center[0])
                    dy = float(obs.center[1] - prev_center[1])

                    # 抑制“升降台抬起”带来的垂直跳动：高度增大但横向几乎不动。
                    if SUPPRESS_VERTICAL_LIFT and prev_bbox is not None:
                        h0 = bbox_height_xyxy(prev_bbox)
                        h1 = bbox_height_xyxy(obs.bbox)
                        height_inc_ratio = (h1 - h0) / max(1e-6, h0)
                        vx = abs(dx) / dt
                        vy = abs(dy) / dt
                        if height_inc_ratio >= float(LIFT_HEIGHT_INCREASE_RATIO_THR) and vx <= float(LIFT_DX_PX_S_MAX) and vy >= float(LIFT_DY_PX_S_MIN):
                            dy = 0.0

                    inst_speed = (float((dx * dx + dy * dy) ** 0.5)) / dt

            speed_ema = float(SPEED_SMOOTH_ALPHA) * float(inst_speed) + (1.0 - float(SPEED_SMOOTH_ALPHA)) * float(speed_ema)

            braking = False
            if ENABLE_TRUCK_BRAKE_DETECT:
                if brake_speed_ema is None:
                    brake_speed_ema = float(speed_ema)
                    brake_streak = 0
                    braking = False
                else:
                    a = float(BRAKE_SPEED_SMOOTH_ALPHA)
                    brake_speed_ema = a * float(speed_ema) + (1.0 - a) * float(brake_speed_ema)
                    if float(brake_speed_ema) <= float(BRAKE_SPEED_THRESHOLD_PX_S):
                        brake_streak += 1
                    else:
                        brake_streak = 0
                    braking = (brake_streak >= int(BRAKE_CONSEC_FRAMES))

            det_out = {
                "track_id": int(sid),
                "temp_id": int(temp_id),
                "conf": float(obs.conf),
                "bbox": [int(obs.bbox[0]), int(obs.bbox[1]), int(obs.bbox[2]), int(obs.bbox[3])],
                "speed_px_s": float(speed_ema),
                "brake_speed_smooth_px_s": (float(brake_speed_ema) if brake_speed_ema is not None else None),
                "braking": bool(braking),
            }
            if METERS_PER_PIXEL is not None:
                speed_m_s = float(speed_ema * float(METERS_PER_PIXEL))
                det_out["speed_kmh"] = float(speed_m_s * 3.6)

            out[int(frame_idx)].append(det_out)

            prev_center = obs.center
            prev_time = float(obs.time_sec)
            prev_bbox = obs.bbox

    # 让每帧内的 det 有稳定顺序
    for fi in list(out.keys()):
        out[fi].sort(key=lambda d: (int(d.get("track_id", 0)), -float(d.get("conf", 0.0))))
    return out


def _write_jsonl(path: str, frame_records: List[Dict], frame_dets: Dict[int, List[Dict]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for fr in frame_records:
            fi = int(fr["frame_idx"])
            rec = {
                "frame_idx": fi,
                "time_sec": float(fr["time_sec"]),
                "trucks": frame_dets.get(fi, []),
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _draw_and_write_video(
    cap: cv2.VideoCapture,
    out_video: str,
    fps: float,
    w: int,
    h: int,
    start_frame: int,
    end_frame: int,
    frame_dets: Dict[int, List[Dict]],
) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_video, fourcc, float(fps), (int(w), int(h)))

    cap.set(cv2.CAP_PROP_POS_FRAMES, int(start_frame))
    frame_idx = int(start_frame)
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx >= int(end_frame):
            break

        dets = frame_dets.get(int(frame_idx), [])
        for d in dets:
            b = d.get("bbox", None)
            if not (isinstance(b, list) and len(b) == 4):
                continue
            x1, y1, x2, y2 = [int(v) for v in b]
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            sid = int(d.get("track_id", 0))
            sp = float(d.get("speed_px_s", 0.0))
            if METERS_PER_PIXEL is not None and d.get("speed_kmh", None) is not None:
                txt = f"ID{sid} {float(d['speed_kmh']):.1f} km/h"
            else:
                txt = f"ID{sid} {sp:.1f} px/s"

            cv2.putText(
                frame,
                txt,
                (x1, min(int(h) - 5, y2 + 18)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2,
            )

            if ENABLE_TRUCK_BRAKE_DETECT and bool(d.get("braking", False)):
                cv2.putText(
                    frame,
                    str(BRAKE_TEXT),
                    (x1, max(0, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    BRAKE_TEXT_COLOR,
                    2,
                )

        writer.write(frame)

        if SHOW_PREVIEW:
            cv2.imshow("Track+Brake", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        frame_idx += 1

    writer.release()
    if SHOW_PREVIEW:
        cv2.destroyAllWindows()


def main() -> None:
    print("当前工作目录：", os.getcwd())
    video_path = os.path.join(os.getcwd(), "videos", "Airportvideo.mp4")
    print("视频路径：", video_path)

    class_names = load_class_names(YOLOV7_DIR)
    print(f"Loaded {len(class_names)} classes.")

    if AUTO_USE_CUDA and torch.cuda.is_available():
        device = torch.device("cuda:0")
        torch.backends.cudnn.benchmark = True
    else:
        device = torch.device("cpu")

    print(f"Device: {device} | cuda_available={torch.cuda.is_available()} | fp16={bool(device.type == 'cuda' and USE_FP16_ON_CUDA)}")

    print("Loading YOLOv7 model...")
    checkpoint = torch.load(YOLO_WEIGHTS, map_location=device)
    model = checkpoint["model"]
    model.to(device).eval()
    if device.type == "cuda" and USE_FP16_ON_CUDA:
        model.half()
    else:
        model.float()
    print("YOLOv7 loaded successfully!")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"无法加载视频：{video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 30.0

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    start_frame = int(float(START_SEC) * float(fps))
    end_frame = int(float(END_SEC) * float(fps))

    print("Pass1: detecting + building tracklets...")
    frame_records = _run_first_pass(cap, model, device, class_names, float(fps), start_frame, end_frame)
    print(f"Pass1 done. Frames={len(frame_records)}")

    if SAVE_RAW_JSONL:
        raw_jsonl = os.path.join(os.getcwd(), "truck_tracklets_raw.jsonl")
        with open(raw_jsonl, "w", encoding="utf-8") as f:
            for fr in frame_records:
                f.write(json.dumps(fr, ensure_ascii=False) + "\n")
        print("Saved raw jsonl:", raw_jsonl)

    tracklets = _build_tracklets(frame_records)
    print(f"Tracklets: {len(tracklets)}")

    temp_to_stitched, chosen_edges = stitch_tracklets(tracklets)
    if ENABLE_STITCHING:
        print(f"Stitch edges chosen: {len(chosen_edges)}")

    frame_dets = _compute_speed_and_brake(frame_records, tracklets, temp_to_stitched, float(fps))

    out_jsonl = os.path.join(os.getcwd(), "truck_speed_brake_stitched.jsonl")
    _write_jsonl(out_jsonl, frame_records, frame_dets)
    print("Saved jsonl:", out_jsonl)

    # second pass for video output
    cap.release()
    cap2 = cv2.VideoCapture(video_path)
    if not cap2.isOpened():
        raise RuntimeError(f"无法重新打开视频：{video_path}")

    out_video = os.path.join(os.getcwd(), "Airportvideo_truck_speed_brake_stitched.mp4")
    print("Pass2: writing annotated video...")
    _draw_and_write_video(cap2, out_video, float(fps), int(w), int(h), start_frame, end_frame, frame_dets)
    cap2.release()
    print("Saved video:", out_video)


if __name__ == "__main__":
    main()
