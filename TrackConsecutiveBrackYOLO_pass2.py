"""TrackConsecutiveBrackYOLO_pass2.py

用途：把“Pass2（离线 tracklet 拼接 + 速度/刹车重算 + 输出视频/jsonl）”单独拎出来，方便你反复调参。

输入：优先读取同目录的 `truck_tracklets_raw.jsonl`（如果你开启了 SAVE_RAW_JSONL）。
若不存在，则回退读取 `truck_speed_brake_stitched.jsonl`（上一轮输出也包含 temp_id，可重建 tracklets）。

输出：
- `truck_speed_brake_stitched_pass2.jsonl`
- `Airportvideo_truck_speed_brake_stitched_pass2.mp4`
- `stitch_mapping_pass2.json`（temp_id -> track_id 映射 + 选中的拼接边）

运行：
  python TrackConsecutiveBrackYOLO_pass2.py
"""

from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Tuple

import cv2

import TrackConsecutiveBrackYOLO as core


# ============================================================
# 0) 配置（你主要调这里）
# ============================================================

# 输入 jsonl（不填则自动选：raw 优先，否则 stitched）
INPUT_JSONL: Optional[str] = None

# 视频路径（默认沿用 core 脚本的路径规则：当前目录/videos/Airportvideo.mp4）
VIDEO_PATH: Optional[str] = None

# ---- stitching 参数（调这个解决 ID5/ID10）----
core.ENABLE_STITCHING = True
core.STITCH_MAX_GAP_FRAMES = 720          # 断轨最大间隔：先加大看看能否连上
core.STITCH_VELOCITY_POINTS = 4
core.STITCH_MAX_DIST_RATIO = 1        # 外推误差容忍：越大越容易合并（也更易误合）
core.STITCH_MAX_DIST_PX_MIN = 120.0
core.STITCH_MAX_SIZE_RATIO = 2.2

# ---- 速度/刹车参数（一般不用频繁调）----
# EMA alpha 越小越平滑
core.SPEED_SMOOTH_ALPHA = 0.25
core.ENABLE_TRUCK_BRAKE_DETECT = True
core.BRAKE_SPEED_SMOOTH_ALPHA = 0.08
core.BRAKE_SPEED_THRESHOLD_PX_S = 25.0
core.BRAKE_CONSEC_FRAMES = 2

# 预览弹窗（Pass2 写视频时显示）
core.SHOW_PREVIEW = True


# ============================================================
# 1) 读取输入 jsonl，重建 frame_records
# ============================================================

def _auto_pick_input_jsonl() -> str:
    cwd = os.getcwd()
    cand1 = os.path.join(cwd, "truck_tracklets_raw.jsonl")
    cand2 = os.path.join(cwd, "truck_speed_brake_stitched.jsonl")
    if os.path.exists(cand1):
        return cand1
    if os.path.exists(cand2):
        return cand2
    raise FileNotFoundError(
        "找不到输入 jsonl：truck_tracklets_raw.jsonl / truck_speed_brake_stitched.jsonl。\n"
        "请先运行一次 TrackConsecutiveBrackYOLO.py，或把 INPUT_JSONL 指向你已有的 jsonl。"
    )


def _load_frame_records(jsonl_path: str) -> List[Dict]:
    out: List[Dict] = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            fi = int(obj.get("frame_idx"))
            ts = float(obj.get("time_sec"))
            trucks_in = obj.get("trucks", [])
            trucks: List[Dict] = []
            if isinstance(trucks_in, list):
                for d in trucks_in:
                    if not isinstance(d, dict):
                        continue
                    b = d.get("bbox")
                    if not (isinstance(b, list) and len(b) == 4):
                        continue
                    temp_id = d.get("temp_id", None)
                    if temp_id is None:
                        # 兼容旧字段名（若你自己改过）
                        temp_id = d.get("tracklet_id", None)
                    if temp_id is None:
                        # 如果输入是 stitched 的 jsonl 但没有 temp_id，就无法重建 tracklets
                        continue
                    trucks.append(
                        {
                            "bbox": [int(b[0]), int(b[1]), int(b[2]), int(b[3])],
                            "conf": float(d.get("conf", 0.0)),
                            "temp_id": int(temp_id),
                        }
                    )
            out.append({"frame_idx": fi, "time_sec": ts, "trucks": trucks})

    out.sort(key=lambda r: int(r["frame_idx"]))
    return out


def _infer_range(frame_records: List[Dict]) -> Tuple[int, int]:
    if not frame_records:
        return (0, 0)
    frames = [int(fr["frame_idx"]) for fr in frame_records]
    start_f = int(min(frames))
    end_f = int(max(frames)) + 1
    return start_f, end_f


# ============================================================
# 2) Pass2 主流程
# ============================================================

def main() -> None:
    print("[pass2] cwd:", os.getcwd())

    jsonl_in = INPUT_JSONL or _auto_pick_input_jsonl()
    print("[pass2] input jsonl:", jsonl_in)

    video_path = VIDEO_PATH or os.path.join(os.getcwd(), "videos", "Airportvideo.mp4")
    print("[pass2] video path:", video_path)

    frame_records = _load_frame_records(jsonl_in)
    if not frame_records:
        raise RuntimeError("输入 jsonl 为空或不包含可用 trucks/temp_id。")

    start_frame, end_frame = _infer_range(frame_records)
    print(f"[pass2] frame range: [{start_frame}, {end_frame})  frames={len(frame_records)}")

    # 重建 tracklets
    tracklets = core._build_tracklets(frame_records)
    print(f"[pass2] tracklets: {len(tracklets)}")

    # stitching
    temp_to_stitched, chosen_edges = core.stitch_tracklets(tracklets)
    stitched_ids = sorted(set(temp_to_stitched.values()))
    print(f"[pass2] stitched tracks: {len(stitched_ids)} | edges chosen: {len(chosen_edges)}")

    # 保存映射，方便你看是不是把 5/10 合并了
    mapping_path = os.path.join(os.getcwd(), "stitch_mapping_pass2.json")
    with open(mapping_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "input_jsonl": jsonl_in,
                "stitch_params": {
                    "STITCH_MAX_GAP_FRAMES": core.STITCH_MAX_GAP_FRAMES,
                    "STITCH_VELOCITY_POINTS": core.STITCH_VELOCITY_POINTS,
                    "STITCH_MAX_DIST_RATIO": core.STITCH_MAX_DIST_RATIO,
                    "STITCH_MAX_DIST_PX_MIN": core.STITCH_MAX_DIST_PX_MIN,
                    "STITCH_MAX_SIZE_RATIO": core.STITCH_MAX_SIZE_RATIO,
                },
                "temp_to_track_id": temp_to_stitched,
                "chosen_edges": [
                    {"end_temp_id": int(i), "start_temp_id": int(j), "score": float(s)}
                    for (i, j, s) in chosen_edges
                ],
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print("[pass2] saved mapping:", mapping_path)

    # 在 stitched 上重算速度/刹车
    # 这里 core 内部不依赖 fps 参数（保留该参数只是接口兼容），所以直接传 0.0 也行
    frame_dets = core._compute_speed_and_brake(frame_records, tracklets, temp_to_stitched, fps=0.0)

    out_jsonl = os.path.join(os.getcwd(), "truck_speed_brake_stitched_pass2.jsonl")
    core._write_jsonl(out_jsonl, frame_records, frame_dets)
    print("[pass2] saved jsonl:", out_jsonl)

    # 写视频
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频：{video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 30.0

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out_video = os.path.join(os.getcwd(), "Airportvideo_truck_speed_brake_stitched_pass2.mp4")
    print("[pass2] writing video...")
    core._draw_and_write_video(cap, out_video, float(fps), int(w), int(h), int(start_frame), int(end_frame), frame_dets)
    cap.release()

    print("[pass2] saved video:", out_video)


if __name__ == "__main__":
    main()
