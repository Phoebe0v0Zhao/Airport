import os
import sys
import json
import yaml
import math
import cv2
import torch
import numpy as np
# ============================================================
# Torch compatibility patch:
# Fix: torch<1.10 nn.Upsample has no attribute recompute_scale_factor
# ============================================================
import torch.nn as nn

if not hasattr(nn.Upsample, "_patched_for_recompute_scale_factor"):
    _old_forward = nn.Upsample.forward

    def _patched_forward(self, input):
        # Some YOLOv7 weights / code call Upsample.forward expecting
        # self.recompute_scale_factor to exist (newer torch).
        # Older torch does not have it, so we provide a safe default.
        if not hasattr(self, "recompute_scale_factor"):
            self.recompute_scale_factor = None
        return _old_forward(self, input)

    nn.Upsample.forward = _patched_forward
    nn.Upsample._patched_for_recompute_scale_factor = True


# ============================================================
# 0) TODO: 配置你的路径
# ============================================================

# TODO(1): 你的 YOLOv7 仓库路径（根目录里必须有 models/ utils/）
YOLOV7_DIR = r"E:/YOLO/yolov7"

# TODO(2): 你的 YOLOv7 权重路径
YOLO_WEIGHTS = r"E:\Airport\SH0129.pt"

# TODO(2.1): 这个权重文件里“相当于 person 的类别名”
# 说明：SH0129.pt 的 names 中没有 'person'，而是用 'staff' 表示工作人员/人。
PERSON_CLASS_NAME_IN_MODEL = "staff"

# TODO(3)(4): 你的 MMPose 0.x 模型 cfg/ckpt（必须是 COCO body 17点 的 topdown 模型）
# 你应当用：
#   mim search mmpose topdown_heatmap_res50_coco --remote
#   mim download mmpose --config topdown_heatmap_res50_coco_256x192 --dest E:\Airport\mmpose_models
# 然后把这里改成下载出来的真实路径
POSE_CFG = r"E:/Airport/mmpose_models/topdown_heatmap_res50_coco_256x192.py"
POSE_CKPT = r"E:/Airport/mmpose_models/res50_coco_256x192-ec54d7f3_20200709.pth"

# 处理视频的时间窗（秒）
START_SEC = 160#200
END_SEC = 170#220

# ============================================================
# 0.1) 动作可视化/调试开关
# ============================================================
# 说明：当前逻辑里“动作”不是一个独立检测框模型，而是基于关键点规则推断。
# 若 hand_raised/bending 都为 False，就只会画 person 框（不会出现动作标注）。
DRAW_ACTION_BOX = True                   # 触发动作时，给 person 再画一层“动作框”
DRAW_HAND_WRIST_BOX_WHEN_RAISED = True   # 触发举手时，在手腕附近画小框
DEBUG_ALWAYS_SHOW_ACTION_STATE = True    # 即使没有动作，也显示 UP/BEND 与关键点统计
DEBUG_SHOW_HAND_RULE_DETAILS = True     # 额外显示左右手(肩/肘/腕)分数与腕-肩高度差
DEBUG_PRINT_EVERY_N_FRAMES = 0           # 0=不打印；例如 30 表示每 30 帧打印一次

# 规则阈值（默认保持和原来一致，方便你调参）
POSE_KP_THR = 0.3
HAND_RAISED_MARGIN = 10
BEND_ANGLE_DEG = 35

# 举手规则可选：严格版要求“腕在肩上方 + 肘也在肩上方”；
# 但真实场景里常见“腕举高但肘点抖/遮挡/仍在肩下”，会导致 UP:0。
HAND_RAISED_REQUIRE_ELBOW_ABOVE_SHOULDER = False
HAND_RAISED_WRIST_ONLY_EXTRA_MARGIN = 35  # 当不要求肘点或肘点不可用时，可用更大的 margin 仅凭腕点判定

# 额外输出：截取“判定为举手(UP=1)”的帧为图片（最多 N 帧）
SAVE_POSE_SNAPSHOTS = True
MAX_POSE_SNAPSHOTS = 5
POSE_SNAPSHOT_DIRNAME = "pose_snapshots"


# ============================================================
# 1) YOLOv7 imports（通过 sys.path 注入）
# ============================================================
sys.path.insert(0, YOLOV7_DIR)

from models.yolo import Model  # noqa: E402
from utils.datasets import letterbox  # noqa: E402
from utils.general import non_max_suppression, scale_coords  # noqa: E402
from utils.plots import plot_one_box  # noqa: E402


# ============================================================
# 2) MMPose 0.x imports（路线B必须用这个）
# ============================================================
from mmpose.apis import init_pose_model, inference_top_down_pose_model  # noqa: E402


# ============================================================
# 3) Utils
# ============================================================
def clamp_bbox(x1, y1, x2, y2, w, h):
    x1 = max(0, min(int(x1), w - 1))
    y1 = max(0, min(int(y1), h - 1))
    x2 = max(0, min(int(x2), w - 1))
    y2 = max(0, min(int(y2), h - 1))
    if x2 <= x1:
        x2 = min(w - 1, x1 + 1)
    if y2 <= y1:
        y2 = min(h - 1, y1 + 1)
    return x1, y1, x2, y2


def estimate_clothing_color_bgr(frame_bgr, x1, y1, x2, y2):
    """
    粗粒度衣服颜色估计：
    - 取 person bbox 的中下部区域（避开头部）
    - HSV 规则分类 + 均值颜色输出
    """
    h_img, w_img = frame_bgr.shape[:2]
    x1, y1, x2, y2 = clamp_bbox(x1, y1, x2, y2, w_img, h_img)

    roi = frame_bgr[y1:y2, x1:x2]
    if roi.size == 0:
        return {"clothing_color": "unknown"}

    rh = roi.shape[0]
    y_start = int(rh * 0.35)
    y_end = int(rh * 0.90)
    roi2 = roi[y_start:y_end, :, :]
    if roi2.size == 0:
        roi2 = roi

    hsv = cv2.cvtColor(roi2, cv2.COLOR_BGR2HSV)
    H, S, V = cv2.split(hsv)

    mask = (V > 40)
    colored_mask = mask & (S > 60)

    v_mean = float(np.mean(V[mask])) if np.any(mask) else float(np.mean(V))
    s_mean = float(np.mean(S[mask])) if np.any(mask) else float(np.mean(S))

    if v_mean < 70:
        color_name = "black"
    elif v_mean > 200 and s_mean < 40:
        color_name = "white"
    elif s_mean < 45:
        color_name = "gray"
    else:
        if np.any(colored_mask):
            h_vals = H[colored_mask].astype(np.int32)
        else:
            h_vals = H[mask].astype(np.int32) if np.any(mask) else H.flatten().astype(np.int32)

        if h_vals.size == 0:
            color_name = "unknown"
        else:
            hist = np.bincount(h_vals, minlength=180)
            h_mode = int(np.argmax(hist))

            if (h_mode <= 10) or (h_mode >= 170):
                color_name = "red"
            elif 11 <= h_mode <= 25:
                color_name = "orange"
            elif 26 <= h_mode <= 34:
                color_name = "yellow"
            elif 35 <= h_mode <= 85:
                color_name = "green"
            elif 86 <= h_mode <= 130:
                color_name = "blue"
            elif 131 <= h_mode <= 169:
                color_name = "purple"
            else:
                color_name = "unknown"

    bgr_mean = np.mean(roi2.reshape(-1, 3), axis=0)
    rgb_mean = [int(bgr_mean[2]), int(bgr_mean[1]), int(bgr_mean[0])]
    hsv_mean = np.mean(hsv.reshape(-1, 3), axis=0)
    hsv_mean = [float(hsv_mean[0]), float(hsv_mean[1]), float(hsv_mean[2])]

    return {
        "clothing_color": color_name,
        "color_rgb_mean": rgb_mean,
        "color_hsv_mean": hsv_mean
    }


def load_class_names(yolov7_dir: str):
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


def load_class_names_from_weights(yolo_weights_path: str, device):
    """优先从权重本身读取 names。

    适用于自定义数据集训练的 YOLOv7 checkpoint：model.names 通常会被写入 .pt。
    """
    ckpt = torch.load(yolo_weights_path, map_location=device)
    if not isinstance(ckpt, dict) or "model" not in ckpt:
        raise RuntimeError("权重不是标准 YOLOv7 checkpoint dict，无法从中读取 model.names")

    m = ckpt["model"]
    names = getattr(m, "names", None)
    if isinstance(names, dict):
        # keys may be int/str
        return [names[i] for i in sorted(names.keys(), key=lambda x: int(x))]
    if isinstance(names, list):
        return names

    raise RuntimeError("权重中未找到可解析的 model.names")


# ============================================================
# 4) 动作规则（基于 COCO 17 点）
# ============================================================
# COCO-17 keypoints index（必须与你下载的模型输出一致：COCO body 17点）
KP = {
    "nose": 0,
    "l_sho": 5, "r_sho": 6,
    "l_elb": 7, "r_elb": 8,
    "l_wri": 9, "r_wri": 10,
    "l_hip": 11, "r_hip": 12,
}


def _get_pt(kpts, scores, idx, thr=0.3):
    if scores is None:
        return None
    if scores[idx] < thr:
        return None
    return kpts[idx]


def is_hand_raised(kpts, scores, thr=0.3, margin=10):
    """
    简单举手：任一侧 wrist_y < shoulder_y - margin 且 elbow_y < shoulder_y
    注意图像坐标：y 越小越靠上
    """
    ls = _get_pt(kpts, scores, KP["l_sho"], thr)
    le = _get_pt(kpts, scores, KP["l_elb"], thr)
    lw = _get_pt(kpts, scores, KP["l_wri"], thr)

    rs = _get_pt(kpts, scores, KP["r_sho"], thr)
    re = _get_pt(kpts, scores, KP["r_elb"], thr)
    rw = _get_pt(kpts, scores, KP["r_wri"], thr)

    def _side_up(sho, elb, wri):
        if sho is None or wri is None:
            return False
        wrist_high_enough = (wri[1] < sho[1] - margin)
        if not wrist_high_enough:
            return False

        if HAND_RAISED_REQUIRE_ELBOW_ABOVE_SHOULDER:
            # 严格：肘点必须可用且在肩上方
            return (elb is not None) and (elb[1] < sho[1])

        # 宽松：肘点不可用/不满足时，用“更高的腕点”兜底
        if elb is not None and (elb[1] < sho[1]):
            return True
        return (wri[1] < sho[1] - HAND_RAISED_WRIST_ONLY_EXTRA_MARGIN)

    left_up = _side_up(ls, le, lw)
    right_up = _side_up(rs, re, rw)
    return bool(left_up or right_up)


def is_bending(kpts, scores, thr=0.3, angle_deg=35):
    """
    简单弯腰：躯干(肩-髋)相对竖直方向的倾角 > angle_deg
    用左右肩中点、左右髋中点计算
    """
    ls = _get_pt(kpts, scores, KP["l_sho"], thr)
    rs = _get_pt(kpts, scores, KP["r_sho"], thr)
    lh = _get_pt(kpts, scores, KP["l_hip"], thr)
    rh = _get_pt(kpts, scores, KP["r_hip"], thr)
    if any(v is None for v in [ls, rs, lh, rh]):
        return False

    sh = (ls + rs) / 2.0
    hp = (lh + rh) / 2.0
    v = sh - hp

    vx, vy = float(v[0]), float(v[1])
    norm = (vx * vx + vy * vy) ** 0.5
    if norm < 1e-6:
        return False

    # 竖直向上为 (0,-1)，cos = (v·up)/|v| = (-vy)/norm
    cosang = max(-1.0, min(1.0, (-vy) / norm))
    ang = math.degrees(math.acos(cosang))
    return bool(ang > angle_deg)


# ============================================================
# 5) Main
# ============================================================
def main():
    print("当前工作目录：", os.getcwd())

    # 你的视频
    video_path = os.path.join(os.getcwd(), "videos", "Airportvideo.mp4")
    print("视频路径：", video_path)

    # ---- device ----
    device = torch.device("cpu")

    # ---- load classes ----
    # 优先从权重读取 names（自定义数据集会与 COCO 不同）
    try:
        class_names = load_class_names_from_weights(YOLO_WEIGHTS, device)
        print(f"Loaded {len(class_names)} classes from weights.")
    except Exception as e:
        print(f"[warn] load names from weights failed: {e}")
        class_names = load_class_names(YOLOV7_DIR)
        print(f"Loaded {len(class_names)} classes from YOLOv7 repo (COCO fallback).")

    # ---- load YOLOv7 ----
    print("Loading YOLOv7 model...")
    checkpoint = torch.load(YOLO_WEIGHTS, map_location=device)
    model = checkpoint["model"]
    model.to(device).eval()
    model.float()
    print("YOLOv7 loaded successfully!")

    # ---- init MMPose ----
    print("Loading MMPose model...")
    pose_model = init_pose_model(POSE_CFG, POSE_CKPT, device="cpu")
    print("MMPose loaded successfully!")

    # ---- open video ----
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"无法加载视频：{video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 30.0

    start_frame = int(START_SEC * fps)
    end_frame = int(END_SEC * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    frame_idx = start_frame

    # ---- output jsonl ----
    out_path = os.path.join(os.getcwd(), "detections_by_frame.jsonl")
    fout = open(out_path, "w", encoding="utf-8")

    # ---- output annotated video ----
    out_video = os.path.join(os.getcwd(), "Airportvideo_annotated.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(out_video, fourcc, float(fps), (w, h))

    # ---- snapshot dir ----
    snapshot_dir = os.path.join(os.getcwd(), POSE_SNAPSHOT_DIRNAME)
    if SAVE_POSE_SNAPSHOTS:
        os.makedirs(snapshot_dir, exist_ok=True)
    saved_snapshots = 0

    # ---- inference params ----
    img_size = 640
    conf_thres = 0.25
    iou_thres = 0.45

    print("Start processing...")
    while True:
        ret, frame = cap.read()
        if not ret:
            print("视频结束或无法读取帧！")
            break
        if frame_idx >= end_frame:
            break

        # 1) letterbox resize
        img = letterbox(frame, new_shape=img_size)[0]

        # 2) BGR->RGB, HWC->CHW
        img = img[:, :, ::-1].transpose(2, 0, 1)
        img = np.ascontiguousarray(img)

        # 3) numpy -> torch
        img_t = torch.from_numpy(img).to(device).float() / 255.0
        if img_t.ndimension() == 3:
            img_t = img_t.unsqueeze(0)

        # 4) YOLO inference + NMS
        with torch.no_grad():
            pred = model(img_t)[0]
            det = non_max_suppression(pred, conf_thres, iou_thres)[0]

        person_boxes = []
        det_records = []

        # 5) draw yolo bboxes + collect person boxes
        if det is not None and len(det):
            det[:, :4] = scale_coords(img_t.shape[2:], det[:, :4], frame.shape).round()

            for *xyxy, conf, cls in det:
                x1, y1, x2, y2 = [int(v.item()) for v in xyxy]
                conf_v = float(conf.item())
                cls_id = int(cls.item())
                cls_name = class_names[cls_id] if 0 <= cls_id < len(class_names) else f"id{cls_id}"

                det_record = {
                    "cls": cls_name,
                    "cls_id": cls_id,
                    "conf": conf_v,
                    "x1": x1, "y1": y1, "x2": x2, "y2": y2
                }

                # SH0129.pt: 把模型的 'staff' 当作脚本里的 person
                if cls_name == PERSON_CLASS_NAME_IN_MODEL:
                    person_boxes.append([x1, y1, x2, y2, 1.0])  # 最后一列是bbox score
                    det_record["clothing"] = estimate_clothing_color_bgr(frame, x1, y1, x2, y2)

                det_records.append(det_record)

                # 显示时仍保留模型预测类别名（例如 staff），便于核对
                label = f"{cls_name} {conf_v:.2f}"
                plot_one_box([x1, y1, x2, y2], frame, label=label, line_thickness=2)

        # 6) MMPose top-down on persons (0.x API)
        pose_actions = []
        pose_ran_this_frame = False
        frame_has_hand_up = False
        if len(person_boxes) > 0:
            person_results = [{"bbox": np.array(b, dtype=np.float32)} for b in person_boxes]

            pose_results, _ = inference_top_down_pose_model(
                pose_model,
                frame,
                person_results,
                bbox_thr=0.0,
                format="xyxy"
            )

            pose_ran_this_frame = (pose_results is not None and len(pose_results) > 0)

            for i, res in enumerate(pose_results):
                if i >= len(person_boxes):
                    break
                # res["keypoints"]: (K,3) x,y,score
                kpts3 = res["keypoints"]
                kpts = kpts3[:, :2]
                kscr = kpts3[:, 2]

                hand_up = is_hand_raised(kpts, kscr, thr=POSE_KP_THR, margin=HAND_RAISED_MARGIN)
                bend = is_bending(kpts, kscr, thr=POSE_KP_THR, angle_deg=BEND_ANGLE_DEG)

                if hand_up:
                    frame_has_hand_up = True

                pose_actions.append({
                    "hand_raised": bool(hand_up),
                    "bending": bool(bend),
                    "keypoints": kpts.tolist(),
                    "keypoint_scores": kscr.tolist()
                })

                # draw action text/boxes near bbox
                x1, y1, x2, y2 = person_boxes[i][:4]
                tags = []
                if hand_up:
                    tags.append("HAND_UP")
                if bend:
                    tags.append("BEND")

                if DEBUG_PRINT_EVERY_N_FRAMES and (frame_idx % int(DEBUG_PRINT_EVERY_N_FRAMES) == 0):
                    kscr_np = np.asarray(kscr)
                    good = int(np.sum(kscr_np >= POSE_KP_THR))
                    avg = float(np.mean(kscr_np)) if kscr_np.size else 0.0
                    mx = float(np.max(kscr_np)) if kscr_np.size else 0.0
                    print(f"frame={frame_idx} person#{i} UP={hand_up} BEND={bend} kp>={POSE_KP_THR}:{good}/{len(kscr_np)} avg={avg:.2f} max={mx:.2f}")

                if DEBUG_ALWAYS_SHOW_ACTION_STATE:
                    kscr_np = np.asarray(kscr)
                    good = int(np.sum(kscr_np >= POSE_KP_THR))
                    avg = float(np.mean(kscr_np)) if kscr_np.size else 0.0
                    txt = f"UP:{int(hand_up)} BEND:{int(bend)} KP>={POSE_KP_THR}:{good}/{len(kscr_np)} AVG:{avg:.2f}"
                    cv2.putText(
                        frame,
                        txt,
                        (int(x1), max(0, int(y1) - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (255, 255, 0),
                        2
                    )

                    if DEBUG_SHOW_HAND_RULE_DETAILS:
                        # 关键点分数可能整体不错，但“腕/肘/肩”某个点低于阈值就会导致 UP=0
                        def _score(idx):
                            if idx < 0 or idx >= len(kscr):
                                return float('nan')
                            return float(kscr[idx])

                        def _y(idx):
                            if idx < 0 or idx >= len(kpts):
                                return float('nan')
                            return float(kpts[idx][1])

                        ls_i, le_i, lw_i = KP["l_sho"], KP["l_elb"], KP["l_wri"]
                        rs_i, re_i, rw_i = KP["r_sho"], KP["r_elb"], KP["r_wri"]

                        ldy = _y(lw_i) - _y(ls_i)
                        rdy = _y(rw_i) - _y(rs_i)
                        # dy 越负，说明腕越高（更可能举手）
                        detail = (
                            f"L s/e/w:{_score(ls_i):.2f}/{_score(le_i):.2f}/{_score(lw_i):.2f} dy:{ldy:.0f}  "
                            f"R s/e/w:{_score(rs_i):.2f}/{_score(re_i):.2f}/{_score(rw_i):.2f} dy:{rdy:.0f}"
                        )
                        cv2.putText(
                            frame,
                            detail,
                            (int(x1), min(h - 5, int(y2) + 18)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.45,
                            (0, 255, 255),
                            2
                        )
                elif tags:
                    cv2.putText(
                        frame,
                        "|".join(tags),
                        (int(x1), max(0, int(y1) - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 0, 255),
                        2
                    )

                if DRAW_ACTION_BOX and tags:
                    # 再画一层“动作框”，用于区分：person 框 vs 触发动作的 person
                    cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 3)

                if DRAW_HAND_WRIST_BOX_WHEN_RAISED and hand_up:
                    # 在可见的手腕附近画小框，方便确认“举手”规则是否触发以及位置是否合理
                    def _draw_wrist_box(idx, color):
                        if idx < 0 or idx >= len(kscr):
                            return
                        if float(kscr[idx]) < POSE_KP_THR:
                            return
                        wx, wy = kpts[idx]
                        wxi, wyi = int(wx), int(wy)
                        s = 10
                        cv2.rectangle(frame, (wxi - s, wyi - s), (wxi + s, wyi + s), color, 2)

                    _draw_wrist_box(KP["l_wri"], (0, 255, 0))
                    _draw_wrist_box(KP["r_wri"], (0, 255, 0))

        # 6.5) save a few annotated snapshots (frames with hand-up)
        if (
            SAVE_POSE_SNAPSHOTS
            and pose_ran_this_frame
            and frame_has_hand_up
            and saved_snapshots < MAX_POSE_SNAPSHOTS
        ):
            t = frame_idx / fps
            out_img = os.path.join(snapshot_dir, f"frame_{int(frame_idx):06d}_t{t:.2f}.jpg")
            cv2.imwrite(out_img, frame)
            saved_snapshots += 1
            print(f"[snapshot] saved: {out_img}")

        # 7) write jsonl per frame
        time_sec = frame_idx / fps
        frame_record = {
            "frame_idx": int(frame_idx),
            "time_sec": float(time_sec),
            "detections": det_records,
            "pose_actions": pose_actions
        }
        fout.write(json.dumps(frame_record, ensure_ascii=False) + "\n")

        # 8) write annotated video
        writer.write(frame)

        # 9) show
        cv2.imshow("Video", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

        frame_idx += 1

    # cleanup
    cap.release()
    writer.release()
    cv2.destroyAllWindows()
    fout.close()

    print("Saved JSONL to:", out_path)
    print("Saved annotated video to:", out_video)


if __name__ == "__main__":
    main()
