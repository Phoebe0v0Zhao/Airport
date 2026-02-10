import os
import sys
import json
try:
    import yaml  # type: ignore
except ModuleNotFoundError:
    yaml = None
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
# 0) TODO: 配置路径
# ============================================================

# TODO(1):  YOLOv7 仓库路径（根目录里必须有 models/ utils/）
YOLOV7_DIR = r"E:/YOLO/yolov7"

# TODO(2):  YOLOv7 权重路径
YOLO_WEIGHTS = r"E:\Airport\SH0129.pt"

# TODO(2.1): 这个权重文件里“相当于 person 的类别名”
# 说明：SH0129.pt 的 names 中没有 'person'，对应的是 'staff'。
PERSON_CLASS_NAME_IN_MODEL = "staff"

# TODO(3)(4):  MMPose 0.x 模型 cfg/ckpt（必须是 COCO body 17点 的 topdown 模型）
# 应当用：
#   mim search mmpose topdown_heatmap_res50_coco --remote
#   mim download mmpose --config topdown_heatmap_res50_coco_256x192 --dest E:\Airport\mmpose_models
# 然后把这里改成下载出来的真实路径
POSE_CFG = r"E:/Airport/mmpose_models/topdown_heatmap_res50_coco_256x192.py"
POSE_CKPT = r"E:/Airport/mmpose_models/res50_coco_256x192-ec54d7f3_20200709.pth"

# 处理视频的时间窗（秒）
START_SEC = 200#160#200
END_SEC = 215#170#220

# ============================================================
# 0.02) 性能相关开关（提速优先改这里）
# ============================================================
# TrackVelocity 主要任务是：车辆速度 + 指挥员(颜色)标注。
# 姿态(MMPose)非常耗时，如不需要动作判定，建议关闭。
ENABLE_POSE = False

# 自动优先使用 GPU（如可用），并在 CUDA 上使用 FP16（更快）
AUTO_USE_CUDA = True
USE_FP16_ON_CUDA = True

# YOLO 输入尺寸：越小越快但精度可能下降（640/512/416）
YOLO_IMG_SIZE = 640

# ============================================================
# 0.05) 显示开关
# ============================================================
# True：显示所有检测目标（和现在一样）
# False：只显示车辆 + 橘色衣服的人
DEBUG_SHOW_ALL_DETECTIONS = False
# 额外调试：即使不显示所有目标，也显示“飞机参考框”（用于倒车判定核对）
DEBUG_DRAW_AIRCRAFT_BOX = True
# 注意：SH0129.pt 是自定义数据集，车辆类别名不是 COCO 的 'car/bus'，而是大量 '*_car' / '*truck*' 等。
# 这里保留 COCO 基础集合，同时开启“关键字”识别，避免出现“检测到了但完全不画框”的情况。
VEHICLE_CLASSES = {"car", "truck", "bus", "motorcycle", "bicycle"}
VEHICLE_NAME_KEYWORDS = (
    "car",
    "truck",
    "van",
    "bus",
    "tractor",
    "forklift",
    "trailer",
    "uld",
)
ORANGE_CLOTHING_NAMES = {"orange", "yellow"}

# 指挥员(橘色制服)颜色判定：用 HSV 范围像素占比做鲁棒判断
COMMANDAR_ENABLE_RATIO_RULE = True
COMMANDAR_MIN_VALID_PIXELS = 80
COMMANDAR_S_MIN = 35
COMMANDAR_V_MIN = 50

# Commandar 定义（按你最新要求）：橘色衣服(多为裤子) + 荧光反光背心/工装背心
# 用 person bbox 的上下半区分别判定：
# - 下半区：橘/红(裤子)像素占比
# - 上半区：高可视黄绿(背心)像素占比 +（可选）反光条(高亮低饱和)像素占比
COMMANDAR_REQUIRE_PANTS_AND_VEST = True

# ROI 子区域（方案B）：只在 bbox 中间区域取色，降低背景/路面污染
COMMANDAR_X_INSET_RATIO = 0.20          # 左右各裁掉 20%
COMMANDAR_VEST_Y_RANGE = (0.10, 0.55)   # 上半身背心区域（相对 roi2 高度）
COMMANDAR_PANTS_Y_RANGE = (0.62, 0.92)  # 下半身裤子区域（相对 roi2 高度）
COMMANDAR_MIN_REGION_PIXELS = 60        # 子区域有效像素太少时不判

# 距离判据：只有靠近车辆(车/卡车/公交等)的才标记为指挥员
COMMANDAR_ENABLE_DISTANCE_RULE = True
COMMANDAR_MAX_DIST_SHORTSIDE_RATIO = 0.35   # 距离阈值 = min(w,h) * ratio
COMMANDAR_DISTANCE_STRICT_NO_VEHICLE = True # 画面里没检测到车辆时，默认不标指挥员

# 倒车提示里，“倒车车辆-指挥员”配对距离阈值（可比上面更宽松一些）
REV_COMMANDAR_MAX_DIST_SHORTSIDE_RATIO = 0.55

# 下半区（裤子）橘/红：H 0~30 或 170~179（红色回环）
COMMANDAR_PANTS_H_ORANGE = (0, 30)
COMMANDAR_PANTS_H_RED_WRAP = (170, 179)
COMMANDAR_PANTS_MIN_RATIO = 0.06

# 上半区（背心）黄绿：H 30~95（覆盖黄绿荧光背心常见范围）
COMMANDAR_VEST_H_HIVIS = (30, 95)
COMMANDAR_VEST_MIN_RATIO = 0.06

# 反光条：高亮(V高)且低饱和(S低)
COMMANDAR_REFLECT_V_MIN = 200
COMMANDAR_REFLECT_S_MAX = 60
COMMANDAR_REFLECT_MIN_RATIO = 0.01
COMMANDAR_REQUIRE_REFLECTIVE_STRIP = False

# ============================================================
# 0.1) 动作可视化/调试开关
# ============================================================
# 说明：当前逻辑里“动作”不是一个独立检测框模型，而是基于关键点规则推断。
# 若 hand_raised/bending 都为 False，就只会画 person 框（不会出现动作标注）。
DRAW_ACTION_BOX = True                   # 触发动作时，给 person 再画一层“动作框”
DRAW_HAND_WRIST_BOX_WHEN_RAISED = True   # 触发举手时，在手腕附近画小框
DEBUG_ALWAYS_SHOW_ACTION_STATE = False    # 即使没有动作，也显示 UP/BEND 与关键点统计
DEBUG_SHOW_HAND_RULE_DETAILS = False     # 额外显示左右手(肩/肘/腕)分数与腕-肩高度差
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
# 本脚本用于速度标注：默认不再输出“举手判定 snapshots”
SAVE_POSE_SNAPSHOTS = False
MAX_POSE_SNAPSHOTS = 5
POSE_SNAPSHOT_DIRNAME = "pose_snapshots"

# ============================================================
# 0.2) 车辆(truck)速度估计与标注
# ============================================================
ENABLE_TRUCK_SPEED = True
# 速度/倒车跟踪目标类别：SH0129.pt 的车辆命名以 '*_car' 为主，也包含 '*truck*'
# 默认用关键字匹配（car/truck/van/bus/...），可按需收窄为精确集合。
TRUCK_CLASS_NAME = "truck"  # 保留旧变量名，避免影响其它说明文字
SPEED_TARGET_CLASS_NAMES = set()  # 若非空，仅跟踪这些精确类名
SPEED_TARGET_NAME_KEYWORDS = (
    "truck",
    "car",
    "van",
    "bus",
    "tractor",
    "forklift",
    "trailer",
)
TRUCK_MATCH_IOU_THR = 0.30          # 追踪匹配阈值（越大越严格）
TRUCK_MAX_AGE_FRAMES = 30           # 多少帧没匹配就丢弃 track
SPEED_SMOOTH_ALPHA = 0.6            # 速度指数平滑系数（0~1），越大越跟随当前
METERS_PER_PIXEL = None             # 如已知比例（米/像素）可填数值，否则显示 px/s
DRAW_TRUCK_SPEED = True
DRAW_TRUCK_TRACK_ID = True

# ============================================================
# 0.3) 倒车(远离飞机)判定
# ============================================================
# 经验规则：若 truck 与飞机的距离持续增大，则认为在倒车。
# 飞机位置优先用 YOLO 检测到的 "airplane" 框中心（COCO 类）。
ENABLE_TRUCK_REVERSE_DETECT = True
# 飞机参考类别：SH0129.pt 常见 'aeroplane' + 'airplane_head'。
# 倒车判定依赖“飞机中心点”，所以这里尽量把飞机相关部件也纳入参考集合。
AIRCRAFT_CLASS_NAME = "aeroplane"
AIRCRAFT_CLASS_NAMES = {"aeroplane", "airplane", "airplane_head"}
AIRCRAFT_MAX_MISSING_FRAMES = 60         # 飞机检测丢失后，最多沿用上一次中心的帧数
REVERSE_MIN_SPEED_PX_S = 5.0             # truck 移动太慢时不判定（防抖）
REVERSE_MIN_AWAY_RATE_PX_S = 2.0         # 距离增大速度阈值（像素/秒）
REVERSE_CONSEC_FRAMES = 3                # 连续满足多少帧才判定为倒车
REVERSE_RATE_SMOOTH_ALPHA = 0.6          # 远离速率 EMA 平滑

# 当“车辆倒车 + 指挥员就位”时，在画面上提示一句话
# 注意：cv2.putText 默认字体不支持中文，这里用英文提示（可按需换 PIL 绘制中文）
ENABLE_REV_COMMAND_OVERLAY = True
REV_COMMAND_OVERLAY_TEXT = "REVERSING: COMMANDAR READY"
REV_COMMAND_OVERLAY_COLOR = (0, 0, 255)


# ============================================================
# 1) YOLOv7 imports（通过 sys.path 注入）
# ============================================================
sys.path.insert(0, YOLOV7_DIR)

from models.yolo import Model  # noqa: E402
from utils.datasets import letterbox  # noqa: E402
from utils.general import non_max_suppression, scale_coords  # noqa: E402
from utils.plots import plot_one_box  # noqa: E402


# ============================================================
# 2) MMPose 0.x imports
# ============================================================
if ENABLE_POSE:
    from mmpose.apis import init_pose_model, inference_top_down_pose_model  # noqa: E402
else:
    init_pose_model = None
    inference_top_down_pose_model = None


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


def _hue_in_range(h, lo, hi):
    """Return mask for hue in [lo, hi] for OpenCV H (0..179). Supports wraparound if lo>hi."""
    if lo <= hi:
        return (h >= lo) & (h <= hi)
    return (h >= lo) | (h <= hi)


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
    # 颜色统计主 ROI：尽量覆盖上衣+裤子，但避开极端边缘
    y_start = int(rh * 0.15)
    y_end = int(rh * 0.92)
    roi2 = roi[y_start:y_end, :, :]
    if roi2.size == 0:
        roi2 = roi

    hsv = cv2.cvtColor(roi2, cv2.COLOR_BGR2HSV)
    H, S, V = cv2.split(hsv)

    mask = (V > 40)
    colored_mask = mask & (S > 60)

    # ratio-based Commandar detection (pants orange/red + vest hi-vis yellow/green)
    pants_ratio = 0.0
    vest_ratio = 0.0
    reflect_ratio = 0.0
    is_commandar_color = False
    if COMMANDAR_ENABLE_RATIO_RULE:
        valid = (V >= COMMANDAR_V_MIN) & (S >= COMMANDAR_S_MIN)
        valid_cnt = int(np.sum(valid))
        if valid_cnt >= COMMANDAR_MIN_VALID_PIXELS:
            h = H.astype(np.int32)

            # Scheme B: use tighter sub-regions to reduce background contamination
            hh, ww = h.shape[:2]
            xin = float(COMMANDAR_X_INSET_RATIO)
            x_start = int(max(0, min(ww - 1, round(ww * xin))))
            x_end = int(max(x_start + 1, min(ww, round(ww * (1.0 - xin)))))

            vy0, vy1 = COMMANDAR_VEST_Y_RANGE
            py0, py1 = COMMANDAR_PANTS_Y_RANGE
            vest_y0 = int(max(0, min(hh - 1, round(hh * float(vy0)))))
            vest_y1 = int(max(vest_y0 + 1, min(hh, round(hh * float(vy1)))))
            pants_y0 = int(max(0, min(hh - 1, round(hh * float(py0)))))
            pants_y1 = int(max(pants_y0 + 1, min(hh, round(hh * float(py1)))))

            valid_upper = valid[vest_y0:vest_y1, x_start:x_end]
            valid_lower = valid[pants_y0:pants_y1, x_start:x_end]

            h_upper = h[vest_y0:vest_y1, x_start:x_end]
            h_lower = h[pants_y0:pants_y1, x_start:x_end]

            # If regions are too small, avoid unstable ratio triggers
            if int(np.sum(valid_upper)) < COMMANDAR_MIN_REGION_PIXELS or int(np.sum(valid_lower)) < COMMANDAR_MIN_REGION_PIXELS:
                valid_upper = None
                valid_lower = None

            if valid_upper is not None and valid_lower is not None:
                # pants: orange/red in lower region
                p_lo, p_hi = COMMANDAR_PANTS_H_ORANGE
                r_lo, r_hi = COMMANDAR_PANTS_H_RED_WRAP
                pants_mask = _hue_in_range(h_lower, p_lo, p_hi) | _hue_in_range(h_lower, r_lo, r_hi)
                pants_cnt = int(np.sum(valid_lower))
                if pants_cnt > 0:
                    pants_ratio = float(np.sum(valid_lower & pants_mask) / pants_cnt)

                # vest: hi-vis yellow/green in upper region
                v_lo, v_hi = COMMANDAR_VEST_H_HIVIS
                vest_mask = _hue_in_range(h_upper, v_lo, v_hi)
                vest_cnt = int(np.sum(valid_upper))
                if vest_cnt > 0:
                    vest_ratio = float(np.sum(valid_upper & vest_mask) / vest_cnt)

                # reflective stripe: bright + low saturation in vest region
                V_u = V[vest_y0:vest_y1, x_start:x_end]
                S_u = S[vest_y0:vest_y1, x_start:x_end]
                bright = (V_u >= COMMANDAR_REFLECT_V_MIN) & (S_u <= COMMANDAR_REFLECT_S_MAX)
                if vest_cnt > 0:
                    reflect_ratio = float(np.sum(bright) / vest_cnt)

                if COMMANDAR_REQUIRE_PANTS_AND_VEST:
                    is_commandar_color = (pants_ratio >= COMMANDAR_PANTS_MIN_RATIO) and (vest_ratio >= COMMANDAR_VEST_MIN_RATIO)
                else:
                    is_commandar_color = (pants_ratio >= COMMANDAR_PANTS_MIN_RATIO) or (vest_ratio >= COMMANDAR_VEST_MIN_RATIO)

                if COMMANDAR_REQUIRE_REFLECTIVE_STRIP:
                    is_commandar_color = is_commandar_color and (reflect_ratio >= COMMANDAR_REFLECT_MIN_RATIO)

    # coarse color fallback stats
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
        "color_hsv_mean": hsv_mean,
        "pants_ratio": float(pants_ratio),
        "vest_ratio": float(vest_ratio),
        "reflect_ratio": float(reflect_ratio),
        "is_commandar_color": bool(is_commandar_color),
        "is_commandar": bool(is_commandar_color),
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


def load_class_names_from_weights(yolo_weights_path: str, device):
    """优先从权重本身读取 names（适用于自定义数据集训练的 YOLOv7 checkpoint）。"""
    ckpt = torch.load(yolo_weights_path, map_location=device)
    if not isinstance(ckpt, dict) or "model" not in ckpt:
        raise RuntimeError("权重不是标准 YOLOv7 checkpoint dict，无法从中读取 model.names")

    m = ckpt["model"]
    names = getattr(m, "names", None)
    if isinstance(names, dict):
        # keys may be int or str
        return [names[i] for i in sorted(names.keys(), key=lambda x: int(x))]
    if isinstance(names, list):
        return names
    raise RuntimeError("权重中未找到可解析的 model.names")


def is_person_label(cls_name: str) -> bool:
    # 兼容 COCO(person) 与 SH0129(staff)
    return cls_name == PERSON_CLASS_NAME_IN_MODEL or cls_name == "person"


def is_vehicle_label(cls_name: str) -> bool:
    if not isinstance(cls_name, str):
        return False
    if cls_name in VEHICLE_CLASSES:
        return True
    s = cls_name.lower()
    return any(k in s for k in VEHICLE_NAME_KEYWORDS)


def is_truck_label(cls_name: str) -> bool:
    # 兼容旧调用：等价于“是否为速度/倒车跟踪目标”
    return is_speed_target_label(cls_name)


def is_speed_target_label(cls_name: str) -> bool:
    if not isinstance(cls_name, str):
        return False
    if is_aircraft_label(cls_name):
        return False
    if SPEED_TARGET_CLASS_NAMES:
        return cls_name in SPEED_TARGET_CLASS_NAMES
    s = cls_name.lower()
    return any(k in s for k in SPEED_TARGET_NAME_KEYWORDS)


def is_aircraft_label(cls_name: str) -> bool:
    if not isinstance(cls_name, str):
        return False
    return cls_name in AIRCRAFT_CLASS_NAMES


def bbox_iou_xyxy(a, b):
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


def bbox_center_xyxy(b):
    x1, y1, x2, y2 = b
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


# ============================================================
# 4) 动作规则（基于 COCO 17 点）
# ============================================================
# COCO-17 keypoints index（必须与下载的模型输出一致：COCO body 17点）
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
    video_path = os.path.join(os.getcwd(), "videos", "Airportvideo2.mp4")
    print("视频路径：", video_path)

    # ---- device ----
    if AUTO_USE_CUDA and torch.cuda.is_available():
        device = torch.device("cuda:0")
        torch.backends.cudnn.benchmark = True
    else:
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
    if device.type == "cuda" and USE_FP16_ON_CUDA:
        model.half()
    else:
        model.float()
    print("YOLOv7 loaded successfully!")

    # ---- init MMPose (optional) ----
    pose_model = None
    if ENABLE_POSE:
        print("Loading MMPose model...")
        pose_model = init_pose_model(POSE_CFG, POSE_CKPT, device=str(device))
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

    # ---- truck tracking state ----
    # track_id -> {bbox, center, last_frame, age, speed_px_s}
    truck_tracks = {}
    next_truck_track_id = 1

    # ---- aircraft reference (for reverse detection) ----
    last_aircraft_center = None  # (x,y) in pixels
    last_aircraft_seen_frame = -10**9

    # ---- snapshot dir ----
    snapshot_dir = os.path.join(os.getcwd(), POSE_SNAPSHOT_DIRNAME)
    if SAVE_POSE_SNAPSHOTS:
        os.makedirs(snapshot_dir, exist_ok=True)
    saved_snapshots = 0

    # ---- inference params ----
    img_size = int(YOLO_IMG_SIZE)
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
        img_t = torch.from_numpy(img).to(device)
        if device.type == "cuda" and USE_FP16_ON_CUDA:
            img_t = img_t.half() / 255.0
        else:
            img_t = img_t.float() / 255.0
        if img_t.ndimension() == 3:
            img_t = img_t.unsqueeze(0)

        # 4) YOLO inference + NMS
        with torch.no_grad():
            pred = model(img_t)[0]
            det = non_max_suppression(pred, conf_thres, iou_thres)[0]

        person_boxes = []
        truck_dets = []  # [{"bbox":[x1,y1,x2,y2], "record_idx":int}]
        det_records = []
        draw_items = []  # [{bbox, cls_name, conf, det_record}]

        # 5) collect yolo detections (defer drawing until Commandar distance rule applied)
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

                if is_person_label(cls_name):
                    person_boxes.append([x1, y1, x2, y2, 1.0])  # 最后一列是bbox score
                    det_record["clothing"] = estimate_clothing_color_bgr(frame, x1, y1, x2, y2)

                det_records.append(det_record)

                if ENABLE_TRUCK_SPEED and is_speed_target_label(cls_name):
                    truck_dets.append({
                        "bbox": [x1, y1, x2, y2],
                        "record_idx": len(det_records) - 1,
                    })

                draw_items.append({
                    "bbox": [x1, y1, x2, y2],
                    "cls_name": cls_name,
                    "conf": conf_v,
                    "det_record": det_record,
                })

        # 5.1) apply Commandar distance rule (needs vehicle locations in the same frame)
        if COMMANDAR_ENABLE_DISTANCE_RULE and len(draw_items) > 0:
            vehicle_centers = []
            for it in draw_items:
                if is_vehicle_label(it["cls_name"]):
                    vehicle_centers.append(bbox_center_xyxy(it["bbox"]))

            thr_px = float(min(w, h) * float(COMMANDAR_MAX_DIST_SHORTSIDE_RATIO))

            for it in draw_items:
                if not is_person_label(it["cls_name"]):
                    continue
                rec = it["det_record"]
                clothing = rec.get("clothing", {}) if isinstance(rec.get("clothing", {}), dict) else {}

                # only consider candidates that match color-based definition
                is_color = bool(clothing.get("is_commandar_color", False))
                if not is_color:
                    clothing["is_commandar"] = False
                    rec["clothing"] = clothing
                    continue

                if len(vehicle_centers) == 0:
                    is_cmd = (not COMMANDAR_DISTANCE_STRICT_NO_VEHICLE)
                    clothing["dist_to_vehicle_px"] = None
                    clothing["dist_thr_px"] = float(thr_px)
                    clothing["is_commandar"] = bool(is_cmd)
                    rec["clothing"] = clothing
                    if is_cmd:
                        rec["alias"] = "Commandar"
                    continue

                cx, cy = bbox_center_xyxy(it["bbox"])
                best = None
                for vx, vy in vehicle_centers:
                    d = ((cx - vx) ** 2 + (cy - vy) ** 2) ** 0.5
                    if best is None or d < best:
                        best = d
                dist_px = float(best) if best is not None else None
                is_cmd = (dist_px is not None) and (dist_px <= thr_px)
                clothing["dist_to_vehicle_px"] = dist_px
                clothing["dist_thr_px"] = float(thr_px)
                clothing["is_commandar"] = bool(is_cmd)
                rec["clothing"] = clothing
                if is_cmd:
                    rec["alias"] = "Commandar"
                else:
                    rec.pop("alias", None)

        # 5.2) draw bboxes after Commandar finalization
        for it in draw_items:
            bbox = it["bbox"]
            cls_name = it["cls_name"]
            conf_v = float(it["conf"])
            rec = it["det_record"]

            draw_this = DEBUG_SHOW_ALL_DETECTIONS
            if not DEBUG_SHOW_ALL_DETECTIONS:
                if is_vehicle_label(cls_name):
                    draw_this = True
                elif is_person_label(cls_name):
                    clothing = rec.get("clothing", {}) if isinstance(rec.get("clothing", {}), dict) else {}
                    draw_this = bool(clothing.get("is_commandar", False))
                elif DEBUG_DRAW_AIRCRAFT_BOX and is_aircraft_label(cls_name):
                    draw_this = True

            if not draw_this:
                continue

            display_name = cls_name
            if is_person_label(cls_name):
                clothing = rec.get("clothing", {}) if isinstance(rec.get("clothing", {}), dict) else {}
                if bool(clothing.get("is_commandar", False)):
                    display_name = "Commandar"

            if DEBUG_DRAW_AIRCRAFT_BOX and is_aircraft_label(cls_name):
                display_name = "Aircraft"

            label = f"{display_name} {conf_v:.2f}"
            plot_one_box(bbox, frame, label=label, line_thickness=2)

        # 5.3) estimate aircraft center for this frame (used by truck reverse detection)
        aircraft_center = None
        if ENABLE_TRUCK_REVERSE_DETECT and len(draw_items) > 0:
            best = None  # (area, conf, center)
            for it in draw_items:
                if not is_aircraft_label(it["cls_name"]):
                    continue
                x1, y1, x2, y2 = it["bbox"]
                area = float(max(0, x2 - x1) * max(0, y2 - y1))
                conf_v = float(it["conf"])
                c = bbox_center_xyxy(it["bbox"])
                if best is None or area > best[0]:
                    best = (area, conf_v, c)

            if best is not None:
                aircraft_center = best[2]
                last_aircraft_center = aircraft_center
                last_aircraft_seen_frame = int(frame_idx)
            else:
                # allow short gap: reuse last known aircraft center
                if (int(frame_idx) - int(last_aircraft_seen_frame)) <= int(AIRCRAFT_MAX_MISSING_FRAMES):
                    aircraft_center = last_aircraft_center

        # 5.5) truck speed tracking + overlay
        if ENABLE_TRUCK_SPEED and len(truck_dets) > 0:
            # mark all tracks as older; will reset on match
            for tid in list(truck_tracks.keys()):
                truck_tracks[tid]["age"] = int(truck_tracks[tid].get("age", 0)) + 1

            unmatched_det_indices = set(range(len(truck_dets)))

            # greedy matching by IoU
            for tid, tinfo in list(truck_tracks.items()):
                best_j = None
                best_iou = 0.0
                for j in unmatched_det_indices:
                    iou = bbox_iou_xyxy(tinfo["bbox"], truck_dets[j]["bbox"])
                    if iou > best_iou:
                        best_iou = iou
                        best_j = j

                if best_j is None or best_iou < TRUCK_MATCH_IOU_THR:
                    continue

                # match
                det_bbox = truck_dets[best_j]["bbox"]
                cx, cy = bbox_center_xyxy(det_bbox)
                last_frame = int(tinfo.get("last_frame", frame_idx))
                dt = (frame_idx - last_frame) / float(fps) if fps > 0 else 0.0
                speed_px_s = float(tinfo.get("speed_px_s", 0.0))
                if dt > 1e-6:
                    pcx, pcy = tinfo["center"]
                    dist = ((cx - pcx) ** 2 + (cy - pcy) ** 2) ** 0.5
                    inst_speed = float(dist / dt)
                    speed_px_s = SPEED_SMOOTH_ALPHA * inst_speed + (1.0 - SPEED_SMOOTH_ALPHA) * speed_px_s

                # reverse detect: distance to aircraft increasing
                aircraft_dist_px = tinfo.get("aircraft_dist_px", None)
                away_rate_px_s = float(tinfo.get("away_rate_px_s", 0.0))
                away_streak = int(tinfo.get("away_streak", 0))
                reversing = bool(tinfo.get("reversing", False))
                if ENABLE_TRUCK_REVERSE_DETECT and (aircraft_center is not None) and dt > 1e-6:
                    ax, ay = aircraft_center
                    new_aircraft_dist_px = float(((cx - ax) ** 2 + (cy - ay) ** 2) ** 0.5)
                    if aircraft_dist_px is not None:
                        inst_away_rate = float((new_aircraft_dist_px - float(aircraft_dist_px)) / dt)
                        away_rate_px_s = REVERSE_RATE_SMOOTH_ALPHA * inst_away_rate + (1.0 - REVERSE_RATE_SMOOTH_ALPHA) * away_rate_px_s
                    aircraft_dist_px = new_aircraft_dist_px

                    if (speed_px_s >= REVERSE_MIN_SPEED_PX_S) and (away_rate_px_s >= REVERSE_MIN_AWAY_RATE_PX_S):
                        away_streak += 1
                    else:
                        away_streak = 0

                    reversing = (away_streak >= int(REVERSE_CONSEC_FRAMES))
                else:
                    # no aircraft reference -> do not assert reversing
                    away_streak = 0
                    reversing = False

                tinfo.update({
                    "bbox": det_bbox,
                    "center": (cx, cy),
                    "last_frame": int(frame_idx),
                    "age": 0,
                    "speed_px_s": speed_px_s,
                    "aircraft_dist_px": aircraft_dist_px,
                    "away_rate_px_s": away_rate_px_s,
                    "away_streak": away_streak,
                    "reversing": reversing,
                })
                unmatched_det_indices.remove(best_j)

                # write to record + draw
                rec = det_records[truck_dets[best_j]["record_idx"]]
                rec["track_id"] = int(tid)
                rec["speed_px_s"] = float(speed_px_s)
                rec["reversing"] = bool(reversing)
                if aircraft_center is not None and aircraft_dist_px is not None:
                    rec["dist_to_aircraft_px"] = float(aircraft_dist_px)
                    rec["away_rate_px_s"] = float(away_rate_px_s)
                if METERS_PER_PIXEL is not None:
                    speed_m_s = float(speed_px_s * float(METERS_PER_PIXEL))
                    rec["speed_kmh"] = float(speed_m_s * 3.6)

                if DRAW_TRUCK_SPEED:
                    x1, y1, x2, y2 = det_bbox
                    if METERS_PER_PIXEL is not None:
                        sp_kmh = float(speed_px_s * float(METERS_PER_PIXEL) * 3.6)
                        sp_txt = f"{sp_kmh:.1f} km/h"
                    else:
                        sp_txt = f"{speed_px_s:.1f} px/s"
                    if DRAW_TRUCK_TRACK_ID:
                        sp_txt = f"ID{tid} {sp_txt}"

                    if ENABLE_TRUCK_REVERSE_DETECT and reversing:
                        sp_txt = f"{sp_txt} REV"

                        # 让倒车目标更醒目：加粗红框
                        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 4)

                    cv2.putText(
                        frame,
                        sp_txt,
                        (int(x1), min(h - 5, int(y2) + 18)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 0, 255),
                        2,
                    )

            # create new tracks for unmatched detections
            for j in unmatched_det_indices:
                det_bbox = truck_dets[j]["bbox"]
                cx, cy = bbox_center_xyxy(det_bbox)
                tid = next_truck_track_id
                next_truck_track_id += 1
                truck_tracks[tid] = {
                    "bbox": det_bbox,
                    "center": (cx, cy),
                    "last_frame": int(frame_idx),
                    "age": 0,
                    "speed_px_s": 0.0,
                    "aircraft_dist_px": (float(((cx - aircraft_center[0]) ** 2 + (cy - aircraft_center[1]) ** 2) ** 0.5) if (ENABLE_TRUCK_REVERSE_DETECT and (aircraft_center is not None)) else None),
                    "away_rate_px_s": 0.0,
                    "away_streak": 0,
                    "reversing": False,
                }

                rec = det_records[truck_dets[j]["record_idx"]]
                rec["track_id"] = int(tid)
                rec["speed_px_s"] = 0.0
                rec["reversing"] = False

                if DRAW_TRUCK_SPEED:
                    x1, y1, x2, y2 = det_bbox
                    sp_txt = f"ID{tid} 0.0 px/s" if DRAW_TRUCK_TRACK_ID else "0.0 px/s"
                    cv2.putText(
                        frame,
                        sp_txt,
                        (int(x1), min(h - 5, int(y2) + 18)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 0, 255),
                        2,
                    )

            # prune old tracks
            for tid in list(truck_tracks.keys()):
                if int(truck_tracks[tid].get("age", 0)) > TRUCK_MAX_AGE_FRAMES:
                    del truck_tracks[tid]

        # 5.6) overlay: per-truck (reversing truck + its nearby Commandar)
        # 必须是“该倒车车”配套的指挥员（靠近该车）才提示。
        if ENABLE_REV_COMMAND_OVERLAY:
            commandar_centers = []
            for it in draw_items:
                if not is_person_label(it["cls_name"]):
                    continue
                rec = it["det_record"]
                clothing = rec.get("clothing", {}) if isinstance(rec.get("clothing", {}), dict) else {}
                if bool(clothing.get("is_commandar", False)):
                    commandar_centers.append(bbox_center_xyxy(it["bbox"]))

            if len(commandar_centers) > 0:
                pair_thr_px = float(min(w, h) * float(REV_COMMANDAR_MAX_DIST_SHORTSIDE_RATIO))

                for r in det_records:
                    if not is_speed_target_label(str(r.get("cls", ""))):
                        continue
                    if not bool(r.get("reversing", False)):
                        continue

                    tb = [int(r.get("x1", 0)), int(r.get("y1", 0)), int(r.get("x2", 0)), int(r.get("y2", 0))]
                    tcx, tcy = bbox_center_xyxy(tb)

                    best_d = None
                    for ccx, ccy in commandar_centers:
                        d = ((tcx - ccx) ** 2 + (tcy - ccy) ** 2) ** 0.5
                        if best_d is None or d < best_d:
                            best_d = d

                    if best_d is None or float(best_d) > pair_thr_px:
                        continue

                    # draw label above this truck bbox
                    x1, y1, x2, y2 = tb
                    text = str(REV_COMMAND_OVERLAY_TEXT)
                    font = cv2.FONT_HERSHEY_SIMPLEX
                    font_scale = 0.75
                    thickness = 2
                    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)

                    tx = int(max(2, min(w - tw - 2, x1)))
                    ty = int(max(th + 4, y1 - 8))
                    # background box
                    cv2.rectangle(
                        frame,
                        (tx - 6, ty - th - 6),
                        (tx + tw + 6, ty + baseline + 4),
                        (0, 0, 0),
                        -1,
                    )
                    cv2.putText(
                        frame,
                        text,
                        (tx, ty),
                        font,
                        font_scale,
                        REV_COMMAND_OVERLAY_COLOR,
                        thickness,
                    )

        # 6) MMPose top-down on persons (optional)
        pose_actions = []
        pose_ran_this_frame = False
        frame_has_hand_up = False
        if ENABLE_POSE and (pose_model is not None) and len(person_boxes) > 0:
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
