import json
import os
import sys
import threading
import time
import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageDraw, ImageFont
from torchvision import models, transforms
from ultralytics import YOLO

# 確保 Windows 終端機輸出 UTF-8 不會因符號報錯
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# ================= 模型與效能加速參數 =================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHAIR_MODEL_PATH = os.path.join(BASE_DIR, "yolo11s.pt")
POSE_MODEL_PATH = os.path.join(BASE_DIR, "yolo11s-pose.pt")
FALL_WEIGHTS_PATH = os.path.join(BASE_DIR, "pose_cog_fall_classifier.pth")

PERSON_CONF = 0.40          # YOLO11-Pose 人員偵測門檻
CHAIR_CONF = 0.28           # 椅子偵測門檻
TRACK_IOU = 0.50

# 【流暢度加速關鍵設定】
YOLO_IMGSZ = 416            # 推論解析度從預設 640 降至 416（近距離Webcam精準度幾乎不變，速度提升約2倍）
CHAIR_DETECT_INTERVAL = 15  # 椅子不會一直移動，每 15 幀才偵測一次椅子（省下大量算力）
FALL_INFER_INTERVAL = 2     # 跌倒分類模型每 2 幀更新一次（骨架每幀畫保持絲滑，分類隔幀算省一半負擔）

# ================= 餐廳找位與防誤判微調參數 =================
SEATS_FILE = os.path.join(BASE_DIR, "seats.json")
SEAT_PAD_RATIO = 0.18       # 椅框外擴比例
AWAY_GRACE_SEC = 10.0       # 離開幾秒內算「短暫離開/取餐中」

# ================= 情境式省電冷氣溫控參數 =================
EMPTY_TEMP = 29.0           # 0 人（無人待機省電模式）
ONE_PERSON_TEMP = 28.0      # 1 人（單人省電模式：28 度）
TWO_PLUS_TEMP = 26.0        # 2 人及以上（多人舒適模式：26 度）
BASE_TEMP = EMPTY_TEMP
TEMP_COOLDOWN_SEC = 2.0

# ================= 骨架跌倒與防誤報警示參數 =================
FALL_PROB_THRES = 0.52           # PoseCoGFallNet 判定跌倒機率門檻（調回 0.52 避免日常動作誤報）
FRONT_FALL_PROB_THRES = 0.35     # 正面往前倒時的輔助門檻（提高門檻避免低頭滑手機誤判）
FALL_CONFIRM_FRAMES = 5          # 必須「連續 5 幀」都判定為跌倒才觸發警報（過濾單幀骨架抖動）
FALL_ALERT_COOLDOWN = 4.0        # 終端機與蜂鳴器通報冷卻秒數

panel_state = {
    "mode": "AUTO",
    "target_temp": BASE_TEMP,
    "current_temp": 28.5,
    "last_auto_update": 0.0,
}

BTN_MODE = (20, 235, 175, 280)
BTN_TEMP_DOWN = (190, 235, 270, 280)
BTN_TEMP_UP = (285, 235, 365, 280)

# ================= 骨架連線與重心權重 =================
SKELETON_EDGES = [
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
]

KP_COG_WEIGHTS = {
    0: 0.06, 1: 0.01, 2: 0.01, 3: 0.01, 4: 0.01,
    5: 0.125, 6: 0.125,
    7: 0.03, 8: 0.03, 9: 0.02, 10: 0.02,
    11: 0.175, 12: 0.175,
    13: 0.06, 14: 0.06,
    15: 0.04, 16: 0.04,
}

POSE_FEATURE_DIM = 17 * 3 + 9  # 60 維


# ================= 高效能批次繁體中文繪字（每幀只轉換一次 PIL） =================
def find_cjk_font():
    win_dir = os.environ.get("WINDIR", "C:/Windows")
    candidates = [
        os.path.join(win_dir, "Fonts", "msjhbd.ttc"),
        os.path.join(win_dir, "Fonts", "msjh.ttc"),
        os.path.join(win_dir, "Fonts", "mingliu.ttc"),
        "/System/Library/Fonts/PingFang.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return None


CJK_FONT_PATH = find_cjk_font()
_FONT_CACHE = {}


def get_font(size):
    if size not in _FONT_CACHE and CJK_FONT_PATH is not None:
        _FONT_CACHE[size] = ImageFont.truetype(CJK_FONT_PATH, size)
    return _FONT_CACHE.get(size)


def render_zh_texts_batch(img_bgr, text_tasks):
    """將該幀所有中文字串集中一次轉換為 PIL 繪製，大幅降低 CPU 轉換開銷"""
    if not text_tasks:
        return img_bgr
    if CJK_FONT_PATH is None:
        for text, pos, font_size, color_bgr in text_tasks:
            cv2.putText(img_bgr, text, pos, cv2.FONT_HERSHEY_SIMPLEX, font_size / 30.0, color_bgr, 2)
        return img_bgr

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)
    draw = ImageDraw.Draw(pil_img)
    for text, pos, font_size, color_bgr in text_tasks:
        font = get_font(font_size)
        color_rgb = (color_bgr[2], color_bgr[1], color_bgr[0])
        draw.text(pos, text, font=font, fill=color_rgb)
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


# ================= 雙分支融合跌倒模型定義 =================
class PoseCoGFallNet(nn.Module):
    def __init__(self, pose_dim=POSE_FEATURE_DIM, num_classes=2):
        super().__init__()
        backbone = models.resnet18(weights=None)
        vis_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.visual_encoder = backbone

        self.pose_encoder = nn.Sequential(
            nn.Linear(pose_dim, 128),
            nn.LayerNorm(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
        )

        self.fusion_head = nn.Sequential(
            nn.Linear(vis_dim + 64, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, img_x, pose_x):
        v_feat = self.visual_encoder(img_x)
        p_feat = self.pose_encoder(pose_x)
        return self.fusion_head(torch.cat([v_feat, p_feat], dim=1))


def load_pose_cog_classifier(weights_path: str, device: torch.device):
    if not os.path.exists(weights_path):
        print(f"[警告] 找不到姿態重心跌倒權重檔: {weights_path}，將僅啟動找位、骨架顯示與溫控功能。")
        return None, ["fall", "normal"], 0
    ckpt = torch.load(weights_path, map_location=device, weights_only=False)
    class_names = ckpt.get("class_names", ["fall", "normal"])
    pose_dim = ckpt.get("pose_dim", POSE_FEATURE_DIM)
    fall_idx = class_names.index("fall") if "fall" in class_names else 0

    cls_model = PoseCoGFallNet(pose_dim=pose_dim, num_classes=len(class_names)).to(device)
    cls_model.load_state_dict(ckpt["model_state_dict"])
    cls_model.eval()
    print(f"已成功載入 Pose+CoG 多模態跌倒模型，類別: {class_names}")
    return cls_model, class_names, fall_idx


# ================= 重心、軀幹傾角、膝蓋角與傷害評估 =================
def _avg_valid_points(kps, indices, conf_thresh=0.25):
    pts = [kps[i, :2] for i in indices if kps[i, 2] >= conf_thresh]
    return np.mean(pts, axis=0) if pts else None


def _calc_3pt_angle(a, b, c):
    ba = a - b
    bc = c - b
    norm_ba = np.linalg.norm(ba)
    norm_bc = np.linalg.norm(bc)
    if norm_ba < 1e-6 or norm_bc < 1e-6:
        return None
    cos_val = np.clip(np.dot(ba, bc) / (norm_ba * norm_bc), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_val)))


def compute_cog_and_geometry(kps_xyc, img_w, img_h, conf_thresh=0.25):
    norm_kps = np.zeros((17, 3), dtype=np.float32)
    norm_kps[:, 0] = np.clip(kps_xyc[:, 0] / max(img_w, 1), 0.0, 1.0)
    norm_kps[:, 1] = np.clip(kps_xyc[:, 1] / max(img_h, 1), 0.0, 1.0)
    norm_kps[:, 2] = np.clip(kps_xyc[:, 2], 0.0, 1.0)

    valid_mask = norm_kps[:, 2] >= conf_thresh

    w_sum = 0.0
    cog_x, cog_y = 0.5, 0.5
    if np.any(valid_mask):
        wx, wy = 0.0, 0.0
        for idx, wt in KP_COG_WEIGHTS.items():
            if norm_kps[idx, 2] >= conf_thresh:
                wx += norm_kps[idx, 0] * wt
                wy += norm_kps[idx, 1] * wt
                w_sum += wt
        if w_sum > 1e-6:
            cog_x = wx / w_sum
            cog_y = wy / w_sum

    cog_height_ratio = 1.0 - cog_y

    shoulder_mid = _avg_valid_points(norm_kps, [5, 6], conf_thresh)
    hip_mid = _avg_valid_points(norm_kps, [11, 12], conf_thresh)
    head_mid = _avg_valid_points(norm_kps, [0, 1, 2, 3, 4], conf_thresh)
    ankle_mid = _avg_valid_points(norm_kps, [15, 16], conf_thresh)

    torso_visible = (shoulder_mid is not None and hip_mid is not None)
    if torso_visible:
        dx = shoulder_mid[0] - hip_mid[0]
        dy = hip_mid[1] - shoulder_mid[1]
        torso_angle_deg = float(np.degrees(np.arctan2(abs(dx), max(abs(dy), 1e-6))))
        is_inverted = 1.0 if shoulder_mid[1] > hip_mid[1] else 0.0
    else:
        torso_angle_deg = 45.0 if img_w > img_h else 15.0
        is_inverted = 0.0

    torso_angle_norm = torso_angle_deg / 90.0

    knee_angles = []
    for hip_i, knee_i, ankle_i in [(11, 13, 15), (12, 14, 16)]:
        if (
            norm_kps[hip_i, 2] >= conf_thresh
            and norm_kps[knee_i, 2] >= conf_thresh
            and norm_kps[ankle_i, 2] >= conf_thresh
        ):
            ang = _calc_3pt_angle(norm_kps[hip_i, :2], norm_kps[knee_i, :2], norm_kps[ankle_i, :2])
            if ang is not None:
                knee_angles.append(ang)
    knee_visible = len(knee_angles) > 0
    knee_angle_deg = float(np.mean(knee_angles)) if knee_visible else 180.0

    if np.sum(valid_mask) >= 2:
        xs = norm_kps[valid_mask, 0]
        ys = norm_kps[valid_mask, 1]
        skel_aspect = float(np.clip((xs.max() - xs.min()) / max(ys.max() - ys.min(), 1e-3), 0.0, 5.0) / 5.0)
    else:
        skel_aspect = float(np.clip((img_w / max(img_h, 1)) / 5.0, 0.0, 1.0))

    crop_aspect = float(np.clip((img_w / max(img_h, 1)) / 5.0, 0.0, 1.0))
    cog_above_ankle = float(ankle_mid[1] - cog_y) if ankle_mid is not None else float(0.85 - cog_y)
    head_above_hip = float(hip_mid[1] - head_mid[1]) if (head_mid is not None and hip_mid is not None) else 0.0
    head_y_norm = float(head_mid[1]) if head_mid is not None else cog_y

    geo_feats = np.array([
        cog_x, cog_y, cog_height_ratio, torso_angle_norm, is_inverted,
        skel_aspect, crop_aspect, cog_above_ankle, head_above_hip,
    ], dtype=np.float32)

    feat_vec = np.concatenate([norm_kps.flatten(), geo_feats], axis=0)
    info = {
        "cog_xy": (cog_x * img_w, cog_y * img_h),
        "cog_height_ratio": cog_height_ratio,
        "torso_angle_deg": torso_angle_deg if torso_visible else None,
        "knee_angle_deg": knee_angle_deg if knee_visible else None,
        "is_inverted": bool(is_inverted > 0.5),
        "head_y_norm": head_y_norm,
        "kps_px": kps_xyc.copy(),
    }
    return feat_vec, info


def assess_fall_injury(info, fall_prob):
    angle = info["torso_angle_deg"] if info["torso_angle_deg"] is not None else 60.0
    knee_ang = info["knee_angle_deg"] if info["knee_angle_deg"] is not None else 180.0
    cog_h = info["cog_height_ratio"]
    inverted = info["is_inverted"]
    head_low = info["head_y_norm"] >= 0.70

    if inverted or (angle >= 70 and head_low):
        return "高風險：疑頭部/頸椎撞擊", (0, 0, 255)
    elif angle >= 55 and cog_h <= 0.48:
        return "中高風險：疑髖部/腰椎重摔", (0, 60, 255)
    elif knee_ang < 115 and angle >= 30:
        return "中風險：疑膝蓋/手腕撐地挫傷", (0, 140, 255)
    elif fall_prob >= 0.75:
        return "中風險：全身倒地，請確認意識", (0, 120, 255)
    else:
        return "低中風險：姿態失衡，請留意", (0, 180, 255)


def _beep_async():
    try:
        import winsound
        winsound.Beep(1200, 350)
    except Exception:
        pass


def trigger_fall_alert(person_tag: str, prob: float, torso_txt: str, knee_txt: str, injury_msg: str):
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[ALERT 跌倒重大通報] {ts} | {person_tag} | 機率: {prob*100:.1f}% | 軀幹: {torso_txt} | 膝蓋: {knee_txt} | {injury_msg}")
    threading.Thread(target=_beep_async, daemon=True).start()


# ================= 座位與幾何計算函式 =================
def box_area(box):
    x1, y1, x2, y2 = box
    return max(0, x2 - x1) * max(0, y2 - y1)


def intersection_area(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    return max(0, ix2 - ix1) * max(0, iy2 - iy1)


def expand_box(box, pad_ratio=0.18):
    x1, y1, x2, y2 = box
    w = x2 - x1
    h = y2 - y1
    px = int(w * pad_ratio)
    py = int(h * pad_ratio)
    return (x1 - px, y1 - py, x2 + px, y2 + py)


def is_person_on_seat(person_box, seat_box):
    px1, py1, px2, py2 = person_box
    cx = (px1 + px2) // 2
    cy = (py1 + py2) // 2

    expanded = expand_box(seat_box, pad_ratio=SEAT_PAD_RATIO)
    ex1, ey1, ex2, ey2 = expanded

    inter = intersection_area(person_box, expanded)
    p_area = max(box_area(person_box), 1)
    s_area = max(box_area(expanded), 1)

    center_inside = (ex1 <= cx <= ex2) and (ey1 <= cy <= ey2)
    return center_inside or (inter / s_area >= 0.18) or (inter / p_area >= 0.20)


def load_saved_seats():
    if os.path.exists(SEATS_FILE):
        try:
            with open(SEATS_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                return [tuple(map(int, b)) for b in data]
        except Exception:
            return []
    return []


def save_seats(seats):
    with open(SEATS_FILE, "w", encoding="utf-8") as f:
        json.dump([list(map(int, b)) for b in seats], f, ensure_ascii=False, indent=2)


def select_seats_interactive(frame):
    temp_seats = load_saved_seats()
    drawing = False
    start_pt = None
    curr_pt = None
    win_name = "Select Seats (Drag: add, ENTER: save, C: clear, ESC: cancel)"

    def on_mouse(event, x, y, flags, param):
        nonlocal drawing, start_pt, curr_pt, temp_seats
        if event == cv2.EVENT_LBUTTONDOWN:
            drawing = True
            start_pt = (x, y)
            curr_pt = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and drawing:
            curr_pt = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and drawing:
            drawing = False
            x1, y1 = start_pt
            x2, y2 = x, y
            if abs(x2 - x1) > 15 and abs(y2 - y1) > 15:
                temp_seats.append((min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)))
            start_pt = None
            curr_pt = None

    cv2.namedWindow(win_name)
    cv2.setMouseCallback(win_name, on_mouse)

    while True:
        canvas = frame.copy()
        for idx, (x1, y1, x2, y2) in enumerate(temp_seats, start=1):
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (255, 200, 0), 2)
            cv2.putText(
                canvas,
                f"Seat {idx}",
                (x1, max(y1 - 6, 18)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 200, 0),
                2,
            )

        if drawing and start_pt and curr_pt:
            cv2.rectangle(canvas, start_pt, curr_pt, (0, 255, 255), 2)

        cv2.putText(
            canvas,
            "Drag to add seats | ENTER: Save | C: Clear | ESC: Cancel",
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (255, 255, 255),
            2,
        )
        cv2.imshow(win_name, canvas)

        k = cv2.waitKey(20) & 0xFF
        if k in (13, 32):
            save_seats(temp_seats)
            cv2.destroyWindow(win_name)
            return temp_seats
        elif k in (ord("c"), ord("C")):
            temp_seats = []
        elif k == 27:
            cv2.destroyWindow(win_name)
            return load_saved_seats()


# ================= 情境式冷氣控制與畫面 HUD 繪製 =================
def compute_auto_temp(people_count: int) -> float:
    if people_count <= 0:
        return EMPTY_TEMP
    elif people_count == 1:
        return ONE_PERSON_TEMP
    else:
        return TWO_PLUS_TEMP


def update_virtual_climate(people_count: int, now: float, dt: float):
    if panel_state["mode"] == "AUTO":
        if now - panel_state["last_auto_update"] >= TEMP_COOLDOWN_SEC:
            panel_state["target_temp"] = compute_auto_temp(people_count)
            panel_state["last_auto_update"] = now

    diff = panel_state["target_temp"] - panel_state["current_temp"]
    panel_state["current_temp"] += diff * min(1.0, max(0.0, dt) * 0.25)


def handle_panel_click(event, x, y, flags, param):
    if event != cv2.EVENT_LBUTTONDOWN:
        return

    x1, y1, x2, y2 = BTN_MODE
    if x1 <= x <= x2 and y1 <= y <= y2:
        panel_state["mode"] = "MANUAL" if panel_state["mode"] == "AUTO" else "AUTO"
        panel_state["last_auto_update"] = 0.0
        return

    x1, y1, x2, y2 = BTN_TEMP_DOWN
    if x1 <= x <= x2 and y1 <= y <= y2:
        panel_state["mode"] = "MANUAL"
        panel_state["target_temp"] = round(max(16.0, panel_state["target_temp"] - 0.5), 1)
        return

    x1, y1, x2, y2 = BTN_TEMP_UP
    if x1 <= x <= x2 and y1 <= y <= y2:
        panel_state["mode"] = "MANUAL"
        panel_state["target_temp"] = round(min(32.0, panel_state["target_temp"] + 0.5), 1)


def get_eco_hint(people_count: int) -> str:
    if panel_state["mode"] == "MANUAL":
        return "Manual Mode"
    elif people_count <= 0:
        return "0P -> Eco Standby"
    elif people_count == 1:
        return "1P -> Eco Saving"
    else:
        return f"{people_count}P -> Comfort Cool"


def draw_ac_hud_on_frame(frame, people_count: int):
    h, w, _ = frame.shape
    box_w, box_h = 250, 105
    x1 = w - box_w - 12
    y1 = 12
    x2 = w - 12
    y2 = y1 + box_h

    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (20, 24, 30), -1)
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 255), 2)

    temp_color = (80, 255, 120) if panel_state["target_temp"] >= 28.0 else (255, 220, 0)

    cv2.putText(
        frame,
        f"AC SET: {panel_state['target_temp']:.1f} C",
        (x1 + 12, y1 + 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.78,
        temp_color,
        2,
    )
    cv2.putText(
        frame,
        f"Room Temp: {panel_state['current_temp']:.1f} C",
        (x1 + 12, y1 + 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (220, 220, 220),
        1,
    )
    cv2.putText(
        frame,
        f"[{panel_state['mode']}] {get_eco_hint(people_count)}",
        (x1 + 12, y1 + 86),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (140, 240, 180),
        1,
    )


def draw_people_hud_on_frame(frame, people_count: int):
    h, w, _ = frame.shape
    box_w, box_h = 235, 86
    x1 = 12
    y2 = h - 12
    y1 = y2 - box_h
    x2 = x1 + box_w

    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (20, 24, 30), -1)
    cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)

    if people_count <= 0:
        border_color = (160, 160, 160)
        num_color = (200, 200, 200)
    elif people_count == 1:
        border_color = (80, 255, 120)
        num_color = (80, 255, 120)
    else:
        border_color = (0, 200, 255)
        num_color = (0, 220, 255)

    cv2.rectangle(frame, (x1, y1), (x2, y2), border_color, 3)

    cv2.putText(
        frame,
        "CURRENT PEOPLE",
        (x1 + 14, y1 + 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (220, 220, 220),
        1,
    )
    cv2.putText(
        frame,
        f"{people_count} PERSON" if people_count <= 1 else f"{people_count} PEOPLE",
        (x1 + 14, y1 + 68),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.05,
        num_color,
        3,
    )


def draw_major_fall_warning(frame, fall_alert_info, zh_tasks):
    h, w, _ = frame.shape
    flash_on = int(time.time() * 6) % 2 == 0

    red_tint = np.full_like(frame, (0, 0, 220))
    alpha = 0.28 if flash_on else 0.14
    cv2.addWeighted(red_tint, alpha, frame, 1.0 - alpha, 0, frame)

    border_color = (0, 0, 255) if flash_on else (255, 255, 255)
    cv2.rectangle(frame, (0, 0), (w - 1, h - 1), border_color, 14)

    box_w = min(w - 30, 600)
    box_h = 175
    x1 = (w - box_w) // 2
    y1 = (h - box_h) // 2
    x2 = x1 + box_w
    y2 = y1 + box_h

    cv2.rectangle(frame, (x1, y1), (x2, y2), (15, 15, 185), -1)
    cv2.rectangle(frame, (x1, y1), (x2, y2), border_color, 5)

    p_tag, torso_txt, knee_txt, injury_msg = fall_alert_info
    zh_tasks.append(("警告：有人摔倒！ (FALL DETECTED!)", (x1 + 22, y1 + 16), 28, (255, 255, 255)))
    zh_tasks.append((f"目標 {p_tag} ｜ 軀幹傾斜 {torso_txt} ｜ 膝蓋夾角 {knee_txt}", (x1 + 22, y1 + 68), 20, (0, 255, 255)))
    zh_tasks.append((f"傷害風險：{injury_msg}", (x1 + 22, y1 + 112), 21, (120, 240, 255)))


def draw_virtual_panel(people_count: int, open_count: int, busy_count: int, away_count: int, fall_status: str):
    panel = np.zeros((320, 385, 3), dtype=np.uint8)
    is_alert = "ALERT" in fall_status
    flash_on = int(time.time() * 6) % 2 == 0
    panel[:] = (20, 20, 140) if (is_alert and flash_on) else (28, 30, 34)

    mode_color = (0, 220, 120) if panel_state["mode"] == "AUTO" else (0, 180, 255)
    cv2.putText(
        panel,
        "VIRTUAL AC & SAFETY PANEL",
        (20, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.60,
        (255, 255, 255),
        2,
    )
    cv2.putText(
        panel,
        f"MODE: {panel_state['mode']}",
        (20, 68),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        mode_color,
        2,
    )
    cv2.putText(
        panel,
        f"People: {people_count} | OPEN: {open_count} | BUSY: {busy_count} | AWAY: {away_count}",
        (20, 102),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (215, 215, 215),
        1,
    )
    cv2.putText(
        panel,
        f"Target Temp: {panel_state['target_temp']:.1f} C",
        (20, 142),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (0, 255, 255),
        2,
    )
    cv2.putText(
        panel,
        f"Sim Room:    {panel_state['current_temp']:.1f} C",
        (20, 176),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (180, 220, 255),
        2,
    )

    safety_color = (0, 255, 255) if is_alert else (140, 230, 140)
    cv2.putText(
        panel,
        f"{get_eco_hint(people_count)} | {fall_status}",
        (20, 212),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        safety_color,
        2 if is_alert else 1,
    )

    for box, text, bg in [
        (BTN_MODE, "AUTO / MAN", (65, 75, 85)),
        (BTN_TEMP_DOWN, "-0.5 C", (80, 55, 55)),
        (BTN_TEMP_UP, "+0.5 C", (55, 80, 55)),
    ]:
        bx1, by1, bx2, by2 = box
        cv2.rectangle(panel, (bx1, by1), (bx2, by2), bg, -1)
        cv2.rectangle(panel, (bx1, by1), (bx2, by2), (200, 200, 200), 1)
        cv2.putText(
            panel,
            text,
            (bx1 + 10, by1 + 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (255, 255, 255),
            2,
        )

    return panel


def open_camera_auto():
    for cam_id in (0, 1, 2):
        cap = cv2.VideoCapture(cam_id, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(cam_id)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # 減少攝影機緩衝延遲，確保畫面即時不滯後
            ok, _ = cap.read()
            if ok:
                print(f"已成功開啟攝影機編號: {cam_id}")
                return cap
            cap.release()
    return None


def main():
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    print(f"啟動中... 運算裝置: {device} | 推論解析度: {YOLO_IMGSZ}")

    chair_model = YOLO(CHAIR_MODEL_PATH)
    chair_model.to(device)
    pose_model = YOLO(POSE_MODEL_PATH)
    pose_model.to(device)

    fall_cls_model, _, fall_idx = load_pose_cog_classifier(FALL_WEIGHTS_PATH, device)
    infer_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    cap = open_camera_auto()
    if cap is None:
        print("[錯誤] 找不到可用的攝影機！請確認鏡頭已連接，且未被其他程式佔用。")
        return

    main_win = "Seat Finder + AC + Pose Fall Alert ('s': seats, 'p': pause, 'q'/ESC: quit)"
    panel_win = "Virtual Control Panel"
    cv2.namedWindow(panel_win)
    cv2.setMouseCallback(panel_win, handle_panel_click)

    paused = False
    use_tracker = True
    frame_idx = 0
    fps_smooth = 0.0

    last_display = None
    last_raw_frame = None
    last_panel = draw_virtual_panel(0, 0, 0, 0, "Safety: OK")

    cached_chair_boxes = []
    cached_fall_probs = {}  # track_key -> float

    fixed_seats = load_saved_seats()
    seat_last_occupied = {}
    chair_last_occupied = {}
    last_fall_alert_time = 0.0
    person_ref_heights = {}
    person_fall_streaks = {}  # 記錄每位人員連續被判定為跌倒的幀數

    prev_time = time.time()

    while cap.isOpened():
        now = time.time()
        dt = max(now - prev_time, 1e-6)
        prev_time = now
        inst_fps = 1.0 / dt
        fps_smooth = inst_fps if fps_smooth == 0.0 else (fps_smooth * 0.85 + inst_fps * 0.15)

        if not paused:
            ok, frame = cap.read()
            if not ok:
                print("攝影機畫面中斷")
                break

            fh, fw, _ = frame.shape
            last_raw_frame = frame.copy()
            annotated = frame.copy()
            zh_tasks = []  # 收集本幀所有中文字串，最後一次批次繪製

            # 1. 每 CHAIR_DETECT_INTERVAL 幀才更新一次椅子偵測（省下大量算力）
            if frame_idx % CHAIR_DETECT_INTERVAL == 0:
                chair_results = chair_model.predict(
                    frame,
                    classes=[56],
                    conf=CHAIR_CONF,
                    iou=TRACK_IOU,
                    imgsz=YOLO_IMGSZ,
                    half=use_cuda,
                    device=device,
                    verbose=False,
                )
                new_chairs = []
                if chair_results and chair_results[0].boxes is not None and len(chair_results[0].boxes) > 0:
                    for box in chair_results[0].boxes.xyxy.int().tolist():
                        cx1, cy1, cx2, cy2 = box
                        new_chairs.append((max(0, cx1), max(0, cy1), min(fw, cx2), min(fh, cy2)))
                cached_chair_boxes = new_chairs
            chair_boxes = cached_chair_boxes

            # 2. 每幀執行輕量化解析度 YOLO11-Pose 追蹤人體與 17 關鍵點骨架
            if use_tracker:
                try:
                    pose_results = pose_model.track(
                        frame,
                        persist=True,
                        conf=PERSON_CONF,
                        iou=TRACK_IOU,
                        imgsz=YOLO_IMGSZ,
                        half=use_cuda,
                        device=device,
                        verbose=False,
                    )
                except Exception as e:
                    print(f"[提示] 追蹤模組切換為一般偵測模式: {e}")
                    use_tracker = False
                    pose_results = pose_model.predict(
                        frame, conf=PERSON_CONF, iou=TRACK_IOU, imgsz=YOLO_IMGSZ, half=use_cuda, device=device, verbose=False
                    )
            else:
                pose_results = pose_model.predict(
                    frame, conf=PERSON_CONF, iou=TRACK_IOU, imgsz=YOLO_IMGSZ, half=use_cuda, device=device, verbose=False
                )

            person_boxes = []
            fall_alerts = []
            candidates = []

            for r in pose_results:
                if r.boxes is None or len(r.boxes) == 0:
                    continue
                boxes = r.boxes.xyxy.cpu().numpy()
                ids = r.boxes.id.int().tolist() if r.boxes.id is not None else [None] * len(boxes)
                kps_all = r.keypoints.data.cpu().numpy() if r.keypoints is not None else None

                for idx, (box, tid) in enumerate(zip(boxes, ids)):
                    x1, y1, x2, y2 = map(int, box)
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(fw, x2), min(fh, y2)
                    if (x2 - x1) < 20 or (y2 - y1) < 20:
                        continue

                    person_boxes.append((x1, y1, x2, y2))
                    pid_str = f"P#{tid}" if tid is not None else f"P#{idx + 1}"
                    track_key = tid if tid is not None else idx

                    cw, ch = x2 - x1, y2 - y1
                    if kps_all is not None and idx < len(kps_all):
                        kps_crop = kps_all[idx].copy()
                        kps_crop[:, 0] -= x1
                        kps_crop[:, 1] -= y1
                    else:
                        kps_crop = np.zeros((17, 3), dtype=np.float32)

                    feat_vec, info = compute_cog_and_geometry(kps_crop, cw, ch)
                    candidates.append((x1, y1, x2, y2, cw, ch, pid_str, track_key, feat_vec, info, kps_crop))

            # 3. 批次推論雙分支融合模型 (Batch Inference + 隔幀快取)
            run_fall_cls = (fall_cls_model is not None) and (len(candidates) > 0) and (frame_idx % FALL_INFER_INTERVAL == 0)
            if run_fall_cls:
                img_tensors = []
                pose_tensors = []
                for (x1, y1, x2, y2, cw, ch, pid_str, track_key, feat_vec, info, kps_crop) in candidates:
                    crop = frame[y1:y2, x1:x2]
                    pil_crop = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
                    img_tensors.append(infer_transform(pil_crop))
                    pose_tensors.append(torch.tensor(feat_vec, dtype=torch.float32))

                batch_img = torch.stack(img_tensors).to(device)
                batch_pose = torch.stack(pose_tensors).to(device)
                with torch.no_grad():
                    logits = fall_cls_model(batch_img, batch_pose)
                    probs_batch = torch.softmax(logits, dim=1)[:, fall_idx].cpu().numpy()

                for cand, prob in zip(candidates, probs_batch):
                    cached_fall_probs[cand[7]] = float(prob)

            # 4. 繪製每位人員的骨架、重心點與跌倒狀態（含連續幀確認防誤報）
            for (x1, y1, x2, y2, cw, ch, pid_str, track_key, feat_vec, info, kps_crop) in candidates:
                torso_ang = info["torso_angle_deg"] if info["torso_angle_deg"] is not None else 0.0
                if torso_ang < 25.0 and ch > cw:
                    prev_ref = person_ref_heights.get(track_key, float(ch))
                    person_ref_heights[track_key] = max(prev_ref * 0.98, float(ch))
                ref_h = person_ref_heights.get(track_key, float(ch))
                height_ratio = ch / max(ref_h, 1.0)

                fall_prob = cached_fall_probs.get(track_key, 0.0)
                head_above_hip = float(feat_vec[59])

                # 確認髖部與膝蓋有入鏡（避免筆電只拍到上半身大頭照時誤判成跌倒壓扁）
                lower_body_visible = (kps_crop[11, 2] >= 0.25 or kps_crop[12, 2] >= 0.25) and (
                    kps_crop[13, 2] >= 0.25 or kps_crop[14, 2] >= 0.25
                )

                is_front_collapse = (
                    lower_body_visible
                    and (head_above_hip <= 0.08 or info["head_y_norm"] >= 0.68)
                    and (height_ratio <= 0.55 and (cw / max(ch, 1)) >= 1.15)
                    and fall_prob >= FRONT_FALL_PROB_THRES
                )

                raw_fall = (fall_prob >= FALL_PROB_THRES) or is_front_collapse
                if raw_fall:
                    person_fall_streaks[track_key] = person_fall_streaks.get(track_key, 0) + 1
                else:
                    person_fall_streaks[track_key] = 0

                is_fall = person_fall_streaks[track_key] >= FALL_CONFIRM_FRAMES
                if is_fall and is_front_collapse and fall_prob < FALL_PROB_THRES:
                    fall_prob = max(fall_prob, 0.68)

                color = (0, 0, 255) if is_fall else (0, 200, 0)
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3 if is_fall else 2)

                kps = info["kps_px"]
                for i, j in SKELETON_EDGES:
                    if kps[i, 2] >= 0.25 and kps[j, 2] >= 0.25:
                        p1 = (int(x1 + kps[i, 0]), int(y1 + kps[i, 1]))
                        p2 = (int(x1 + kps[j, 0]), int(y1 + kps[j, 1]))
                        cv2.line(annotated, p1, p2, (0, 255, 180), 2)

                for i in range(17):
                    if kps[i, 2] >= 0.25:
                        cv2.circle(annotated, (int(x1 + kps[i, 0]), int(y1 + kps[i, 1])), 3, (255, 200, 0), -1)

                cog_gx = int(x1 + info["cog_xy"][0])
                cog_gy = int(y1 + info["cog_xy"][1])
                cv2.circle(annotated, (cog_gx, cog_gy), 6, (0, 0, 255), -1)
                cv2.circle(annotated, (cog_gx, cog_gy), 8, (0, 255, 255), 2)

                torso_txt = f"{info['torso_angle_deg']:.0f}°" if info["torso_angle_deg"] is not None else "未入鏡"
                knee_txt = f"{info['knee_angle_deg']:.0f}°" if info["knee_angle_deg"] is not None else "未入鏡"
                angle_str = f"軀幹:{torso_txt} 膝蓋:{knee_txt}"

                if is_fall:
                    injury_msg, _ = assess_fall_injury(info, fall_prob)
                    fall_alerts.append((pid_str, torso_txt, knee_txt, injury_msg))
                    person_tag = f"{pid_str} 跌倒 {fall_prob*100:.1f}% | {angle_str}"
                    zh_tasks.append((person_tag, (x1, max(5, y1 - 48)), 18, (0, 0, 255)))
                    zh_tasks.append((injury_msg, (x1, max(28, y1 - 24)), 17, (0, 200, 255)))
                    if (now - last_fall_alert_time) > FALL_ALERT_COOLDOWN:
                        trigger_fall_alert(pid_str, fall_prob, torso_txt, knee_txt, injury_msg)
                        last_fall_alert_time = now
                else:
                    person_tag = f"{pid_str} 正常 {(1-fall_prob)*100:.1f}% | {angle_str}"
                    zh_tasks.append((person_tag, (x1, max(5, y1 - 26)), 17, (0, 255, 0)))

            # 5. 繪製椅子框與座位狀態
            has_fixed = len(fixed_seats) > 0
            for c_idx, (cx1, cy1, cx2, cy2) in enumerate(chair_boxes, start=1):
                det_color = (200, 120, 255) if has_fixed else (0, 255, 0)
                det_thick = 1 if has_fixed else 2
                cv2.rectangle(annotated, (cx1, cy1), (cx2, cy2), det_color, det_thick)
                if has_fixed:
                    cv2.putText(
                        annotated,
                        f"Chair {c_idx}",
                        (cx1, min(cy2 + 16, annotated.shape[0] - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.48,
                        det_color,
                        1,
                    )

            people_count = len(person_boxes)
            open_count = 0
            away_count = 0
            busy_count = 0

            target_seats = fixed_seats if has_fixed else chair_boxes
            occ_memory = seat_last_occupied if has_fixed else chair_last_occupied
            seat_prefix = "Seat" if has_fixed else "Chair"

            total_seats = len(target_seats)
            for idx, s_box in enumerate(target_seats, start=1):
                x1, y1, x2, y2 = s_box
                has_person = any(is_person_on_seat(p_box, s_box) for p_box in person_boxes)

                if has_person:
                    occ_memory[idx] = now
                    busy_count += 1
                    color = (0, 180, 255)
                    label = f"{seat_prefix} {idx}: BUSY"
                else:
                    last_occ = occ_memory.get(idx)
                    elapsed_empty = (now - last_occ) if last_occ is not None else AWAY_GRACE_SEC + 1

                    if elapsed_empty < AWAY_GRACE_SEC:
                        away_count += 1
                        color = (0, 255, 255)
                        rem = int(AWAY_GRACE_SEC - elapsed_empty) + 1
                        label = f"{seat_prefix} {idx}: AWAY ({rem}s)"
                    else:
                        open_count += 1
                        color = (0, 255, 0)
                        label = f"{seat_prefix} {idx}: OPEN"

                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    annotated,
                    label,
                    (x1, max(y1 - 6, 18)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    color,
                    2,
                )

            # 6. 更新虛擬冷氣面板與主畫面 HUD
            update_virtual_climate(people_count, now, dt)
            fall_status_str = f"ALERT: {fall_alerts[0][0]} FALL!" if fall_alerts else "Safety: OK"
            last_panel = draw_virtual_panel(people_count, open_count, busy_count, away_count, fall_status_str)

            cv2.rectangle(annotated, (8, 8), (365, 66), (20, 24, 30), -1)
            mode_tag = "FIXED" if has_fixed else "AUTO"
            cv2.putText(
                annotated,
                f"[{mode_tag}] OPEN:{open_count}/{total_seats} BUSY:{busy_count} AWAY:{away_count}",
                (14, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0) if open_count > 0 else (0, 120, 255),
                2,
            )
            cv2.putText(
                annotated,
                f"Seats:{total_seats} Chairs:{len(chair_boxes)} | FPS:{fps_smooth:.1f}",
                (14, 56),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (0, 255, 255),
                1,
            )

            draw_ac_hud_on_frame(annotated, people_count)
            draw_people_hud_on_frame(annotated, people_count)

            if fall_alerts:
                draw_major_fall_warning(annotated, fall_alerts[0], zh_tasks)

            # 集中一次渲染所有繁體中文標籤（效能最佳化）
            annotated = render_zh_texts_batch(annotated, zh_tasks)

            last_display = annotated.copy()
            frame_idx += 1

        if last_display is not None:
            show_frame = last_display.copy()
            if paused:
                cv2.putText(
                    show_frame,
                    "PAUSED (Press 'p' to resume)",
                    (15, 95),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2,
                )
            cv2.imshow(main_win, show_frame)

        cv2.imshow(panel_win, last_panel)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            break
        elif key in (ord("p"), ord("P")):
            paused = not paused
        elif key in (ord("s"), ord("S")) and last_raw_frame is not None:
            fixed_seats = select_seats_interactive(last_raw_frame)
            seat_last_occupied.clear()

        if cv2.getWindowProperty(main_win, cv2.WND_PROP_VISIBLE) < 1:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()