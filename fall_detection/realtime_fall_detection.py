"""
VS Code 本機即時跌倒偵測程式（Webcam / 影片）
功能：
- YOLO11-Pose 17 關鍵點骨架偵測 + 加權重心 (CoG) 計算
- 計算軀幹傾斜角 & 膝蓋彎曲角（若下半身未入鏡會顯示「未入鏡」，不顯示假數值）
- 跌倒後可能傷害風險評估（頭部/頸椎、髖部/腰椎、膝蓋/手腕）
- 偵測到跌倒時，畫面出現大螢幕紅字警告「警告：有人摔倒！」

使用方式：
1. 安裝套件：
   pip install ultralytics torch torchvision opencv-python pillow numpy
2. 將 Colab 下載的 pose_cog_fall_classifier.pth 放在與本程式同一個資料夾
3. 直接點擊 VS Code 右上角「▶ 執行」或執行 python realtime_fall_detection.py
   （按 q 或 ESC 鍵結束視窗）
"""

import os
import time
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import torch.nn as nn
from torchvision import transforms, models
from ultralytics import YOLO

# ==========================================
# 基本設定（自動以本程式所在資料夾為基準，點 VS Code ▶ 也能找到 .pth）
# ==========================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "pose_cog_fall_classifier.pth")
POSE_MODEL_PATH = os.path.join(BASE_DIR, "yolo11s-pose.pt")
SOURCE = 0                                    # 0 代表電腦攝影機，也可改成影片路徑（放在同資料夾或寫完整路徑）
CONF_THRES = 0.35                             # YOLO 偵測人物置信度門檻
FALL_PROB_THRES = 0.50                        # 判定跌倒的機率門檻

# ==========================================
# 骨架連線與重心計算（與 Colab 訓練一致）
# ==========================================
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


def find_cjk_font():
    """自動尋找 Windows / macOS / Linux 中文字型，讓 OpenCV 畫面正常顯示繁體中文。"""
    candidates = [
        "C:/Windows/Fonts/msjhbd.ttc",
        "C:/Windows/Fonts/msjh.ttc",
        "C:/Windows/Fonts/mingliu.ttc",
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return None


CJK_FONT_PATH = find_cjk_font()


def draw_text_zh(img_bgr, text, pos, font_size=24, color_bgr=(255, 255, 255)):
    """支援繁體中文與英文的繪字函式。"""
    if CJK_FONT_PATH is None:
        cv2.putText(img_bgr, text, pos, cv2.FONT_HERSHEY_SIMPLEX, font_size / 30.0, color_bgr, 2)
        return img_bgr
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)
    draw = ImageDraw.Draw(pil_img)
    font = ImageFont.truetype(CJK_FONT_PATH, font_size)
    color_rgb = (color_bgr[2], color_bgr[1], color_bgr[0])
    draw.text(pos, text, font=font, fill=color_rgb)
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


def _avg_valid_points(kps, indices, conf_thresh=0.25):
    pts = [kps[i, :2] for i in indices if kps[i, 2] >= conf_thresh]
    return np.mean(pts, axis=0) if pts else None


def _calc_3pt_angle(a, b, c):
    """計算三點夾角（以 b 為頂點，回傳 0~180 度）。"""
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
    """依據軀幹傾角、膝蓋彎曲角、重心高度與倒立狀態評估可能傷害。"""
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


# ==========================================
# 雙分支融合模型定義（與 Colab 訓練一致）
# ==========================================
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


def main():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"找不到模型權重檔：{MODEL_PATH}，請先將 Colab 下載的 .pth 放到同一資料夾。")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("使用運算裝置:", device)

    ckpt = torch.load(MODEL_PATH, map_location=device, weights_only=False)
    class_names = ckpt.get("class_names", ["fall", "normal"])
    pose_dim = ckpt.get("pose_dim", POSE_FEATURE_DIM)
    fall_idx = class_names.index("fall") if "fall" in class_names else 0

    cls_model = PoseCoGFallNet(pose_dim=pose_dim, num_classes=len(class_names)).to(device)
    cls_model.load_state_dict(ckpt["model_state_dict"])
    cls_model.eval()
    print("已成功載入自訓模型，類別順序:", class_names)

    pose_model = YOLO(POSE_MODEL_PATH)
    pose_model.to(device)

    infer_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    cap = cv2.VideoCapture(SOURCE)
    if not cap.isOpened():
        raise RuntimeError(f"無法開啟影像來源：{SOURCE}")

    win_name = "Real-Time Fall Detection (Pose + CoG + Injury Risk)"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, 1280, 720)

    print("即時跌倒偵測已啟動，按 q 或 ESC 結束...")
    prev_time = time.time()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            h, w = frame.shape[:2]
            results = pose_model.predict(frame, conf=CONF_THRES, device=device, verbose=False)
            fall_alerts = []

            for r in results:
                if r.boxes is None or len(r.boxes) == 0:
                    continue
                boxes = r.boxes.xyxy.cpu().numpy()
                kps_all = r.keypoints.data.cpu().numpy() if r.keypoints is not None else None

                for idx, box in enumerate(boxes):
                    x1, y1, x2, y2 = map(int, box)
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(w, x2), min(h, y2)
                    if (x2 - x1) < 20 or (y2 - y1) < 20:
                        continue

                    crop = frame[y1:y2, x1:x2]
                    cw, ch = x2 - x1, y2 - y1

                    if kps_all is not None and idx < len(kps_all):
                        kps_crop = kps_all[idx].copy()
                        kps_crop[:, 0] -= x1
                        kps_crop[:, 1] -= y1
                    else:
                        kps_crop = np.zeros((17, 3), dtype=np.float32)

                    feat_vec, info = compute_cog_and_geometry(kps_crop, cw, ch)

                    pil_crop = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
                    img_t = infer_transform(pil_crop).unsqueeze(0).to(device)
                    pose_t = torch.tensor(feat_vec, dtype=torch.float32).unsqueeze(0).to(device)

                    with torch.no_grad():
                        logits = cls_model(img_t, pose_t)
                        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

                    fall_prob = float(probs[fall_idx])
                    is_fall = fall_prob >= FALL_PROB_THRES
                    color = (0, 0, 255) if is_fall else (0, 200, 0)

                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3 if is_fall else 2)

                    kps = info["kps_px"]
                    for i, j in SKELETON_EDGES:
                        if kps[i, 2] >= 0.25 and kps[j, 2] >= 0.25:
                            p1 = (int(x1 + kps[i, 0]), int(y1 + kps[i, 1]))
                            p2 = (int(x1 + kps[j, 0]), int(y1 + kps[j, 1]))
                            cv2.line(frame, p1, p2, (0, 255, 180), 2)

                    for i in range(17):
                        if kps[i, 2] >= 0.25:
                            cv2.circle(frame, (int(x1 + kps[i, 0]), int(y1 + kps[i, 1])), 3, (255, 200, 0), -1)

                    cog_gx = int(x1 + info["cog_xy"][0])
                    cog_gy = int(y1 + info["cog_xy"][1])
                    cv2.circle(frame, (cog_gx, cog_gy), 6, (0, 0, 255), -1)
                    cv2.circle(frame, (cog_gx, cog_gy), 8, (0, 255, 255), 2)

                    torso_txt = f"{info['torso_angle_deg']:.0f}°" if info["torso_angle_deg"] is not None else "未入鏡"
                    knee_txt = f"{info['knee_angle_deg']:.0f}°" if info["knee_angle_deg"] is not None else "未入鏡"
                    angle_str = f"軀幹:{torso_txt} 膝蓋:{knee_txt}"

                    if is_fall:
                        injury_msg, _ = assess_fall_injury(info, fall_prob)
                        fall_alerts.append((torso_txt, knee_txt, injury_msg))
                        person_tag = f"跌倒 {fall_prob*100:.1f}% | {angle_str}"
                        frame = draw_text_zh(frame, person_tag, (x1, max(5, y1 - 48)), font_size=20, color_bgr=(0, 0, 255))
                        frame = draw_text_zh(frame, injury_msg, (x1, max(28, y1 - 24)), font_size=18, color_bgr=(0, 200, 255))
                    else:
                        person_tag = f"正常 {(1-fall_prob)*100:.1f}% | {angle_str}"
                        frame = draw_text_zh(frame, person_tag, (x1, max(5, y1 - 26)), font_size=18, color_bgr=(0, 255, 0))

            if fall_alerts:
                cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 255), 14)
                banner_h = min(155, int(h * 0.30))
                overlay = frame.copy()
                cv2.rectangle(overlay, (0, 0), (w, banner_h), (0, 0, 140), -1)
                frame = cv2.addWeighted(overlay, 0.72, frame, 0.28, 0)

                main_angle, main_knee, main_injury = fall_alerts[0]
                big_title_size = max(32, int(w / 24))
                sub_size = max(20, int(w / 45))

                frame = draw_text_zh(
                    frame,
                    "警告：有人摔倒！ (FALL DETECTED!)",
                    (24, 14),
                    font_size=big_title_size,
                    color_bgr=(0, 0, 255),
                )
                frame = draw_text_zh(
                    frame,
                    f"身體角度：軀幹傾斜 {main_angle} ｜ 膝蓋夾角 {main_knee}",
                    (26, 22 + big_title_size + 6),
                    font_size=sub_size,
                    color_bgr=(255, 255, 255),
                )
                frame = draw_text_zh(
                    frame,
                    f"可能傷害評估：{main_injury}",
                    (26, 22 + big_title_size + sub_size + 14),
                    font_size=sub_size,
                    color_bgr=(0, 230, 255),
                )

            now = time.time()
            fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now
            cv2.putText(frame, f"FPS: {fps:.1f}", (w - 140, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

            cv2.imshow(win_name, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()