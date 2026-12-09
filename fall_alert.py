import math
import os
import time
from collections import deque
import cv2
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
from ultralytics import YOLO


def trigger_alert(event_type: str, score: float, angle_deg: float | None):
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    angle = f"{angle_deg:.1f}°" if angle_deg is not None else "未入鏡"
    print(f"[🚨 跌倒通報] {ts} | 狀態: {event_type} | 信心度: {score:.2f} | 傾角: {angle}")


def load_model(weights_path: str, device: torch.device):
    ckpt = torch.load(weights_path, map_location=device)
    class_names = ckpt.get("class_names", ["fall", "normal"])
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(class_names))
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model, class_names


def match_person_track(tracks: dict, cx: float, cy: float, max_dist: float = 140.0):
    best_id = None
    best_dist = max_dist
    for tid, tdata in tracks.items():
        if len(tdata["history"]) == 0:
            continue
        _, _, _, _, prev_cx, prev_cy, _ = tdata["history"][-1]
        dist = math.hypot(cx - prev_cx, cy - prev_cy)
        if dist < best_dist:
            best_dist = dist
            best_id = tid
    return best_id


def classify_fall_direction(box_history: deque, fall_prob: float, alert_angle_deg: float = 45.0):
    if len(box_history) < 2:
        return None, 0.0, 0.0

    old = box_history[0]
    curr = box_history[-1]

    curr_angle_deg = math.degrees(math.atan(curr[6]))
    prev_angle_deg = math.degrees(math.atan(old[6]))
    angle_delta = curr_angle_deg - prev_angle_deg

    dx = curr[4] - old[4]
    dy = curr[5] - old[5]

    # 達 45 度傾角或角度/位移明顯變化，且模型跌倒機率達標
    is_tilted = (curr_angle_deg >= alert_angle_deg) or (angle_delta >= 12.0) or (dy > 25)

    if fall_prob >= 0.45 and is_tilted:
        direction = "突然往前倒 (Fall Forward)" if dx >= 0 else "向後倒 (Fall Backward)"
        return direction, fall_prob, curr_angle_deg

    return None, 0.0, curr_angle_deg


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    pth_path = os.path.join(base_dir, "fall_classifier.pth")
    yolo11_path = os.path.join(base_dir, "yolo11s.pt")

    if not os.path.exists(pth_path):
        raise FileNotFoundError(f"找不到權重檔: {pth_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    yolo_weights = yolo11_path if os.path.exists(yolo11_path) else "yolo11s.pt"
    print(f"使用裝置: {device} | YOLO 權重: {os.path.basename(yolo_weights)}")

    yolo = YOLO(yolo_weights)
    classifier, class_names = load_model(pth_path, device)

    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    cap = cv2.VideoCapture(0)
    tracks = {}
    next_track_id = 1
    alert_streak = 0
    cooldown = 4.0
    last_alert = 0.0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        results = yolo(frame, classes=[0], conf=0.3, imgsz=640, verbose=False)
        h, w, _ = frame.shape
        triggered_event = None
        triggered_score = 0.0
        triggered_angle = 0.0

        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)

                bw = max(1, x2 - x1)
                bh = max(1, y2 - y1)
                cx = (x1 + x2) / 2.0
                cy = (y1 + y2) / 2.0
                aspect_wh = bw / bh

                tid = match_person_track(tracks, cx, cy)
                if tid is None:
                    tid = next_track_id
                    next_track_id += 1
                    tracks[tid] = {"history": deque(maxlen=8)}

                tracks[tid]["history"].append((x1, y1, x2, y2, cx, cy, aspect_wh))

                status_text = f"ID{tid}: Normal"
                status_color = (0, 220, 0)

                crop = frame[y1:y2, x1:x2]
                if crop.size > 0:
                    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                    tensor = preprocess(Image.fromarray(rgb)).unsqueeze(0).to(device)
                    with torch.no_grad():
                        probs = torch.softmax(classifier(tensor), dim=1)[0]

                    fall_prob = 0.0
                    for idx, cname in enumerate(class_names):
                        if "fall" in cname.lower():
                            fall_prob = max(fall_prob, float(probs[idx].item()))

                    event, score, angle_deg = classify_fall_direction(
                        tracks[tid]["history"], fall_prob, alert_angle_deg=45.0
                    )
                    if event:
                        status_text = f"ID{tid} {event} | {angle_deg:.0f} deg ({score:.2f})"
                        status_color = (0, 0, 255)
                        triggered_event = f"ID{tid} {event}"
                        triggered_score = score
                        triggered_angle = angle_deg
                    else:
                        status_text = f"ID{tid}: Normal | {angle_deg:.0f} deg | P:{fall_prob:.2f}"

                cv2.rectangle(frame, (x1, y1), (x2, y2), status_color, 2)
                cv2.putText(
                    frame, status_text, (x1, max(25, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, status_color, 2
                )

        if triggered_event:
            alert_streak += 1
            now = time.time()
            if alert_streak >= 2 and (now - last_alert) > cooldown:
                trigger_alert(triggered_event, triggered_score, triggered_angle)
                last_alert = now
        else:
            alert_streak = 0

        cv2.imshow("YOLO + Fall Alert (VS Code)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
