from pathlib import Path

import cv2
from ultralytics import YOLO


def apply_mosaic(frame, x1, y1, x2, y2, block_size=15):
  h, w = frame.shape[:2]
  x1 = max(0, min(w - 1, int(x1)))
  y1 = max(0, min(h - 1, int(y1)))
  x2 = max(0, min(w, int(x2)))
  y2 = max(0, min(h, int(y2)))

  if x2 <= x1 or y2 <= y1:
    return frame

  roi = frame[y1:y2, x1:x2]
  roi_h, roi_w = roi.shape[:2]
  small_w = max(1, roi_w // block_size)
  small_h = max(1, roi_h // block_size)

  small = cv2.resize(roi, (small_w, small_h), interpolation=cv2.INTER_AREA)
  mosaic_roi = cv2.resize(
      small, (roi_w, roi_h), interpolation=cv2.INTER_NEAREST
  )
  frame[y1:y2, x1:x2] = mosaic_roi
  return frame


def main():
  model_path = Path(__file__).resolve().with_name("best.pt")
  model = YOLO(model_path)

  cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
  if not cap.isOpened():
    raise RuntimeError("無法開啟攝影機（裝置 0），請確認鏡頭是否被其他程式佔用。")

  conf_threshold = 0.5
  enable_mosaic = False  # 改成 True 即可同時套用人臉馬賽克

  print("攝影機已啟動，按 'm' 切換馬賽克，按 'q' 離開視窗。")

  while True:
    ret, frame = cap.read()
    if not ret:
      break

    results = model.predict(
        source=frame,
        imgsz=640,
        conf=conf_threshold,
        verbose=False,
    )

    boxes = results[0].boxes
    face_count = 0

    if boxes is not None and len(boxes) > 0:
      for box in boxes:
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
        conf = float(box.conf[0].cpu().numpy())
        face_count += 1

        if enable_mosaic:
          frame = apply_mosaic(frame, x1, y1, x2, y2, block_size=15)

        cv2.rectangle(
            frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2
        )
        cv2.putText(
            frame,
            f"Face {conf:.2f}",
            (int(x1), max(20, int(y1) - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )

    mode_text = "MOSAIC: ON" if enable_mosaic else "DETECT ONLY"
    cv2.putText(
        frame,
        f"Faces: {face_count} | {mode_text}",
        (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 255, 255),
        2,
    )

    cv2.imshow("YOLOv8 Realtime Face Detection", frame)
    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
      break
    elif key == ord("m"):
      enable_mosaic = not enable_mosaic

  cap.release()
  cv2.destroyAllWindows()


if __name__ == "__main__":
  main()
