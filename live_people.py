import cv2
from ultralytics import YOLO

model = YOLO("yolo11s.pt")

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

seen_ids = set()
paused = False        # 暫停狀態開關
last_display = None   # 暫停時保留最後一幀畫面

while cap.isOpened():
    if not paused:
        ok, frame = cap.read()
        if not ok:
            print("找不到攝影機畫面")
            break

        annotated = frame.copy()
        results = model.track(frame, persist=True, classes=[0], conf=0.4, verbose=False)

        current_count = 0
        if results and results[0].boxes is not None and len(results[0].boxes) > 0:
            boxes = results[0].boxes
            current_count = len(boxes)

            xyxy_list = boxes.xyxy.int().tolist()
            conf_list = boxes.conf.tolist()
            id_list = boxes.id.int().tolist() if boxes.id is not None else [None] * current_count

            for box, track_id, score in zip(xyxy_list, id_list, conf_list):
                x1, y1, x2, y2 = box
                if track_id is not None:
                    seen_ids.add(track_id)
                    label = f"#{track_id} ({score:.2f})"
                else:
                    label = f"Person ({score:.2f})"

                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
                label_y = max(y1 - 8, 20)
                cv2.putText(
                    annotated,
                    label,
                    (x1, label_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 255),
                    2,
                )

        cv2.putText(
            annotated,
            f"Now: {current_count} | Total IDs: {len(seen_ids)}",
            (15, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (0, 255, 0),
            2,
        )
        last_display = annotated.copy()

    # 決定要顯示的畫面（暫停時加上 PAUSED 提示）
    if last_display is not None:
        show_frame = last_display.copy()
        if paused:
            cv2.putText(
                show_frame,
                "PAUSED (Press 'p' to resume)",
                (15, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.85,
                (0, 0, 255),
                2,
            )
        cv2.imshow("Live People Box & ID ('p': pause, 'q': quit)", show_frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    elif key == ord("p"):
        paused = not paused

cap.release()
cv2.destroyAllWindows()