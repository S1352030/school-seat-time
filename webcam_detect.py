import cv2
from ultralytics import YOLO

model = YOLO("yolov8n.pt")

# 0 代表預設鏡頭；如果有多個鏡頭或外接攝影機，可改試 1、2
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("找不到鏡頭，請確認攝影機是否已連接或被其他程式佔用。")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        print("無法讀取鏡頭畫面。")
        break

    # 若只想即時抓椅子，可加上 classes=[56]；若想看所有物件可拿掉 classes 參數
    results = model(frame, classes=[56], verbose=False)

    # 取得畫好偵測框的畫面
    annotated_frame = results[0].plot()
    cv2.imshow("YOLOv8 Real-Time Detection", annotated_frame)

    # 在影像視窗上按 'q' 即可結束並關閉鏡頭
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()