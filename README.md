# School Seat Time

## 偵測腳本與功能
- `webcam_detect.py`：即時攝影機畫面物件偵測，目前設定偵測 `chair`（COCO 類別編號 `56`）。
- `live_people.py` / `seat_finder.py`：團隊既有偵測與座位相關腳本。

## 模型與資料來源說明
- `yolov8n.pt`：採用 **Ultralytics YOLOv8n** 官方預訓練權重（基於 **COCO** 資料集訓練），非自行重新訓練之權重；使用時請遵循 Ultralytics 對應之開源授權條款。
- `yolo11s.pt`：儲存庫既有模型權重檔。
