# Face Mosaic Module (`face_mosaic`)

即時人臉偵測與隱私保護（馬賽克遮罩）模組，適用於校園美食街座位與人流偵測系統中的影像去識別化處理。本模組採用 **Ultralytics YOLOv8n** 預訓練權重為基礎，搭配公開人臉資料集轉換格式後進行微調訓練（Fine-tuning），產出專用權重 `best.pt` 並結合 OpenCV 執行即時區塊馬賽克遮罩。

## 模組檔案結構

- `webcam_face_det.py`：主測試程式，負責開啟攝影機、載入 YOLO 模型進行即時人臉推論，並呼叫馬賽克函式處理畫面。
- `best.pt`：基於 `yolov8n.pt` 微調訓練完成的人臉偵測權重檔（約 5.93 MB）。
- `README.md`：模組架構、資料來源、操作與整合說明文件。

## 模型與技術說明

- **基礎模型**：Ultralytics YOLOv8n（Nano 輕量版，兼顧即時推論速度與邊緣運算效能）
- **訓練方式**：以官方 `yolov8n.pt` 預訓練權重進行遷移學習，將人臉標註轉換為正規化 YOLO 格式後微調訓練（10 epochs、`imgsz=640`、`batch=16`），取得最佳權重 `best.pt`
- **馬賽克演算法（`apply_mosaic`）**：擷取人臉邊界框（ROI）區域，先透過雙線性插值（`cv2.INTER_LINEAR`）縮小為低解析度網格（預設 `block_size=15`），再以最近鄰插值（`cv2.INTER_NEAREST`）放大回原尺寸，產生像素化馬賽克效果。

## 資料集與開源來源致謝

- **人臉偵測資料集**：
  - 名稱：Face Detection Dataset（Kaggle）
  - 作者：`fareselmenshawii`
  - 連結：<https://www.kaggle.com/datasets/fareselmenshawii/face-detection-dataset>
  - 授權條款：CC0 1.0 Universal（Public Domain Dedication，雖不強制要求標註來源，本專案仍於此列出以表致謝與記錄資料出處）
- **深度學習框架與預訓練權重**：
  - [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)（`yolov8n.pt`）

## 環境需求

請先確認 Python 環境已安裝必要套件（亦可直接參考專案根目錄的 `requirements.txt`）：

```bash
pip install ultralytics opencv-python
```

> 若需使用 GPU 加速推論，請確認已安裝對應 CUDA 版本的 PyTorch。

## 執行與操作方式

### 1. 確認權重檔路徑（重要）
目前 `webcam_face_det.py` 第 29 行預設路徑為 `runs\face_det\exp17\weights\best.pt`。若從專案根目錄或其他工作目錄執行，請先將模型路徑改為指向本資料夾內的 `best.pt`：

```python
from pathlib import Path

model_path = Path(__file__).resolve().parent / "best.pt"
model = YOLO(str(model_path))
```

### 2. 啟動即時測試程式
於專案根目錄執行：

```bash
python face_mosaic/webcam_face_det.py
```

### 3. 視窗操作按鍵
- **切換顯示模式（`m` 鍵）**：在「馬賽克遮罩模式」與「偵測框／原圖檢視模式」之間切換。
- **結束程式（`q` 鍵）**：關閉攝影機串流與顯示視窗。
- **攝影機設定**：程式預設開啟 `cv2.VideoCapture(0, cv2.CAP_DSHOW)`，若外接多台攝影機或非 Windows 環境，可依需求調整攝影機編號或後端參數。

## 主程式整合說明

若需將人臉馬賽克功能整合至主系統（如 `seat_finder.py`、`seat_tracking.py`、`fall_alert.py` 共用的影像串流迴圈）：

1. **獨立呼叫馬賽克函式**：可從 `webcam_face_det.py` 匯入 `apply_mosaic(frame, x1, y1, x2, y2, block_size=15)`，傳入當前影格與人臉座標即可直接覆寫遮罩區域。
2. **共用攝影機串流**：建議由主程式統一讀取 `cap.read()` 影格，先執行人臉偵測並套用 `apply_mosaic` 完成去識別化後，再送入後續顯示或分析流程，避免重複開啟攝影機造成衝突。