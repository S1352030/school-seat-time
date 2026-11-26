# Face Mosaic Module (`face_mosaic`)

即時人臉偵測與馬賽克遮罩模組，搭配自訓 YOLO 權重檔使用。

## 檔案結構

- `webcam_face_det.py`：擷取影像畫面、呼叫 YOLO 模型偵測人臉並套用馬賽克（`apply_mosaic`）。
- `best.pt`：訓練完成的人臉偵測模型權重檔。

## 環境需求

請確保已安裝相關套件（可參考專案根目錄的 `requirements.txt`）：

```bash
pip install ultralytics opencv-python
```

## 執行方式

> **注意**：`webcam_face_det.py` 內若仍使用 `runs\face_det\exp17\weights\best.pt` 等舊路徑，執行前請先將權重路徑改為指向本資料夾的 `best.pt`（例如 `Path(__file__).resolve().parent / "best.pt"`）。

```bash
python face_mosaic/webcam_face_det.py
```

## 整合說明

- 若需整合至主流程，可直接複用 `apply_mosaic(frame, x1, y1, x2, y2, block_size=15)` 函式，或將偵測與馬賽克步驟接入既有的影像擷取迴圈中。