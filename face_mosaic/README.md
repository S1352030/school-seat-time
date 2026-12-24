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

請將權重放在 `face_mosaic/best.pt`。以下指令單獨開啟攝影機測試，按 `m` 切換馬賽克。

```bash
python face_mosaic/webcam_face_det.py
```

## 整合說明

- 執行 `python seat_finder.py --mosaic` 可在座位主程式啟用馬賽克。`privacy.py` 的 `FaceMosaic` 直接讀取主程式的影格，不需同時執行獨立測試程式。偵測可能漏掉人臉，使用限制請見專案 README。
