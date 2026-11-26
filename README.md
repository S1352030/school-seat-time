# School Seat Time

本專案包含餐廳人數與座位計時，以及可獨立執行的跌倒辨識與通報。

## 餐廳人數與座位計時

`seat_finder.py` 使用同一支攝影機與專案內的 `yolo11s.pt`，在同一個畫面顯示當下人數、座位狀態，以及每位入座者本次已坐多久。

### 啟動

在 `school-seat-time` 資料夾開啟 PowerShell。第一次使用時，以 Python 3.10 以上版本建立環境並安裝套件。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

每次啟動執行以下指令。

```powershell
.\.venv\Scripts\python.exe seat_finder.py
```

### 畫面與操作

- **People** 是這一幀偵測到的全部人數，包含走道上的人。**Seated** 顯示已確認入座的人數與總座位數。
- **S2 BUSY P#7 00:03:12** 表示 2 號座位上的 7 號人物本次已坐 3 分 12 秒。人物編號是本次開啟程式期間的追蹤 ID。
- **AUTO** 依椅子位置建立座位。固定餐廳鏡頭可按 `s`，在原始畫面上逐一拖框圈出每張椅子，再按 Enter 儲存。固定座位模式 **FIXED** 可處理開機時已被客人遮住的椅子。程式會從啟動目錄讀寫 `seats.json`。鏡頭角度改變時重新框選即可。
- 框選時按 `c` 可清空，接著按 Enter 可回到自動偵測。Esc 取消編輯。主畫面按 `p` 暫停或繼續、`v` 顯示或收合原有的虛擬溫控面板、`q` 離開。

### 入座時間怎麼算

程式用人物框下半部的位置估計是否落在座位範圍內，每人同時最多配對一席。同一追蹤 ID 連續配對 2 秒後顯示 **BUSY**，時間從首次配對開始算。這是位置估計，長時間站在椅前仍可能被判定入座。

人物消失或離開座位時顯示 **AWAY** 並凍結時間。同一 ID 在 10 秒內回到該席會接續計時。達到 10 秒後釋出座位，顯示 **OPEN**。換人或換座後重新計時。暫停與框選座位的時間均不計入。長時間遮擋若使模型重派人物 ID，程式也會視為新的一次入座。

## 跌倒辨識與通報

`fall_alert.py` 使用攝影機偵測、裁切並追蹤人物，再以跌倒分類模型搭配人物框比例與位移變化判定跌倒。觸發時會在終端機輸出時間、判定結果、信心度與估計傾角。按 `q` 離開。

安裝上述套件後，在同一資料夾執行以下指令。

```powershell
.\.venv\Scripts\python.exe fall_alert.py
```

## 其他偵測腳本

- `live_people.py` 可單獨測試人物追蹤。
- `webcam_detect.py` 可單獨測試即時椅子偵測，偵測 `chair`（COCO 類別編號 `56`）。

## 模型與資料來源

- `yolo11s.pt` 是專案內附的 Ultralytics YOLO11s 官方預訓練權重，供座位計時、人物追蹤與跌倒辨識使用。
- `yolov8n.pt` 是基於 COCO 資料集訓練的 Ultralytics YOLOv8n 官方預訓練權重，供椅子偵測使用。跌倒辨識找不到 `yolo11s.pt` 時也會改用此權重。
- `fall_classifier.pth` 是團隊在 Google Colab 自行訓練的 ResNet-18 跌倒分類權重。

YOLO 權重由 Ultralytics 提供，使用時請遵循相應的授權條款。訓練與測試用的公開樣本依各自來源的使用規範使用。本專案主要用於課程實作與技術展示。
