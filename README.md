# School Seat Time

`seat_finder.py` 使用同一支攝影機顯示餐廳人數、座位計時、整桌帶位狀態、虛擬冷氣與跌倒警示。

## 下載模型權重

`git clone` 後，請前往本專案的 [GitHub Releases](https://github.com/S1352030/school-seat-time/releases) 下載自訓模型權重並放到對應位置：

- `fall_classifier.pth`：使用 `--fall-method legacy` 或單獨執行 `fall_alert.py` 時放到專案根目錄（`school-seat-time/`）
- `best.pt`：放到 `face_mosaic/` 資料夾內（人臉馬賽克功能用）

融合模式使用 `fall-training` 分支的 `model2/pose_cog_fall_classifier.pth`。可用下列方式從分支取出權重，並保留既有檔案。

```powershell
git fetch origin fall-training
python -c "from pathlib import Path; import subprocess; data = subprocess.check_output(['git','show','FETCH_HEAD:model2/pose_cog_fall_classifier.pth']); p = Path('model2/pose_cog_fall_classifier.pth'); p.parent.mkdir(exist_ok=True); p.open('xb').write(data)"
```

> `yolo11s.pt` 和 `yolo11s-pose.pt` 為 Ultralytics 官方預訓練權重，首次使用且本機缺少檔案時會自動下載。

## 啟動

在 `school-seat-time` 資料夾開啟 PowerShell。第一次使用時，以 Python 3.10 以上版本建立環境並安裝套件。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

每次啟動執行以下指令。

```powershell
.\.venv\Scripts\python.exe seat_finder.py
```

## 畫面與操作

- 主畫面上方分別顯示個別座位計時狀態與可帶位桌數。右上角顯示模擬冷氣溫度，左下角顯示當下人數，包含走道上的人。
- **S2 BUSY P#7 00:03:12** 表示 2 號座位上的 7 號人物本次已坐 3 分 12 秒。短暫離席時會顯示倒數。人物編號是本次開啟程式期間的追蹤 ID。
- **AUTO** 依椅子位置建立座位。**FIXED** 依校正位置辨識座位，可處理開機時已被客人遮住的椅子。
- 主畫面按 `p` 暫停或繼續，按 `v` 顯示或收起冷氣控制視窗，按 `q` 或 Esc 離開。跌倒警示會出現在畫面中央，並在本機輸出通報。

自動冷氣分為 0 人（29°C）、1 人（28°C）及 2 人以上（26°C）。偵測人數持續落在同一檔滿 2 秒後，才切換模擬冷氣的設定溫度。

## 入座時間怎麼算

程式用人物框下半部的位置估計是否落在座位範圍內，每人同時最多配對一席。同一追蹤 ID 連續配對 2 秒後顯示 **BUSY**，時間從首次配對開始算。這是位置估計，長時間站在椅前仍可能被判定入座。

人物消失或離開座位時顯示 **AWAY** 並凍結時間。同一 ID 在 10 秒內回到該席會接續計時。達到 10 秒後結束該席計時並顯示 **OPEN**，整桌能否帶位請看 **Tables ready**。換人、換座或人物 ID 重派後，個人重新計時，同桌本次用餐紀錄持續保留。暫停與框選座位的時間均不計入。

## 校正座位與桌面

1. 固定鏡頭位置及解析度，在主畫面按 `s` 開啟校正。畫面會載入既有椅框，包含舊版只有座位的 `seats.json`。
2. 按 `t` 切到桌面模式，按 `[` 或 `]` 選桌號，拖曳框住該桌可放餐具的桌面。每桌使用一個框，避免與相鄰桌面重疊。
3. 在既有椅框內按滑鼠右鍵，將該席連到目前桌號。要加入新座位時，按 `s` 切到座位模式，選好桌號再拖框。依此設定每一桌及其座位。
4. Enter 儲存，Esc 取消。`x` 刪除目前桌面及其對應，保留椅框。`c` 清除全部框選，接著按 Enter 可回到自動辨識椅子。

校正預設存於專案根目錄的 `seats.json`。已有 `整合版/seats.json` 時會沿用該檔案，也可用 `--seats` 指定。每個椅框須連到已框選的桌面，每個桌面也須有座位。校正未完成或影像尺寸與校正不符時，畫面會提示重新校正並暫停桌面判定。儲存不同的校正會重新建立座位計時與桌位狀態。

## 整桌帶位

桌框和控制面板都會顯示桌號、帶位狀態和本幀餐具觀察，例如 `T1 HELD | Dishes 2`。餐具與單一桌框有交集且至少一半偵測框在桌內才會歸到該桌，跨桌或桌外的偵測會標記 `?`。

| 狀態 | 帶位處理 |
|---|---|
| **IN USE** | 同桌至少一席已確認入座。 |
| **HELD** | 暫離保留。客人回座時沿用本桌用餐紀錄。 |
| **CLEARING** | 已觀察到清桌線索，正在確認桌面持續可見、無人且無餐具。 |
| **CHECK** | 開機後尚未確認，或累計離席 5 分鐘後仍待人工確認。 |
| **READY** | 可帶位，計入 **Tables ready**。 |

開機及重新校正後，請先確認哪些桌可帶位。人工釋出時，現場確認整桌已離席且已整理，再按主畫面 `r`、輸入桌號數字、按 Enter，或用 Esc 取消。畫面無效、有人坐在該桌或可能在座、桌面被人物遮擋，或該桌仍偵測到餐具時，系統會擋下釋出。人工釋出會清除該桌本次用餐紀錄。

模型從權重的類別表取得餐具名稱。內附 `yolo11s.pt` 支援 `bowl`、`cup`、`fork`、`knife`、`spoon`。有 `plate` 或 `chopsticks` 類別的權重也會納入。餐具初始信心度門檻為 0.35，同桌連續觀察到餐具 2 秒才記為曾上餐。整桌離席後，單一桌面須觀察到靠近人物至少 1 秒，且靠近時仍可見原有餐具。人物離開後再連續 5 秒觀察到桌面可見、無人、無餐具，才自動釋出。超過 2 秒未收到下一幀、暫停、斷訊、歸屬不確定、餐具重現、回座或新的遮擋都會中斷淨空確認。未見上餐或缺少清桌線索的桌子須人工確認。

## 固定鏡頭影片驗收

使用與校正相同解析度的固定幀率影片，指定對應的校正檔。畫面模式保留人工操作，加入 `--headless` 可只輸出紀錄。

```powershell
.\.venv\Scripts\python.exe seat_finder.py --video clips\trial.mp4 --seats seats.json --table-log trial.jsonl
.\.venv\Scripts\python.exe -m unittest discover -v
```

`--table-log` 會建立新檔，記錄影片秒數、桌號、狀態與餐具觀察的變化，以及自動或人工釋出。人工標註每桌入座、離席、清桌完成與可帶位時間，對照紀錄統計誤釋出次數、清桌完成到自動釋出的秒數，以及離席後轉為 `CHECK` 的次數。用第一批影片調整信心度與淨空門檻，再用另一批影片驗收。未上餐暫離、同桌仍有人與短暫遮擋的片段須零誤釋出。若餐廳主要使用盤子、筷子或其他餐具，請先量測實拍辨識涵蓋率，再決定是否需要補標訓練資料。

## 跌倒辨識與通報

`seat_finder.py` 預設使用融合模式。`yolo11s-pose.pt` 取得骨架後，`model2` 根據人物影像和骨架特徵找出疑似跌倒。程式沿用既有的人物追蹤 ID，用軀幹傾角、人物框寬高比和短時間內的髖部下移，確認低姿勢是否持續。髖部快速下移、人物框變寬且分類分數高時，也能偵測畫面中傾角較小的跌倒。疑似時畫面標記 `Possible fall`，確認時顯示跌倒警示。

缺少融合權重時，程式會提示並改用骨架規則。權重在其他位置時可用 `--model2-weights` 指定。可用同一支固定幀率影片比較融合模式、骨架規則和舊版的漏報、誤報與出現警示的時間。

```powershell
.\.venv\Scripts\python.exe seat_finder.py --video clips\trial.mp4
.\.venv\Scripts\python.exe seat_finder.py --video clips\trial.mp4 --fall-method pose
.\.venv\Scripts\python.exe seat_finder.py --video clips\trial.mp4 --fall-method legacy
```

`fall_alert.py` 使用攝影機偵測、裁切並追蹤人物，再以跌倒分類模型搭配人物框比例與位移變化判定跌倒。觸發時會在終端機輸出時間、判定結果、信心度與估計傾角。按 `q` 離開。

安裝上述套件後，在同一資料夾執行以下指令。

```powershell
.\.venv\Scripts\python.exe fall_alert.py
```

## 其他偵測腳本

- `live_people.py` 可單獨測試人物追蹤。
- `webcam_detect.py` 可單獨測試即時椅子偵測，偵測 `chair`（COCO 類別編號 `56`）。

## 模型與資料來源

- `yolo11s.pt` Ultralytics YOLO11s 官方預訓練權重，供座位計時、人物追蹤與跌倒辨識使用。
- `yolo11s-pose.pt` Ultralytics YOLO11s Pose 官方預訓練權重，供骨架跌倒辨識使用。
- `model2/pose_cog_fall_classifier.pth` 來自團隊的 `fall-training` 分支，骨架與重心特徵編碼沿用 `fall-training-初始版本`。
- `fall_classifier.pth` 是團隊在 Google Colab 自行訓練的 ResNet-18 跌倒分類權重。

YOLO 權重由 Ultralytics 提供，使用時請遵循相應的授權條款。訓練與測試用的公開樣本依各自來源的使用規範使用。本專案主要用於課程實作與技術展示。
