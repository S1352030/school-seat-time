# School Seat Time

`seat_finder.py` 使用同一支攝影機顯示餐廳人數、座位計時、整桌帶位狀態、虛擬冷氣與跌倒警示。

## 下載模型權重

跌倒偵測需要 `fall-training` 分支的 `model2/pose_cog_fall_classifier.pth`。首次設定時，在專案根目錄執行以下指令取得權重。

```powershell
git fetch origin fall-training
python -c "from pathlib import Path; import subprocess; data = subprocess.check_output(['git','show','FETCH_HEAD:model2/pose_cog_fall_classifier.pth']); p = Path('model2/pose_cog_fall_classifier.pth'); p.parent.mkdir(exist_ok=True); p.open('xb').write(data)"
```

> `yolo11s.pt` 和 `yolo11s-pose.pt` 為 Ultralytics 官方預訓練權重，首次使用且本機缺少檔案時會自動下載。

若要使用人臉馬賽克，請從本專案的 [GitHub Releases](https://github.com/S1352030/school-seat-time/releases) 取得 `best.pt`，放到 `face_mosaic/`。也可用 `--face-weights` 指定檔案。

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

### GPU 加速

主畫面右上角的 `GPU | FPS` 或 `CPU | FPS` 顯示人物追蹤模型實際使用的裝置和處理速度。啟動時，終端機會列出顯卡名稱或使用 CPU 的原因。

若有 NVIDIA 顯卡卻看到 CPU，請先在同一個虛擬環境檢查 PyTorch。版本含 `+cpu` 表示目前套件沒有 CUDA 支援。

```powershell
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

在 Windows、Python 3.10、RTX 4060 Laptop GPU 且驅動支援 CUDA 13.0 的環境，可先關閉正在執行的程式，安裝以下版本後重新啟動。其他環境請依 [PyTorch 官方安裝選項](https://pytorch.org/get-started/locally/) 選擇相容版本。無 NVIDIA 顯卡時可繼續使用 CPU。

```powershell
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cu130 torch==2.14.1+cu130 torchvision==0.29.1+cu130
```

## 畫面與操作

- 主畫面上方分別顯示個別座位計時狀態與可帶位桌數。右上角顯示模擬冷氣溫度，左下角顯示當下人數，包含走道上的人。
- **S2 BUSY P#7 00:03:12** 表示 2 號座位上的 7 號人物本次已坐 3 分 12 秒。短暫離席時會顯示倒數。人物編號是本次開啟程式期間的追蹤 ID。
- **AUTO** 依椅子位置建立座位。**FIXED** 依校正位置辨識座位，可處理開機時已被客人遮住的椅子。
- **AUTO** 需要同一位置連續至少 3 幀、橫跨至少 0.4 秒偵測到椅子才建座。椅子信心度門檻為 0.50，貼近畫面底部且高度不足畫面 30% 的截斷框會被忽略。`Chairs` 是當幀通過篩選的椅框數，`Seats` 是已確認座位數。空椅消失 2 秒後移除，已入座者仍適用 10 秒暫離規則。若真實椅子只露出局部，可按 `s` 手動校正。
- 主畫面按 `p` 暫停或繼續，按 `v` 顯示或收起冷氣控制視窗，按 `q` 或 Esc 離開。跌倒警示會出現在畫面中央，並在本機輸出通報。
- 主畫面預設顯示人體骨架，按 `k` 可在下一幀隱藏或顯示，不影響跌倒判斷。綠線為軀幹，水藍線為人物左側肢體，橘線為右側。只繪製已配對追蹤 ID、信心度至少 0.45 且位於畫面內的關鍵點。

自動冷氣分為 0 人（29°C）、1 人（28°C）及 2 人以上（26°C）。偵測人數持續落在同一檔滿 2 秒後，才切換模擬冷氣的設定溫度。

## 人臉馬賽克

預設關閉，按主畫面的 `m` 切換。若要從第一幀就遮蔽，請用以下指令。

```powershell
.\.venv\Scripts\python.exe seat_finder.py --mosaic
```

- `Mosaic ON (2)` 表示當幀有兩個偵測框。程式沿用同一支攝影機，每幀以原圖偵測人臉，將框往四邊各擴大 15% 後在顯示副本上打馬賽克。座位、骨架與跌倒分類仍讀原圖。
- 暫停時也可以開啟遮罩，座位校正沿用相同的偵測框。暫停時關閉，主畫面的舊遮罩保留到下一幀。關閉期間不執行人臉推論。
- 指定 `--mosaic` 卻找不到權重時，程式會在開啟攝影機前停止。執行中模型載入或推論失敗時，會遮住整張底圖並顯示 `Mosaic ERROR`，修正問題後可關閉再開啟。**關閉會顯示原圖**。
- 側臉、遮擋與遠距人臉可能漏偵測。`Mosaic ON (0)` 表示沒有偵測到人臉，仍可能有人入鏡。馬賽克無法保證匿名，分享畫面前請逐段檢查。

可對同一段影片分別執行 `--video clips\trial.mp4 --headless` 及加上 `--mosaic` 的版本，比較耗時。移除 `--headless` 後，確認多人、邊界、暫停和校正畫面的遮罩位置。自動測試見 `test_face_mosaic.py`。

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

`yolo11s-pose.pt` 取得骨架後，`model2` 根據人物影像和骨架特徵找出疑似跌倒。程式沿用既有的人物追蹤 ID，用軀幹傾角、人物框寬高比和短時間內的髖部下移，確認低姿勢是否持續。髖部快速下移、人物框變寬且分類分數高時，也能偵測畫面中傾角較小的跌倒。疑似時畫面標記 `Possible fall`，確認時顯示跌倒警示。

融合權重預設讀取 `model2/pose_cog_fall_classifier.pth`。權重在其他位置時，可用 `--model2-weights` 指定。

- 人物框的百分比一律是當幀分類器輸出的跌倒機率。短暫降分時，融合規則可保留 0.18 秒的判斷依據，畫面仍顯示最新分數。沒有有效分數時顯示 `Pose unavailable`。
- 按 `k` 一起切換骨架、紅黃重心點、軀幹相對鉛直線的傾角（Torso）及可見膝關節的平均夾角（Knee）。角度單位為度，缺少關節時顯示 `--`。重心為可見關鍵點的加權估計。中文警示使用微軟正黑體、Noto Sans CJK、蘋方或黑體，缺字型時改顯示英文。
- 上方 FPS 是實際處理速度的平滑估計。姿態模型預設用 416 推論，CUDA 裝置採半精度。遠距或小人物可用 `--pose-size 640` 比對。人物、椅子與餐具仍共用每幀的 640 偵測，跌倒分類也逐幀更新。

### 比較兩種判斷方式

```powershell
.\.venv\Scripts\python.exe seat_finder.py --video clips\trial.mp4 --headless --fall-log falls.jsonl
```

`--fall-log` 新建 JSONL，逐一記錄有分數的追蹤 ID、來源秒數、當幀跌倒機率及兩套判斷。兩者共用同一組骨架與分類分數，只有 `fusion` 觸發警示。

| 欄位 | 判斷依據 | 可能的差異 |
|---|---|---|
| `fusion` | 0.50 以上搭配持續 0.10 秒的低姿勢，或符合快速下墜條件 | 直立高分可被擋下，快速下墜可提早通報。 |
| `five_frames` | 依組員的 `docs/seat_finder11.py`，連續五幀達 0.52，或達 0.35 且符合正面倒地的身高、寬高比、頭部及下肢條件 | 低幀率時需等更久，持續高分即使直立也可能觸發。 |

比對時按人物與事件統計首次確認時間、漏報和誤報，並另外核對無追蹤或無骨架的片段。影片回放不會發出蜂鳴聲。

## 其他偵測腳本

- `live_people.py` 可單獨測試人物追蹤。
- `webcam_detect.py` 可單獨測試即時椅子偵測，偵測 `chair`（COCO 類別編號 `56`）。

## 模型與資料來源

- `yolo11s.pt` Ultralytics YOLO11s 官方預訓練權重，供座位計時、人物追蹤與跌倒辨識使用。
- `yolo11s-pose.pt` Ultralytics YOLO11s Pose 官方預訓練權重，供骨架跌倒辨識使用。
- `model2/pose_cog_fall_classifier.pth` 來自團隊的 `fall-training` 分支，骨架與重心特徵編碼沿用 `fall-training-初始版本`。

YOLO 權重由 Ultralytics 提供，使用時請遵循相應的授權條款。訓練與測試用的公開樣本依各自來源的使用規範使用。本專案主要用於課程實作與技術展示。
