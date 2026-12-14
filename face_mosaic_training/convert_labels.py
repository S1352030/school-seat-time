#資料前處理。
from pathlib import Path
from PIL import Image #讀取圖片並取得寬高尺寸。

base = Path(r"D:\face_mosaic\dataset")
img_exts = {".jpg", ".jpeg", ".png", ".webp"} #建立一個集合列出圖片副檔名。

for split in ["train", "val"]: #先處理train(訓練)，再處理val(驗證)。
    img_dir = base / "images" / split #組合出目前 split 對應的圖片資料夾路徑。
    lbl_dir = base / "labels" / split #組合出目前 split 對應的標註檔資料夾路徑。
    converted = 0 #計數器初始化，紀錄轉換成功的標註檔數。
    skipped = 0 #計數器初始化，紀錄找不到對應圖片而略過的標註檔數。

    for txt_path in lbl_dir.glob("*.txt"): #找出標註資料夾內.txt的檔案。
        img_path = None #宣告變數用來存放找到的圖片路徑。
        for ext in img_exts: #針對每種可能圖片副檔名進行比對。
            cand = img_dir / f"{txt_path.stem}{ext}"

            #若檢查到圖片檔案存在，將路徑存到 img_path。
            if cand.exists():
                img_path = cand
                break

        #若測試完所有副檔名都找不到圖片則略過並計數+1。
        if img_path is None:
            skipped += 1
            continue

        #取得圖片w, h。
        with Image.open(img_path) as im:
            w, h = im.size

        lines = txt_path.read_text(encoding="utf-8", errors="ignore").splitlines() #以 UTF-8 編碼讀取標註檔內容（遇到無法解碼字元則忽略），並按換行符號切成每一行的字串串列。
        new_lines = [] #建立空串列，用來存放轉換後的新標註行。
        for line in lines: #逐行處理原始標註內容。
            parts = line.strip().split() #去除前後空白後，以空白字元切割成欄位串列。
            if len(parts) < 5: #若欄位數少於5個則跳過。
                continue

            #取出最後 4 個欄位並轉成浮點數
            xmin, ymin, xmax, ymax = map(float, parts[-4:])
            cx = max(0.0, min(1.0, ((xmin + xmax) / 2.0) / w))
            cy = max(0.0, min(1.0, ((ymin + ymax) / 2.0) / h))
            bw = max(0.0, min(1.0, (xmax - xmin) / w))
            bh = max(0.0, min(1.0, (ymax - ymin) / h))

            if bw > 0 and bh > 0: #確保轉換後寬高大於0。
                new_lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}") #組合成 YOLO 格式字串

        #將轉換後的所有行用換行符號串接並寫回原 .txt 檔，若有內容則在尾端補上 \n，若無有效標註則寫入空字串。
        txt_path.write_text("\n".join(new_lines) + ("\n" if new_lines else ""), encoding="utf-8")
        converted += 1 #已轉換檔案計數+1。

    print(f"{split}: 轉換 {converted} 個標註檔，略過 {skipped} 個")