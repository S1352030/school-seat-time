from pathlib import Path
import shutil

base = Path(r"D:\face_mosaic\dataset")
src_labels = base / "2"
img_exts = {".jpg", ".jpeg", ".png", ".webp"}

for split in ["train", "val"]:
    img_dir = base / "images" / split
    dst_dir = base / "labels" / split
    dst_dir.mkdir(parents=True, exist_ok=True)

    if not img_dir.exists():
        print(f"找不到圖片資料夾：{img_dir}")
        continue

    moved = 0
    for img_path in img_dir.iterdir():
        if img_path.is_file() and img_path.suffix.lower() in img_exts:
            txt_path = src_labels / f"{img_path.stem}.txt"
            if txt_path.exists():
                shutil.move(str(txt_path), str(dst_dir / txt_path.name))
                moved += 1

    print(f"{split} 完成，共搬移 {moved} 個標註檔")