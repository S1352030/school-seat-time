from ultralytics import YOLO


def on_train_batch_end(trainer): #跑完每一個batch就更新同一行進度百分比。
    total = len(trainer.train_loader) #就搋當下epoch有幾個batch。
    batch_idx = getattr(trainer, "batch", getattr(trainer, "batch_i", None)) #取得目前跑到第幾個 batch。
    if total > 0 and batch_idx is not None: #安全檢查，當總batch數>0，且目前batch的編號不是空的才印在畫面上。
        current = batch_idx + 1
        pct = current / total * 100
        epoch_num = trainer.epoch + 1
        epochs_total = trainer.epochs
        print(
            f"\rEpoch {epoch_num}/{epochs_total}: {pct:5.1f}% ({current}/{total})",
            end="",
            flush=True,
        )


def main():
    model = YOLO("yolov8n.pt") #載入 YOLOv8n 預訓練權重。
    model.add_callback("on_train_batch_end", on_train_batch_end)
    model.train(
        data="face.yaml", #指定資料集設定檔。
        epochs=10, #訓練跑10輪。
        imgsz=640, #統一將照片尺寸縮放到640*640像素。
        batch=16, #每次給model16張圖片一起算梯度並更新權重。
        device=0,
        workers=2, #用 2 個背景執行緒幫忙載入與處理訓練資料。
        project="runs/face_det", #訓練紀錄、權重（best.pt、last.pt）與圖表會存放在 runs/face_det/exp1 資料夾底下
        name="exp1",
    )


if __name__ == "__main__":
    main()