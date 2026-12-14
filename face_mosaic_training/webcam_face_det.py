import cv2
from ultralytics import YOLO

#馬賽克函式，(x1, y1)為左上座標，(x2, y2)為右下角座標。
def apply_mosaic(frame, x1, y1, x2, y2, block_size=15):
  h, w = frame.shape[:2] #取得影像的h, w，frame.shape為(高, 寬, 通道數)，[:2]表取前兩個值。

  #int()將座標(可能)是浮點數變為整數，min(w - 1, int(x1))取w-1和x1中較小的一個，max(0, min(w - 1, int(x1)))取0及min求出後較大的一個
  x1 = max(0, min(w - 1, int(x1)))
  y1 = max(0, min(h - 1, int(y1)))
  x2 = max(0, min(w, int(x2)))
  y2 = max(0, min(h, int(y2)))

#若框選的區域寬或高為0，則回傳原始畫面不做處理。
  if x2 <= x1 or y2 <= y1:
    return frame

  roi = frame[y1:y2, x1:x2] #從畫面擷取切出感興趣(人臉)的矩形區域。
  roi_h, roi_w = roi.shape[:2] #取得切出區域的寬與高。

  #將寬or高/blocksize作為每一個馬賽克的寬度。
  small_w = max(1, roi_w // block_size)
  small_h = max(1, roi_h // block_size)

  small = cv2.resize(roi, (small_w, small_h), interpolation=cv2.INTER_LINEAR) #將人臉區域依照/blocksize的寬縮小成極低解析度的small圖片。
  
  #將被縮小的小圖放大成一格一格的方框，形成馬賽克效果。
  mosaic_roi = cv2.resize(
      small, (roi_w, roi_h), interpolation=cv2.INTER_NEAREST
  )

  #將處理好的馬賽克區塊貼回原始frame的對應位置，並回傳。
  frame[y1:y2, x1:x2] = mosaic_roi
  return frame


def main():
  model_path = r"runs\face_det\exp17\weights\best.pt"
  model = YOLO(model_path)

  #攝影機設定。
  cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
  if not cap.isOpened():
    raise RuntimeError("無法開啟攝影機（裝置 0），請確認鏡頭是否被其他程式佔用。")

  conf_threshold = 0.5 #對於抓到人臉的信心度。
  enable_mosaic = False  # 馬賽克預設為關閉，改成True即可開啟馬賽克功能。

  print("攝影機已啟動，按 'm' 切換馬賽克，按 'q' 離開視窗。")

  while True: #無窮迴圈。

    #抓取最新畫面，若抓不到則停止此迴圈。
    ret, frame = cap.read()
    if not ret:
      break

    #將當前畫面frame送進YOLO進行預測。
    results = model.predict(
        source=frame,
        imgsz=640,
        conf=conf_threshold, #當信心值低於0.5則不框。
        device=0, #指定第0張GPU。
        verbose=False, #避免終端機大量output推論紀錄。
    )

    boxes = results[0].boxes
    face_count = 0 #初始化人臉計數器。

    if boxes is not None and len(boxes) > 0:  #至少偵測到一張人臉的情況下才進入內部處理。
      for box in boxes: #逐一檢查每一個偵測到的框。
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy() #因模型要在GPU運算，需先用.cpu()搬回 CPU 記憶體，再用.numpy()轉成一般NumPy數值。
        #將偵測到的信心值轉成float，並將人臉總數加一。
        conf = float(box.conf[0].cpu().numpy()) 
        face_count += 1

        #若enable_mosiac = true，則上馬賽克。
        if enable_mosaic:
          frame = apply_mosaic(frame, x1, y1, x2, y2, block_size=15)

        #在人臉周圍框出矩形外框。
        cv2.rectangle(
            frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2
        )

        cv2.putText(
            frame,
            f"Face {conf:.2f}", #在框的旁邊顯示信心值，.2f表示取小數點後第二位。
            (int(x1), max(20, int(y1) - 8)), #將信心值文字放在框上的8個像速點處。
            cv2.FONT_HERSHEY_SIMPLEX, #字形。
            0.6, #字體大小。
            (0, 255, 0), #字體顏色(綠)。
            2, #文字線條粗度。
        )

    mode_text = "MOSAIC: ON" if enable_mosaic else "DETECT ONLY"

    #於影像左上方顯示人臉數與是否啟用馬賽克功能。
    cv2.putText(
        frame,
        f"Faces: {face_count} | {mode_text}",
        (15, 30), #座標。
        cv2.FONT_HERSHEY_SIMPLEX, #字形。
        0.75, #字體大小。
        (0, 255, 255), #字體顏色(黃)
        2, #字體粗度。
    )

    cv2.imshow("YOLOv8 Realtime Face Detection", frame) #建立名為YOLOv8 Realtime Face Detection的視窗。
    key = cv2.waitKey(1) & 0xFF #每一毫秒刷新畫面。

    if key == ord("q"):
      break
    elif key == ord("m"):
      enable_mosaic = not enable_mosaic #切換狀態。

  #跳出迴圈後關閉所有視窗。
  cap.release()
  cv2.destroyAllWindows()


if __name__ == "__main__":
  main()