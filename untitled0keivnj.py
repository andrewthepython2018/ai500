import os
import urllib.request
from pathlib import Path

import cv2
import numpy as np

# ===================== НАСТРОЙКИ МОДЕЛИ YOLO =====================

MODEL_DIR = Path("models_yolo")
MODEL_DIR.mkdir(exist_ok=True)

CFG_PATH = MODEL_DIR / "yolov3-tiny.cfg"
WEIGHTS_PATH = MODEL_DIR / "yolov3-tiny.weights"
NAMES_PATH = MODEL_DIR / "coco.names"

URL_CFG = "https://raw.githubusercontent.com/pjreddie/darknet/master/cfg/yolov3-tiny.cfg"
URL_WEIGHTS = "https://pjreddie.com/media/files/yolov3-tiny.weights"
URL_NAMES = "https://raw.githubusercontent.com/pjreddie/darknet/master/data/coco.names"


def download_if_not_exists(path: Path, url: str):
    if not path.exists():
        print(f"[INFO] Скачиваю {path.name} ...")
        urllib.request.urlretrieve(url, str(path))
        print(f"[INFO] Файл {path.name} загружен.")


# Скачиваем файлы при необходимости
download_if_not_exists(CFG_PATH, URL_CFG)
download_if_not_exists(WEIGHTS_PATH, URL_WEIGHTS)
download_if_not_exists(NAMES_PATH, URL_NAMES)

# Загружаем имена классов
with open(NAMES_PATH, "r") as f:
    CLASS_NAMES = [c.strip() for c in f.readlines()]

PERSON_CLASS_ID = 0  # в COCO класс "person" имеет id = 0

# Загружаем сеть YOLO
print("[INFO] Загружаю сеть YOLOv3-tiny...")
net = cv2.dnn.readNetFromDarknet(str(CFG_PATH), str(WEIGHTS_PATH))
# Если есть GPU и OpenCV с CUDA – можно включить:
# net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
# net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)

layer_names = net.getLayerNames()
output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers().flatten()]

print("[INFO] Модель загружена.")

# ===================== ЗАПУСК КАМЕРЫ =====================

cap = cv2.VideoCapture(1)
if not cap.isOpened():
    print("Не удалось открыть камеру")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        print("Кадр не получен")
        break

    # Аккуратно уменьшаем размер, НЕ искажая пропорции
    frame = cv2.resize(frame, (640, 480))
    (h, w) = frame.shape[:2]

    # ===================== 1. YOLO: детекция людей =====================

    blob = cv2.dnn.blobFromImage(
        frame,
        scalefactor=1 / 255.0,
        size=(416, 416),
        swapRB=True,
        crop=False
    )
    net.setInput(blob)
    layer_outputs = net.forward(output_layers)

    boxes = []
    confidences = []
    class_ids = []

    for output in layer_outputs:
        for detection in output:
            scores = detection[5:]
            class_id = int(np.argmax(scores))
            confidence = scores[class_id]

            if confidence > 0.4:  # порог уверенности
                # координаты бокса в долях
                center_x = int(detection[0] * w)
                center_y = int(detection[1] * h)
                bw = int(detection[2] * w)
                bh = int(detection[3] * h)

                x = int(center_x - bw / 2)
                y = int(center_y - bh / 2)

                boxes.append([x, y, bw, bh])
                confidences.append(float(confidence))
                class_ids.append(class_id)

    # Non-maximum suppression
    idxs = cv2.dnn.NMSBoxes(boxes, confidences, score_threshold=0.4, nms_threshold=0.4)

    people_count = 0
    frame_det = frame.copy()

    if len(idxs) > 0:
        for i in idxs.flatten():
            if class_ids[i] != PERSON_CLASS_ID:
                continue

            people_count += 1
            x, y, bw, bh = boxes[i]
            x2, y2 = x + bw, y + bh

            cv2.rectangle(frame_det, (x, y), (x2, y2), (0, 0, 255), 2)
            label = f"{CLASS_NAMES[class_ids[i]]} {confidences[i]*100:.1f}%"
            cv2.putText(frame_det, label, (x, y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (0, 0, 255), 1, cv2.LINE_AA)

    # ===================== 2. Анализ зелёных участков =====================

    hsv = cv2.cvtColor(frame_det, cv2.COLOR_BGR2HSV)

    lower_green = np.array([35, 40, 40])
    upper_green = np.array([85, 255, 255])

    mask_green = cv2.inRange(hsv, lower_green, upper_green)

    kernel = np.ones((5, 5), np.uint8)
    mask_green = cv2.morphologyEx(mask_green, cv2.MORPH_OPEN, kernel)
    mask_green = cv2.morphologyEx(mask_green, cv2.MORPH_CLOSE, kernel)

    total_pixels = frame_det.shape[0] * frame_det.shape[1]
    green_pixels = cv2.countNonZero(mask_green)
    green_percent = (green_pixels / total_pixels) * 100 if total_pixels > 0 else 0
    health_index = min(100, int(green_percent * 1.2))

    green_overlay = frame_det.copy()
    green_overlay[mask_green > 0] = (0, 255, 0)

    alpha = 0.4
    frame_overlay = cv2.addWeighted(green_overlay, alpha, frame_det, 1 - alpha, 0)

    # ===================== 3. Тепловая карта по pseudo-ExG =====================

    b, g, r = cv2.split(frame_det)
    exg = 2 * g.astype("int16") - r.astype("int16") - b.astype("int16")

    exg_norm = cv2.normalize(exg, None, 0, 255, cv2.NORM_MINMAX)
    exg_norm = exg_norm.astype("uint8")

    heatmap = cv2.applyColorMap(exg_norm, cv2.COLORMAP_JET)
    heatmap = cv2.GaussianBlur(heatmap, (5, 5), 0)

    cv2.putText(heatmap, "Field heatmap",
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (255, 255, 255), 1, cv2.LINE_AA)

    # ===================== 4. Инфоплашка и вывод =====================

    cv2.rectangle(frame_overlay, (0, 0), (w, 60), (0, 0, 0), -1)

    text1 = f"People (YOLO): {people_count}"
    text2 = f"Green area: {green_percent:5.1f}%"
    text3 = f"Health index: {health_index:3d}/100"

    cv2.putText(frame_overlay, "AgroScope",
                (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(frame_overlay, text1, (10, 45),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(frame_overlay, text2, (260, 45),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (0, 255, 0), 1, cv2.LINE_AA)
    cv2.putText(frame_overlay, text3, (480, 45),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (0, 200, 255), 1, cv2.LINE_AA)

    cv2.imshow("AgroScope: people & field analysis", frame_overlay)
    cv2.imshow("AgroScope: field heatmap", heatmap)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q') or key == 27:
        break

cap.release()
cv2.destroyAllWindows()
