import cv2
import numpy as np
from collections import deque
import math
import csv
import tkinter as tk
from tkinter import messagebox, filedialog, ttk
import tkintermapview
import itertools
from scipy.interpolate import splprep, splev
import requests
import sys
from PIL import ImageFont, ImageDraw, Image, ImageTk
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from pathlib import Path


# -------------------- ОБЩИЕ НАСТРОЙКИ --------------------

OPENWEATHER_API_KEY = "eb2ce5d225925bd5fe01beef735db49c"
VIDEO_PATH = "1.mp4"

# -------------------- ГЛАВНОЕ ОКНО --------------------

root = tk.Tk()
root.title("Drone Navigation")
root.geometry("1700x900")
root.configure(bg='#2b2b2b')

notebook = ttk.Notebook(root)
notebook.pack(fill=tk.BOTH, expand=True)

# -------------------- ВКЛАДКА КАРТЫ --------------------

planner_frame = tk.Frame(notebook, bg="#2b2b2b")
notebook.add(planner_frame, text="Планирование миссии")

# Глобальные переменные маршрута
waypoints, markers = [], []
path_line = None
mission_distance = tk.StringVar(value="Дистанция: 0.00 км")
pogoda_info = tk.StringVar(value="Погода: не загружена")
color_fill, color_border = "#ff5500", "#000000"

# Левая панель управления
sidebar = tk.Frame(planner_frame, width=300, bg="#1e1e1e")
sidebar.pack(side=tk.LEFT, fill=tk.Y, padx=10, pady=10)

# Радиус поворота
radius_label = tk.Label(sidebar, text="Радиус поворота (м):", bg="#1e1e1e", fg="white")
radius_label.pack(anchor="w", padx=10, pady=(20,0))
radius_entry = tk.Entry(sidebar)
radius_entry.insert(0, "20")
radius_entry.pack(fill="x", padx=10, pady=5)

# Новые поля: скорость и высота
speed_label = tk.Label(sidebar, text="Скорость (м/с):", bg="#1e1e1e", fg="white")
speed_label.pack(anchor="w", padx=10)
speed_entry = tk.Entry(sidebar)
speed_entry.insert(0, "10")
speed_entry.pack(fill="x", padx=10, pady=5)

altitude_label = tk.Label(sidebar, text="Высота (м):", bg="#1e1e1e", fg="white")
altitude_label.pack(anchor="w", padx=10)
altitude_entry = tk.Entry(sidebar)
altitude_entry.insert(0, "100")
altitude_entry.pack(fill="x", padx=10, pady=5)

distance_label = tk.Label(sidebar, textvariable=mission_distance, bg="#1e1e1e", fg="#00ffaa", font=("Arial", 12))
distance_label.pack(pady=10)

btn_style = {"font": ("Arial", 12), "bg": "#444444", "fg": "#ffffff",
             "activebackground": "#666666", "activeforeground": "#ffffff", "relief": "groove", "bd": 2}

# все функции маршрута (без изменений)

def add_waypoint():
    lat, lon = map_widget.get_position()
    waypoints.append((lat, lon))
    marker = map_widget.set_marker(lat, lon, text=f"P{len(waypoints)}", text_color="white",
                                    marker_color_circle=color_fill, marker_color_outside=color_border)
    markers.append(marker)
    redraw_path()

def remove_last_waypoint():
    if waypoints:
        waypoints.pop()
        marker = markers.pop()
        marker.delete()
        redraw_path()

def redraw_path():
    global path_line
    if path_line: path_line.delete()
    try:
        radius_m = float(radius_entry.get())
        speed_m = float(speed_entry.get())
        altitude_m = float(altitude_entry.get())
    except:
        radius_m, speed_m, altitude_m = 20, 10, 100
    # теперь s_value учитывает все три параметра (можно доработать)
    s_value = (radius_m + speed_m + altitude_m/5) / 300000.0

    if len(waypoints) >= 3:
        lat, lon = zip(*waypoints)
        try:
            k_val = 3 if len(waypoints) > 3 else 2
            tck, _ = splprep([lat, lon], s=s_value, k=k_val)
            unew = np.linspace(0, 1, 300)
            lat_smooth, lon_smooth = splev(unew, tck)
            smooth_path = list(zip(lat_smooth, lon_smooth))
            path_line = map_widget.set_path(smooth_path, color="#ffaa00", width=4)
        except:
            path_line = map_widget.set_path(waypoints, color="#ffaa00", width=4)
    elif len(waypoints) == 2:
        path_line = map_widget.set_path(waypoints, color="#ffaa00", width=4)
    mission_distance.set(f"Дистанция: {calculate_total_distance():.2f} км")

def haversine(coord1, coord2):
    R = 6371
    lat1, lon1 = coord1
    lat2, lon2 = coord2
    phi1, phi2 = map(math.radians, [lat1, lat2])
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi/2)**2 + math.cos(phi1)*math.cos(phi2)*math.sin(dlambda/2)**2
    return 2 * R * math.asin(math.sqrt(a))

def calculate_total_distance():
    return sum(haversine(waypoints[i], waypoints[i+1]) for i in range(len(waypoints)-1)) if len(waypoints) > 1 else 0

def save_mission():
    filename = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV files", "*.csv")])
    if filename:
        with open(filename, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Latitude", "Longitude"])
            writer.writerows(waypoints)
        messagebox.showinfo("Сохранено", f"Маршрут сохранён в {filename}")

def load_mission():
    filename = filedialog.askopenfilename(filetypes=[("CSV files", "*.csv")])
    if filename:
        try:
            with open(filename, "r") as f:
                reader = csv.reader(f)
                next(reader)
                loaded_points = [(float(row[0]), float(row[1])) for row in reader]
            for marker in markers: marker.delete()
            markers.clear()
            waypoints.clear()
            for i, point in enumerate(loaded_points):
                waypoints.append(point)
                marker = map_widget.set_marker(point[0], point[1], text=f"P{i+1}", text_color="white",
                                               marker_color_circle=color_fill, marker_color_outside=color_border)
                markers.append(marker)
            redraw_path()
        except Exception as e:
            messagebox.showerror("Ошибка", str(e))

def optimize_route():
    if len(waypoints) < 2: return
    best_order, best_distance = None, float('inf')
    for perm in itertools.permutations(waypoints):
        dist = sum(haversine(perm[i], perm[i+1]) for i in range(len(perm)-1))
        if dist < best_distance:
            best_distance, best_order = dist, perm
    for marker in markers: marker.delete()
    markers.clear(); waypoints.clear()
    for i, point in enumerate(best_order):
        waypoints.append(point)
        marker = map_widget.set_marker(point[0], point[1], text=f"P{i+1}", text_color="white",
                                       marker_color_circle=color_fill, marker_color_outside=color_border)
        markers.append(marker)
    redraw_path()

def load_weather():
    if not waypoints: return
    lat, lon = waypoints[0]
    url = f"https://api.openweathermap.org/data/2.5/weather?lat={lat}&lon={lon}&units=metric&lang=ru&appid={OPENWEATHER_API_KEY}"
    try:
        data = requests.get(url).json()
        temp, wind, clouds = data["main"]["temp"], data["wind"]["speed"], data["clouds"]["all"]
        pogoda_info.set(f"Темп: {temp}°C  |  Ветер: {wind} м/с  |  Облака: {clouds}%")
    except:
        pogoda_info.set("Ошибка загрузки погоды")

tk.Button(sidebar, text="Добавить точку (Space)", command=add_waypoint, **btn_style).pack(fill="x", padx=10, pady=5)
tk.Button(sidebar, text="Удалить последнюю", command=remove_last_waypoint, **btn_style).pack(fill="x", padx=10, pady=5)
tk.Button(sidebar, text="Оптимизировать маршрут", command=optimize_route, **btn_style).pack(fill="x", padx=10, pady=5)
tk.Button(sidebar, text="Сохранить маршрут", command=save_mission, **btn_style).pack(fill="x", padx=10, pady=5)
tk.Button(sidebar, text="Загрузить маршрут", command=load_mission, **btn_style).pack(fill="x", padx=10, pady=5)
tk.Button(sidebar, text="Загрузить погоду", command=load_weather, **btn_style).pack(fill="x", padx=10, pady=5)

weather_frame = tk.Frame(sidebar, bg="#1e1e1e")
weather_frame.pack(fill="x", padx=10, pady=20)
tk.Label(weather_frame, text="Погода", bg="#1e1e1e", fg="#00ffaa", font=("Arial", 12, "bold")).pack(anchor="w")
tk.Label(weather_frame, textvariable=pogoda_info, bg="#1e1e1e", fg="#00ffaa", wraplength=250, justify="left").pack(anchor="w", pady=5)

map_widget = tkintermapview.TkinterMapView(planner_frame, width=1350, height=850, corner_radius=0)
map_widget.pack(side=tk.RIGHT, fill="both", expand=True, padx=10, pady=10)
map_widget.set_position(55.751244, 37.618423)
map_widget.set_zoom(5)

# Добавляем центральную метку (прицел)
center_marker = map_widget.set_marker(*map_widget.get_position(), text="+", text_color="red")

def update_center_marker():
    lat, lon = map_widget.get_position()
    center_marker.set_position(lat, lon)

# Привязываем обновление центра при каждом добавлении точки
def add_waypoint():
    lat, lon = map_widget.get_position()
    waypoints.append((lat, lon))
    marker = map_widget.set_marker(lat, lon, text=f"P{len(waypoints)}", text_color="white", marker_color_circle=color_fill, marker_color_outside=color_border)
    markers.append(marker)
    redraw_path()
    update_center_marker()

# Обновляем маркер центра при любом движении карты
def periodic_update():
    update_center_marker()
    root.after(300, periodic_update)

# Запускаем обновление центра
periodic_update()


planner_frame.bind_all("<space>", lambda e: add_waypoint())

# -------------------- ВИДЕО АНАЛИЗАТОР --------------------

# Настройки YOLOv3-tiny
MODEL_DIR = Path("models_yolo")
CFG_PATH = MODEL_DIR / "yolov3-tiny.cfg"
WEIGHTS_PATH = MODEL_DIR / "yolov3-tiny.weights"
NAMES_PATH = MODEL_DIR / "coco.names"

# Загружаем имена классов COCO
with open(NAMES_PATH, "r") as f:
    CLASS_NAMES = [c.strip() for c in f.readlines()]

print("[INFO] Загружаю сеть YOLOv3-tiny...")
net = cv2.dnn.readNetFromDarknet(str(CFG_PATH), str(WEIGHTS_PATH))
# Если будешь использовать CUDA:
# net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
# net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)

layer_names = net.getLayerNames()
output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers().flatten()]

print("[INFO] Модель YOLO загружена.")

# --- Вкладка с видеоанализом ---

video_frame = tk.Frame(notebook, bg="#2b2b2b")
notebook.add(video_frame, text="Видеоанализ полёта")

# Левый контейнер: два окна друг над другом
left_video_container = tk.Frame(video_frame, bg="#2b2b2b")
left_video_container.pack(side=tk.LEFT, padx=20, pady=20)

# Верхнее окно – основное изображение (люди + зелень + EXG)
video_label_main = tk.Label(left_video_container)
video_label_main.pack(pady=(0, 10))

# Нижнее окно – тепловая карта EXG
video_label_heatmap = tk.Label(left_video_container)
video_label_heatmap.pack()

# Справа – график курса
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

fig, ax = plt.subplots(figsize=(5, 3))
angle_plot, = ax.plot([], [], linewidth=2.5)
ax.set_title("Изменение курса (градусы)", color='white')
ax.tick_params(axis='x', colors='white')
ax.tick_params(axis='y', colors='white')
for spine in ax.spines.values():
    spine.set_color('white')
fig.patch.set_facecolor('#2b2b2b')
ax.set_facecolor('#2b2b2b')
ax.set_ylim(-180, 180)
ax.set_xlim(0, 100)

canvas = FigureCanvasTkAgg(fig, master=video_frame)
canvas.get_tk_widget().pack(side=tk.RIGHT, padx=20, pady=20)

frame_counter = 0

# Контейнер под текст состояния ниже графика и видео
status_var = tk.StringVar()
status_var.set("Ожидание старта анализа...")

status_label = tk.Label(video_frame, textvariable=status_var, font=("Arial", 11), fg="white", bg="#2b2b2b")
status_label.pack(side=tk.BOTTOM, fill=tk.X, padx=10, pady=10)

def video_loop():
    global cap, old_gray, p0, angle_history, full_angle_series, frame_counter

    ret, frame = cap.read()
    if not ret or frame is None:
        video_frame.after(200, video_loop)
        return

    # Приводим кадр к единому размеру
    frame = cv2.resize(frame, (640, 360))
    frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # ---------- 1. Оптический поток и курс ----------
    stabilization_command = 0.0
    points_count = 0

    if p0 is not None:
        p1, st, err = cv2.calcOpticalFlowPyrLK(
            old_gray, frame_gray, p0, None,
            winSize=(15, 15),
            maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03)
        )

        if p1 is not None and st is not None:
            good_new = p1[st == 1]
            good_old = p0[st == 1]
            points_count = len(good_new)

            if points_count > 0:
                dx = np.mean(good_new[:, 0] - good_old[:, 0])
                dy = np.mean(good_new[:, 1] - good_old[:, 1])

                angle_deg = math.degrees(math.atan2(-dy, dx))
                angle_history.append(angle_deg)
                smoothed_angle = np.mean(angle_history)
                full_angle_series.append(smoothed_angle)

                # Простая П-регуляция курса
                desired_angle = 0.0
                error = desired_angle - smoothed_angle
                Kp = 0.5
                stabilization_command = max(min(Kp * error, 100), -100)

                # Рисуем стрелку курса на кадре
                h, w = frame.shape[:2]
                center = (w // 2, h // 2)
                length = 60
                tip = (
                    int(center[0] + length * math.cos(math.radians(smoothed_angle))),
                    int(center[1] - length * math.sin(math.radians(smoothed_angle)))
                )
                cv2.arrowedLine(frame, center, tip, (0, 255, 255), 3, tipLength=0.3)

                # Обновляем график курса
                frame_counter += 1
                if frame_counter % 3 == 0:
                    angle_plot.set_data(range(len(full_angle_series)), full_angle_series)
                    ax.set_xlim(0, max(100, len(full_angle_series)))
                    canvas.draw()

    # ---------- 2. YOLO: люди + машины ----------
    people_count = 0
    frame_det = frame.copy()
    (h, w) = frame_det.shape[:2]

    blob = cv2.dnn.blobFromImage(
        frame_det,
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
            confidence = float(scores[class_id])

            if confidence > 0.5:
                center_x = int(detection[0] * w)
                center_y = int(detection[1] * h)
                width = int(detection[2] * w)
                height = int(detection[3] * h)

                x = int(center_x - width / 2)
                y = int(center_y - height / 2)

                boxes.append([x, y, width, height])
                confidences.append(confidence)
                class_ids.append(class_id)

    idxs = cv2.dnn.NMSBoxes(boxes, confidences, 0.5, 0.4)

    if len(idxs) > 0:
        for i in idxs.flatten():
            x, y, w_box, h_box = boxes[i]
            class_name = CLASS_NAMES[class_ids[i]]

            if class_name == "person":
                people_count += 1

            if class_name in ("person", "car"):
                cv2.rectangle(frame_det, (x, y), (x + w_box, y + h_box), (0, 0, 255), 2)
                label = f"{class_name} {confidences[i]*100:.1f}%"
                cv2.putText(frame_det, label, (x, y - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (0, 0, 255), 1, cv2.LINE_AA)

    # ---------- 3. Анализ зелёных участков ----------
    hsv = cv2.cvtColor(frame_det, cv2.COLOR_BGR2HSV)
    lower_green = np.array([35, 40, 40])
    upper_green = np.array([85, 255, 255])

    mask_green = cv2.inRange(hsv, lower_green, upper_green)
    kernel = np.ones((5, 5), np.uint8)
    mask_green = cv2.morphologyEx(mask_green, cv2.MORPH_OPEN, kernel)
    mask_green = cv2.morphologyEx(mask_green, cv2.MORPH_CLOSE, kernel)

    total_pixels = frame_det.shape[0] * frame_det.shape[1]
    green_pixels = cv2.countNonZero(mask_green)
    green_percent = (green_pixels / total_pixels) * 100 if total_pixels > 0 else 0.0
    health_index = min(100, int(green_percent * 1.2))

    green_overlay = frame_det.copy()
    green_overlay[mask_green > 0] = (0, 255, 0)

    alpha = 0.4
    frame_overlay = cv2.addWeighted(green_overlay, alpha, frame_det, 1 - alpha, 0)

    # ---------- 4. EXG + тепловая карта (нижнее окно) ----------
    b, g, r = cv2.split(frame_det)
    exg = 2 * g.astype("int16") - r.astype("int16") - b.astype("int16")

    exg_norm = cv2.normalize(exg, None, 0, 255, cv2.NORM_MINMAX)
    exg_norm = exg_norm.astype("uint8")

    heatmap = cv2.applyColorMap(exg_norm, cv2.COLORMAP_JET)
    heatmap = cv2.GaussianBlur(heatmap, (5, 5), 0)
    cv2.putText(heatmap, "Field heatmap (EXG)",
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (255, 255, 255), 1, cv2.LINE_AA)

    # ---------- 5. Инфопанель на верхнем кадре ----------
    h, w = frame_overlay.shape[:2]
    cv2.rectangle(frame_overlay, (0, 0), (w, 60), (0, 0, 0), -1)

    text1 = f"People: {people_count}"
    text2 = f"Green area: {green_percent:5.1f}%"
    text3 = f"Health index: {health_index:3d}/100"

    cv2.putText(frame_overlay, "AgroScope Analyzer",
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

    # ---------- 6. Подготовка к следующему кадру ----------
    old_gray = frame_gray.copy()
    p0 = cv2.goodFeaturesToTrack(old_gray, mask=None,
                                 maxCorners=80, qualityLevel=0.3,
                                 minDistance=7, blockSize=7)

    # ---------- 7. Вывод в Tkinter: два окна ----------
    frame_tk_main = ImageTk.PhotoImage(
        image=Image.fromarray(cv2.cvtColor(frame_overlay, cv2.COLOR_BGR2RGB))
    )
    video_label_main.configure(image=frame_tk_main)
    video_label_main.image = frame_tk_main

    frame_tk_heat = ImageTk.PhotoImage(
        image=Image.fromarray(cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB))
    )
    video_label_heatmap.configure(image=frame_tk_heat)
    video_label_heatmap.image = frame_tk_heat

    # ---------- 8. Строка состояния ----------
    status_var.set(
    f"Стабилизация: {stabilization_command:.1f}% | Точек: {points_count}\n"
    f"Людей: {people_count} | Зелёная площадь: {green_percent:4.1f}%"
)


    video_frame.after(15, video_loop)



def start_video_analyzer():
    global cap, old_gray, p0, angle_history, full_angle_series, frame_counter
    # cap = cv2.VideoCapture(VIDEO_PATH)
    cap = cv2.VideoCapture(1)
    ret, old_frame = cap.read()
    if not ret:
        messagebox.showerror("Ошибка", "Не удалось открыть видео.")
        return

    old_frame = cv2.resize(old_frame, (640, 360))
    old_gray = cv2.cvtColor(old_frame, cv2.COLOR_BGR2GRAY)
    p0 = cv2.goodFeaturesToTrack(old_gray, mask=None, maxCorners=80, qualityLevel=0.3, minDistance=7, blockSize=7)
# %%
    angle_history = deque(maxlen=20)

    full_angle_series = []
    frame_counter = 0
    video_loop()

btn_video = tk.Button(video_frame, text="Запустить видеоанализ", command=start_video_analyzer, font=("Arial", 12), bg="#444444", fg="#ffffff")
btn_video.pack(pady=20)

root.mainloop()
