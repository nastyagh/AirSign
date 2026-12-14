import os
import cv2
import numpy as np

VIDEOS = ["fist_extra.mp4", "67_extra.mp4"]
OUTPUT_DIR = "dataset_raw"
FRAMES_PER_VIDEO = 120

os.makedirs(OUTPUT_DIR, exist_ok=True)

for video_name in VIDEOS:
    if not os.path.exists(video_name):
        print(f"[ОШИБКА] Файл {video_name} не найден.")
        continue

    cap = cv2.VideoCapture(video_name)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames < FRAMES_PER_VIDEO:
        indices = np.arange(total_frames)
    else:
        indices = np.linspace(0, total_frames - 1, FRAMES_PER_VIDEO, dtype=int)

    base = os.path.splitext(video_name)[0]
    prefix = base.replace("_extra", "") + "_ext"

    saved = 0
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            out_path = os.path.join(OUTPUT_DIR, f"{prefix}_{saved:03d}.jpg")
            cv2.imwrite(out_path, frame)
            saved += 1

    cap.release()
    print(f"[ГОТОВО] {video_name} -> сохранено {saved} кадров в {OUTPUT_DIR}/")
