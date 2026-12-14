import os
import glob
import urllib.request
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

IMAGES_DIR = "dataset_raw"
CLASSES = ["palm", "fist", "like", "ok", "peace", "67"]
PADDING = 0.055
MODEL_FILE = "hand_landmarker.task"

if not os.path.exists(MODEL_FILE):
    url = "https://googleapis.com"
    urllib.request.urlretrieve(url, MODEL_FILE)

with open(os.path.join(IMAGES_DIR, "classes.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(CLASSES))

base_options = python.BaseOptions(model_asset_path=MODEL_FILE)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=2,
    min_hand_detection_confidence=0.40
)
detector = vision.HandLandmarker.create_from_options(options)

images = sorted(glob.glob(os.path.join(IMAGES_DIR, "*.jpg")))
labeled_count = 0
skipped_existing = 0
skipped_bad_67 = 0

for img_path in images:
    txt_path = os.path.splitext(img_path)[0] + ".txt"
    if os.path.exists(txt_path):
        skipped_existing += 1
        continue

    fname = os.path.basename(img_path)
    prefix = fname.split("_")[0]
    if prefix not in CLASSES:
        continue

    cls_id = CLASSES.index(prefix)
    mp_image = mp.Image.create_from_file(img_path)
    res = detector.detect(mp_image)

    if res.hand_landmarks:
        if prefix == "67" and len(res.hand_landmarks) < 2:
            skipped_bad_67 += 1
            continue

        xs, ys = [], []
        hands_to_use = res.hand_landmarks if prefix == "67" else [res.hand_landmarks[0]]

        for hand_lms in hands_to_use:
            for lm in hand_lms:
                xs.append(lm.x)
                ys.append(lm.y)

        x_min = max(0.0, min(xs) - PADDING)
        x_max = min(1.0, max(xs) + PADDING)
        y_min = max(0.0, min(ys) - PADDING)
        y_max = min(1.0, max(ys) + PADDING)

        xc = (x_min + x_max) / 2
        yc = (y_min + y_max) / 2
        bw = x_max - x_min
        bh = y_max - y_min

        with open(txt_path, "w") as f:
            f.write(f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n")
        labeled_count += 1

print(f"[ГОТОВО] Новых размечено: {labeled_count} | Пропущено старых: {skipped_existing} | Отсеяно неполных '67': {skipped_bad_67}")
