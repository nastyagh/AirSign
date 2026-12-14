import os
import glob
import random
import shutil

RAW_DIR = "dataset_raw"
OUT_DIR = "dataset"
CLASSES = ["palm", "fist", "like", "ok", "peace", "67"]
VAL_SPLIT = 0.2

if os.path.exists(OUT_DIR):
    shutil.rmtree(OUT_DIR)

for split in ["train", "val"]:
    os.makedirs(os.path.join(OUT_DIR, split, "images"), exist_ok=True)
    os.makedirs(os.path.join(OUT_DIR, split, "labels"), exist_ok=True)

labeled_pairs = []
for txt_path in glob.glob(os.path.join(RAW_DIR, "*.txt")):
    if os.path.basename(txt_path) == "classes.txt":
        continue
    img_path = os.path.splitext(txt_path)[0] + ".jpg"
    if os.path.exists(img_path):
        labeled_pairs.append((img_path, txt_path))

random.seed(42)
random.shuffle(labeled_pairs)

val_count = int(len(labeled_pairs) * VAL_SPLIT)
val_pairs = labeled_pairs[:val_count]
train_pairs = labeled_pairs[val_count:]

def copy_pairs(pairs, split):
    for img_p, txt_p in pairs:
        shutil.copy(img_p, os.path.join(OUT_DIR, split, "images", os.path.basename(img_p)))
        shutil.copy(txt_p, os.path.join(OUT_DIR, split, "labels", os.path.basename(txt_p)))

copy_pairs(train_pairs, "train")
copy_pairs(val_pairs, "val")

abs_out = os.path.abspath(OUT_DIR).replace("\\", "/")
yaml_content = f"""path: {abs_out}
train: train/images
val: val/images

nc: {len(CLASSES)}
names: {CLASSES}
"""

with open(os.path.join(OUT_DIR, "data.yaml"), "w", encoding="utf-8") as f:
    f.write(yaml_content)

print(f"[ГОТОВО] Собрано {len(train_pairs)} train и {len(val_pairs)} val кадров в папку '{OUT_DIR}/'.")
