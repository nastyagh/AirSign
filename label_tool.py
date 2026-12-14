import os
import glob
import cv2

IMAGES_DIR = "dataset_raw"
CLASSES = ["palm", "fist", "like", "ok", "peace", "67"]
MAX_DISPLAY_HEIGHT = 800
ONLY_NEW = True

images = sorted(glob.glob(os.path.join(IMAGES_DIR, "*_ext_*.jpg" if ONLY_NEW else "*.jpg")))
if not images:
    print("[!] Новые кадры не найдены.")
    exit()

drawing = False
ix, iy = -1, -1
box = None

def mouse_cb(event, x, y, flags, param):
    global ix, iy, drawing, box
    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        ix, iy = x, y
    elif event == cv2.EVENT_MOUSEMOVE and drawing:
        box = (min(ix, x), min(iy, y), max(ix, x), max(iy, y))
    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
        box = (min(ix, x), min(iy, y), max(ix, x), max(iy, y))

cv2.namedWindow("AirSign Labeler", cv2.WINDOW_NORMAL)
cv2.setMouseCallback("AirSign Labeler", mouse_cb)
print("Управление: Пробел/D — далее, A — назад, C — сброс рамки, X — удалить плохой кадр, Q/ESC — выход.")

idx = 0
while 0 <= idx < len(images):
    img_path = images[idx]
    if not os.path.exists(img_path):
        idx += 1
        continue

    txt_path = os.path.splitext(img_path)[0] + ".txt"
    orig_img = cv2.imread(img_path)
    orig_h, orig_w, _ = orig_img.shape
    fname = os.path.basename(img_path)

    scale = min(1.0, MAX_DISPLAY_HEIGHT / orig_h)
    w, h = int(orig_w * scale), int(orig_h * scale)
    img = cv2.resize(orig_img, (w, h))
    cv2.resizeWindow("AirSign Labeler", w, h)

    prefix = fname.split("_")[0]
    cls_id = CLASSES.index(prefix) if prefix in CLASSES else 0

    box = None
    if os.path.exists(txt_path):
        with open(txt_path, "r") as f:
            parts = f.read().strip().split()
            if len(parts) == 5:
                _, xc, yc, bw, bh = map(float, parts)
                box = (int((xc - bw / 2) * w), int((yc - bh / 2) * h),
                       int((xc + bw / 2) * w), int((yc + bh / 2) * h))

    while True:
        disp = img.copy()
        status = "OK" if os.path.exists(txt_path) else "NO LABEL"
        cv2.rectangle(disp, (0, 0), (w, 36), (20, 20, 20), -1)
        cv2.putText(disp, f"[{idx+1}/{len(images)}] {fname} | {CLASSES[cls_id]} | {status}",
                    (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 180) if status == "OK" else (0, 100, 255), 2)

        if box:
            cv2.rectangle(disp, (box[0], box[1]), (box[2], box[3]), (0, 255, 0), 2)

        cv2.imshow("AirSign Labeler", disp)
        key = cv2.waitKey(20) & 0xFF

        if key in (13, 32, ord('d'), ord('D')):
            if box and (box[2] - box[0] > 5) and (box[3] - box[1] > 5):
                xc, yc = ((box[0] + box[2]) / 2) / w, ((box[1] + box[3]) / 2) / h
                bw, bh = (box[2] - box[0]) / w, (box[3] - box[1]) / h
                with open(txt_path, "w") as f:
                    f.write(f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n")
            idx += 1
            break
        elif key in (ord('a'), ord('A')):
            idx = max(0, idx - 1)
            break
        elif key in (ord('c'), ord('C')):
            box = None
            if os.path.exists(txt_path):
                os.remove(txt_path)
        elif key in (ord('x'), ord('X')):
            if os.path.exists(txt_path):
                os.remove(txt_path)
            if os.path.exists(img_path):
                os.remove(img_path)
            images.pop(idx)
            break
        elif key in (ord('q'), ord('Q'), 27):
            idx = len(images)
            break

cv2.destroyAllWindows()
