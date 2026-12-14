import os
import torch
from ultralytics import YOLO

if __name__ == "__main__":
    torch.set_num_threads(os.cpu_count() or 4)
    
    model = YOLO("best.pt")
    model.train(
        data="dataset/data.yaml",
        epochs=20,
        imgsz=416,
        batch=16,
        lr0=0.001,
        cache="ram",
        workers=0,
        mosaic=0.0,
        fliplr=0.0,
        plots=True,
        project="runs/detect",
        name="airsign_finetune",
        exist_ok=True
    )
