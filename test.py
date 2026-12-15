"""Predict OBB objects on paired RGB + IR test images with the 6-channel multimodal model."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "runs/obb/mm_obb_n_640-10/weights/best.pt"
IMG_DIR = ROOT / "datasets/DroneVehicle/OBBCrop/images/test"
IR_DIR = ROOT / "datasets/DroneVehicle/OBBCrop/image/test"
OUT_DIR = Path("D:/yolo_runs/predict_dv_test")
MAX_IMAGES = 8  # 演示只取前 8 对；设成 None 可跑全部 8980 对
DEVICE = 0


def load_pairs(img_dir: Path, ir_dir: Path, limit: int | None = None):
    """Pair RGB and IR by file stem and stack into 6-channel BGR arrays, same as training."""
    ir_by_stem = {p.stem: p for p in ir_dir.glob("*.jpg")}
    images, names = [], []
    for p in sorted(img_dir.glob("*.jpg")):
        ir_path = ir_by_stem.get(p.stem)
        if ir_path is None:
            continue
        rgb = cv2.imread(str(p), cv2.IMREAD_COLOR)
        ir = cv2.imread(str(ir_path), cv2.IMREAD_COLOR)
        if rgb is None or ir is None or rgb.shape != ir.shape:
            continue
        images.append(np.dstack((rgb, ir)))  # (H, W, 6): BGR + BGR_ir, matches BaseDataset._read_source
        names.append(p.stem)
        if limit is not None and len(images) >= limit:
            break
    return images, names


if __name__ == "__main__":
    images, names = load_pairs(IMG_DIR, IR_DIR, MAX_IMAGES)
    print(f"Loaded {len(images)} RGB+IR pairs from {IMG_DIR}")

    model = YOLO(WEIGHTS)  # load a custom multimodal OBB model
    results = model.predict(source=images, imgsz=640, conf=0.25, iou=0.7, device=DEVICE, verbose=False)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, r in zip(names, results):
        obb = r.obb
        cls = obb.cls.int().tolist() if obb is not None and len(obb) else []
        counts = {r.names[c]: cls.count(c) for c in sorted(set(cls))}
        print(f"{name}: {len(cls)} objects {counts}")
        cv2.imwrite(str(OUT_DIR / f"{name}.jpg"), r.plot())
    print(f"Saved annotated images to {OUT_DIR}")
