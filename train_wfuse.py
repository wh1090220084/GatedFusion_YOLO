from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent

if __name__ == "__main__":
    # Stacked experiment: DySample + widened P3 + BiFPN scalar weights + AFPN adaptive spatial fusion in the neck.
    model = YOLO(ROOT / "ultralytics/cfg/models/26/yolo26-mm-diffgated-obb-wfuse.yaml")
    model.train(
        data=ROOT / "datasets/DroneVehicle/data.yaml",
        epochs=200,
        patience=0,
        batch=64,
        imgsz=640,
        seed=42,
        device=0,
        workers=4,
        amp=True,
        name="obb_n_640_wfuse",
    )
