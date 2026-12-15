from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent  # absolute paths so the script runs from any cwd

if __name__ == "__main__":
    # # No scale suffix in the name builds the 'n' scale (WARNING); use yolo26s-multimodal-obb.yaml for s/m/l/x
    # model = YOLO(ROOT / "ultralytics/cfg/models/26/yolo26-multimodal-obb.yaml")
    # model.train(
    #     data=ROOT / "datasets/OGSOD-2.0-mm/data.yaml",
    #     epochs=200,
    #     patience=0,  # 0 disables early stopping and runs all 200 epochs; set e.g. 50 to stop on a plateau
    #     batch=64,
    #     imgsz=640,
    #     seed=42,
    #     device=[0,1,2,3,4,5,6,7],
    #     workers=8,
    #     amp=True,
    #     name="mm_obb_n_640",
    # )



#################################################################
    # No scale suffix in the name builds the 'n' scale (WARNING); use yolo26s-multimodal-obb.yaml for s/m/l/x
    model = YOLO(ROOT / "ultralytics/cfg/models/26/yolo26-mm-gated-obb.yaml")
    model.train(
        data=ROOT / "datasets/DroneVehicle/data.yaml",
        epochs=200,
        patience=0,  # 0 disables early stopping and runs all 200 epochs; set e.g. 50 to stop on a plateau
        batch=64,
        imgsz=640,
        seed=42,
        device=0,
        workers=8,
        amp=True,
        name="mm_obb_n_640",
    )

#####################################################################
    # # No scale suffix in the name builds the 'n' scale (WARNING); use yolo26s-multimodal-obb.yaml for s/m/l/x
    # model = YOLO(ROOT / "ultralytics/cfg/models/26/yolo26-mm-gated.yaml")
    # model.train(
    #     data=ROOT / "datasets/mmuav_mm_hbb/data.yaml",
    #     epochs=200,
    #     patience=0,  # 0 disables early stopping and runs all 200 epochs; set e.g. 50 to stop on a plateau
    #     batch=64,
    #     imgsz=640,
    #     seed=42,
    #     device=0,
    #     workers=8,
    #     amp=True,
    #     name="mm_n_640",
    # )