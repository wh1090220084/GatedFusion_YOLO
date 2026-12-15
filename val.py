
from ultralytics import YOLO


if __name__ == '__main__':
    # Load a model
    model = YOLO('runs/obb/mm_obb_n_640/weights/best.pt')  # load a custom model
    # Validate the model
    metrics = model.val(split='test', plots=False)  # no arguments needed, dataset and settings remembered
    print(metrics.results_dict)
