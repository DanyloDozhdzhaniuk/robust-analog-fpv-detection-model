from ultralytics import YOLO


def evaluate(model_path, yaml_path, device=None):

    model = YOLO(model_path)
    
    metrics = model.val(
        data=yaml_path,
        split="test",             
        imgsz=640,                
        device=device,                
    )

    return {
        "mAP50": float(metrics.box.map50),
        "mAP50-95": float(metrics.box.map),
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr)

    }