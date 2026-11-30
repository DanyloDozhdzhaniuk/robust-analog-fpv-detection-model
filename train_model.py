from ultralytics import YOLO

def train(model_path, yaml_path):

    model = YOLO(model_path)


    model.train(
        data=yaml_path,
        imgsz=640,
        epochs=150,
        patience=50,
        
        batch=4,
        workers=4,
        cache=True, 
        amp = True,
        
        lr0=0.01,
        lrf=0.01,
        
        close_mosaic=15,
        
        save=True,
        plots=True,
        project="robust_analog_fpv_detection_model",
        name="yolo26m_analog_fpv"
    )
