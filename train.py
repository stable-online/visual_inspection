from ultralytics import YOLO

# Load a model
model = YOLO("yolo11n.pt")

# Train the model
train_results = model.train(
    data="tcb.yaml",  # path to dataset YAML
    imgsz=640,
    epochs=100,
    batch=4,
    workers=0,
    device='',
    optimizer='SGD',
    close_mosaic=10,
    resume=False,
    project='runs/train',
    name='exp',
    single_cls=False,
    cache=False,
)

# Evaluate model performance on the validation set
metrics = model.val()
print(metrics)