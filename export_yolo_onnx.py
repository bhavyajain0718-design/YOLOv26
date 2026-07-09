from ultralytics import YOLO

# Load your trained model
model = YOLO("\\wsl.localhost\Ubuntu\home\bhavya_jain\runs\detect\train-7")
# best.pt = your best trained weights file

# Export to ONNX format
model.export(
    format="onnx",       # export format
    imgsz=640,           # same image size used during training
    dynamic=False,       # fixed input size
    simplify=True,       # simplify model graph = smaller file
    opset=12,            # ONNX opset version (12 = widely compatible)
)

print("✅ YOLO ONNX export complete!")
print("Saved at: /home/bhavya_jain/runs/detect/train-7/weights/best.onnx")
