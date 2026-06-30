from ultralytics import YOLO
import os
# from IPython.display import display,Image
# from IPython import display


model = YOLO("yolo26n.pt")  # Load a pretrained model
results = model.train(data="/home/bhavya_jain/yolo26/data.yaml", epochs=300, imgsz=640)