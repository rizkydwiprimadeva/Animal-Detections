from ultralytics import YOLO
import cv2

model = YOLO("runs/detect/train/weights/best.pt")

results = model.predict(source="img/Kucing-1.jpg", conf=0.25)

cv2.imshow("Results", results[0].plot())
cv2.waitKey(0)