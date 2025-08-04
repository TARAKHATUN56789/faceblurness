from ultralytics import YOLO
import cv2
import cvzone

# Load YOLOv8 Medium model (trained on COCO dataset with 80 classes)
model = YOLO("yolov8m.pt")

# Print the model class names to know exactly what it can detect
print("YOLOv8 Model can detect these classes:")
print(model.names)

# Open webcam
cap = cv2.VideoCapture(0)
cap.set(3, 1920)  # Width
cap.set(4, 1080)  # Height

while True:
    success, img = cap.read()
    if not success:
        print("Failed to grab frame")
        break

    # Detect objects
    results = model(img, conf=0.3, iou=0.5)  # Lower conf for better small-object detection

    for result in results:
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])   # Coordinates
            conf = round(float(box.conf[0]), 2)      # Confidence
            cls = int(box.cls[0])                    # Class ID
            label = model.names[cls]                 # Get class name from model

            # Draw box and label
            color = (0, 255, 0)
            cvzone.cornerRect(img, (x1, y1, x2 - x1, y2 - y1), l=15, rt=3, colorR=color)
            cvzone.putTextRect(img, f'{label} {conf}', (x1, y1 - 10), scale=1, thickness=2, colorR=color)

    # Show result
    cv2.imshow("YOLO Object Detection", img)

    # Exit on 'q' key
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release camera and windows
cap.release()
cv2.destroyAllWindows()
