from flask import Flask, render_template_string, Response
from ultralytics import YOLO
import cv2
import cvzone
import numpy as np
from time import time
from datetime import datetime
import os
from cvzone.FaceDetectionModule import FaceDetector

app = Flask(__name__)

# Configuration
classID = 0
confidence = 0.8
blurThreshold = 35
saveDelay = 5
offsetPercentageW = 10
offsetPercentageH = 20
camWidth, camHeight = 1280, 720
outputFolderPath = 'Dataset/DataCollection'
os.makedirs(outputFolderPath, exist_ok=True)

model = YOLO("yolov8m.pt")
cap = cv2.VideoCapture(0)
cap.set(3, camWidth)
cap.set(4, camHeight)

detector = FaceDetector()
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

startTime = time()
lastSavedTime = 0
imgCount = 0
prev_gray = None

HTML_PAGE1 = '''
<!DOCTYPE html>
<html>
<head><title>YOLOv8 Object Detection</title></head>
<body style="text-align: center;">
    <h1>YOLOv8 Object Detection</h1>
    <img src="{{ url_for('video_feed1') }}" width="960" height="540"><br><br>
    <form action="{{ url_for('second') }}">
        <button type="submit" style="font-size:20px; padding:10px 20px;">➡ Start Face Dataset Collection</button>
    </form>
</body>
</html>
'''

HTML_PAGE2 = '''
<!DOCTYPE html>
<html>
<head><title>Face Dataset Collection</title></head>
<body style="text-align: center;">
    <h1>Face Dataset Collection</h1>
    <img src="{{ url_for('video_feed2') }}" width="960" height="540"><br><br>
    <form action="{{ url_for('third') }}">
        <button type="submit" style="font-size:20px; padding:10px 20px;">➡ Start Real vs Fake Detection</button>
    </form>
</body>
</html>
'''

HTML_PAGE3 = '''
<!DOCTYPE html>
<html>
<head><title>Real vs Fake Detection</title></head>
<body style="text-align: center;">
    <h1>Real vs Fake Face Detection</h1>
    <img src="{{ url_for('video_feed3') }}" width="960" height="540"><br><br>
    <form action="{{ url_for('index') }}">
        <button type="submit" style="font-size:20px; padding:10px 20px;">🔁 Restart: YOLO Detection</button>
    </form>
</body>
</html>
'''

def generate_frames_yolo():
    while True:
        success, img = cap.read()
        if not success:
            break

        results = model(img, conf=0.25, iou=0.45, max_det=100)
        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                label = model.names[cls]

                color = (0, 255, 0)
                cvzone.cornerRect(img, (x1, y1, x2 - x1, y2 - y1), l=10, rt=3, colorR=color)
                cvzone.putTextRect(img, f'{label} {conf:.2f}', (x1, max(30, y1 - 10)), scale=1, thickness=2, colorR=color)

        ret, buffer = cv2.imencode('.jpg', img)
        frame = buffer.tobytes()
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

def generate_frames_dataset_collection():
    global lastSavedTime, imgCount

    while True:
        success, img = cap.read()
        if not success:
            break

        imgAnnotated = img.copy()
        img, bboxs = detector.findFaces(img, draw=False)

        listBlur = []
        listInfo = []

        if bboxs:
            for bbox in bboxs:
                x, y, w, h = bbox["bbox"]
                score = bbox["score"][0]

                if score > confidence:
                    offsetW = (offsetPercentageW / 100) * w
                    offsetH = (offsetPercentageH / 100) * h

                    x = int(x - offsetW)
                    y = int(y - offsetH)
                    w = int(w + 2 * offsetW)
                    h = int(h + 2 * offsetH)

                    height, width, _ = img.shape
                    x = max(0, x)
                    y = max(0, y)
                    w = min(w, width - x)
                    h = min(h, height - y)

                    imgFace = img[y:y+h, x:x+w]
                    if imgFace.size > 0:
                        blurValue = cv2.Laplacian(imgFace, cv2.CV_64F).var()
                        blurDisplay = min(blurValue / 100 * 100, 100)
                        isClear = blurValue > blurThreshold
                        listBlur.append(isClear)

                        xcn = round((x + w / 2) / camWidth, 6)
                        ycn = round((y + h / 2) / camHeight, 6)
                        wn = round(w / camWidth, 6)
                        hn = round(h / camHeight, 6)
                        listInfo.append(f"{classID} {xcn} {ycn} {wn} {hn}\n")

                        cv2.rectangle(img, (x, y), (x + w, y + h), (255, 0, 0), 3)
                        label_text = f"Blur: {blurDisplay:.1f} | Score: {score * 100:.1f}%"
                        (text_w, text_h), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)

                        box_x1, box_y1 = x, y - 30
                        box_x2, box_y2 = x + text_w + 10, y - 5
                        cv2.rectangle(img, (box_x1, box_y1), (box_x2, box_y2), (0, 0, 255), -1)
                        cv2.putText(img, label_text, (x + 5, y - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            if listBlur and (time() - lastSavedTime) > saveDelay:
                imgCount += 1
                timeNow = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                filename = f"{timeNow}.jpg"
                fullPath = os.path.join(outputFolderPath, filename)

                cv2.imwrite(fullPath, imgAnnotated)
                print(f"Image saved as {filename} in {outputFolderPath}")
                lastSavedTime = time()

                labelPath = os.path.join(outputFolderPath, f"{timeNow}.txt")
                with open(labelPath, 'w') as f:
                    f.writelines(listInfo)

        ret, buffer = cv2.imencode('.jpg', img)
        frame_data = buffer.tobytes()
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + frame_data + b'\r\n')

def generate_frames_real_fake():
    global prev_gray

    AREA_THRESHOLD = 8000
    SHARPNESS_THRESHOLD = 80
    MOVEMENT_THRESHOLD = 5000
    prev_gray = None

    while True:
        success, frame = cap.read()
        if not success:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4)

        movement = 0
        if prev_gray is not None:
            diff = cv2.absdiff(prev_gray, gray)
            movement = np.sum(diff) / 255
        prev_gray = gray.copy()

        annotated_frame = frame.copy()

        for (x, y, w, h) in faces:
            area = w * h
            face_crop = gray[y:y + h, x:x + w]
            laplacian_var = cv2.Laplacian(face_crop, cv2.CV_64F).var()

            if area > AREA_THRESHOLD and laplacian_var > SHARPNESS_THRESHOLD and movement > MOVEMENT_THRESHOLD:
                label = "Real"
                color = (0, 255, 0)
            else:
                label = "Fake"
                color = (0, 0, 255)

            cvzone.cornerRect(annotated_frame, (x, y, w, h), l=10, rt=3, colorR=color)
            cvzone.putTextRect(annotated_frame, label, (x, max(30, y - 10)), scale=1, thickness=2, colorR=color)

        ret, buffer = cv2.imencode('.jpg', annotated_frame)
        frame_data = buffer.tobytes()
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + frame_data + b'\r\n')

# Routes
@app.route('/')
def index():
    return render_template_string(HTML_PAGE1)

@app.route('/second')
def second():
    return render_template_string(HTML_PAGE2)

@app.route('/third')
def third():
    return render_template_string(HTML_PAGE3)

@app.route('/video_feed1')
def video_feed1():
    return Response(generate_frames_yolo(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/video_feed2')
def video_feed2():
    return Response(generate_frames_dataset_collection(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/video_feed3')
def video_feed3():
    return Response(generate_frames_real_fake(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5000, debug=False)
