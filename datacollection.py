from cvzone.FaceDetectionModule import FaceDetector
import cv2
import cvzone
from time import time
from datetime import datetime
import os

# Configuration
classID = 0  # 0 is fake, 1 is real
outputFolderPath = 'Dataset/DataCollection'
confidence = 0.8
save = True
blurThreshold = 35
saveDelay = 5  # Seconds to wait before next save
offsetPercentageW = 10
offsetPercentageH = 20
camWidth, camHeight = 1280, 720  # Webcam resolution

# Create output folder
os.makedirs(outputFolderPath, exist_ok=True)
print(f"Output folder: {outputFolderPath} - Exists: {os.path.exists(outputFolderPath)}")

# Open webcam
cap = cv2.VideoCapture(0)
cap.set(3, camWidth)
cap.set(4, camHeight)

# Initialize face detector
detector = FaceDetector()

# Timer setup
startTime = time()
lastSavedTime = 0
imgCount = 0

try:
    while True:
        currentTime = time()
        elapsedTime = currentTime - startTime

        if elapsedTime > 15:
            print("15 seconds finished. Exiting...")
            break

        success, img = cap.read()
        listBlur = []
        listInfo = []  # Label info for YOLO

        if not success:
            print("Failed to capture image")
            break

        imgAnnotated = img.copy()
        img, bboxs = detector.findFaces(img, draw=False)

        if bboxs:
            print(f"Faces detected: {len(bboxs)}")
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

                    imgFace = img[y:y + h, x:x + w]
                    if imgFace.size > 0:
                        blurValue = cv2.Laplacian(imgFace, cv2.CV_64F).var()
                        blurDisplay = min(blurValue / 100 * 100, 100)
                        isClear = blurValue > blurThreshold
                        listBlur.append(isClear)

                        cv2.imshow("Face", imgFace)

                        # YOLO format: classID x_center y_center width height (all normalized)
                        xcn = round((x + w / 2) / camWidth, 6)
                        ycn = round((y + h / 2) / camHeight, 6)
                        wn = round(w / camWidth, 6)
                        hn = round(h / camHeight, 6)
                        listInfo.append(f"{classID} {xcn} {ycn} {wn} {hn}\n")

                        # Draw box and info on live webcam feed
                        cv2.rectangle(img, (x, y), (x + w, y + h), (255, 0, 0), 3)

                        # Prepare overlay text
                        label_text = f"Blur: {blurDisplay:.1f} | Score: {score * 100:.1f}%"
                        (text_w, text_h), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)

                        # Red background box with white text
                        box_x1, box_y1 = x, y - 30
                        box_x2, box_y2 = x + text_w + 10, y - 5
                        cv2.rectangle(img, (box_x1, box_y1), (box_x2, box_y2), (0, 0, 255), -1)  # Red box
                        cv2.putText(img, label_text, (x + 5, y - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)  # White text

            if listBlur:
                print("Blur Check:", *listBlur)

            if save and any(listBlur) and (currentTime - lastSavedTime) > saveDelay:
                imgCount += 1
                timeNow = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                filename = f"{timeNow}.jpg"
                fullPath = os.path.join(outputFolderPath, filename)

                # Save image without overlay
                cv2.imwrite(fullPath, imgAnnotated)
                print(f"Image saved as {filename} in {outputFolderPath}")
                lastSavedTime = currentTime

                # Save label
                labelPath = os.path.join(outputFolderPath, f"{timeNow}.txt")
                with open(labelPath, 'w') as f:
                    f.writelines(listInfo)

                # Optional readable time
                readable_time = datetime.now().strftime("%Y-%m-%d, %H:%M:%S")
                datePart, timePart = readable_time.split(',')
                print("Date:", datePart.strip())
                print("Time:", timePart.strip())

        else:
            print("No faces detected this frame.")

        cv2.imshow("Image", img)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("Exit key pressed. Closing...")
            break

except KeyboardInterrupt:
    print("Script manually stopped.")

# Cleanup
cap.release()
cv2.destroyAllWindows()


