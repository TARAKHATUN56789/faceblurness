import cv2
import cvzone
import numpy as np

# Start webcam
cap = cv2.VideoCapture(0)
cap.set(3, 1280)  # Width
cap.set(4, 720)   # Height

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

AREA_THRESHOLD = 8000
SHARPNESS_THRESHOLD = 80
MOVEMENT_THRESHOLD = 5000

prev_gray = None
stable_count = 0
last_annotated_frame = None
REQUIRED_STABLE_FRAMES = 5  # Number of frames to confirm switch

while True:
    success, frame = cap.read()
    if not success:
        print("Failed to grab frame")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4)

    movement = 0
    if prev_gray is not None:
        diff = cv2.absdiff(prev_gray, gray)
        movement = np.sum(diff) / 255
    prev_gray = gray.copy()

    if len(faces) == 2:
        stable_count += 1
        # Only update annotated frame if stable count reached threshold
        if stable_count >= REQUIRED_STABLE_FRAMES:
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

            last_annotated_frame = annotated_frame.copy()

        # Show the last stable annotated frame
        if last_annotated_frame is not None:
            cv2.imshow("Face Classification (Only 2 People)", last_annotated_frame)
        else:
            # If no stable frame yet, just show current frame (optional)
            cv2.imshow("Face Classification (Only 2 People)", frame)
    else:
        stable_count = 0
        # Show black screen with message
        black_frame = np.zeros_like(frame)
        msg = "Waiting for exactly 2 people..."
        cv2.putText(black_frame, msg, (50, 360), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
        cv2.imshow("Face Classification (Only 2 People)", black_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("Exiting...")
        break

cap.release()
cv2.destroyAllWindows()
