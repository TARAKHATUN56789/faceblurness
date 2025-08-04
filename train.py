from ultralytics import YOLO
import os
import cv2
from datetime import datetime

def main():
    # === Step 1: Load base YOLOv8 model ===
    model = YOLO('yolov8n.pt')

    # Create unique run name with timestamp
    run_name = f"custom_train_run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    # === Step 2: Train on your dataset ===
    results = model.train(
        data='Dataset/SplitData/dataoffline.yaml',
        epochs=10,
        show=True,
        project='runs/train',
        name=run_name
    )

    # === Step 3: Load best trained model ===
    train_dir = results.save_dir
    weights_path = os.path.join(train_dir, "weights", "best.pt")
    print(f"Training complete. Best model saved at: {weights_path}")
    trained_model = YOLO(weights_path)

    # === Step 4: Detection after training ===
    test_image_path = 'test.jpg'  # Replace with your own image path

    if not os.path.exists(test_image_path):
        print(f"Test image '{test_image_path}' not found. Skipping detection.")
        return

    # === Step 5: Run detection ===
    results = trained_model(test_image_path)

    # === Step 6: Save and show result ===
    detect_dir = os.path.join('runs', 'detect')
    os.makedirs(detect_dir, exist_ok=True)
    output_path = os.path.join(detect_dir, "result.jpg")

    annotated_frame = results[0].plot()
    cv2.imwrite(output_path, annotated_frame)
    print(f"Detection result saved at: {output_path}")

    # Print classes detected
    detected_classes = [trained_model.names[int(cls)] for cls in results[0].boxes.cls]
    print(f"Detected classes: {set(detected_classes)}")

    # === Step 7: Show detection result ===
    image = cv2.imread(output_path)
    if image is not None:
        cv2.imshow("YOLOv8 Detection", image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    else:
        print("Could not display result image.")

if __name__ == '__main__':
    main()
