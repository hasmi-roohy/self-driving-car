import cv2
import numpy as np
from keras import metrics, models
from ultralytics import YOLO

# ✅ Your paths
BASE_PATH = r'C:\Users\honey\Desktop\fullyselfdriving'

video_path          = rf'{BASE_PATH}\assets\v3.mp4'
steering_model_path = rf'{BASE_PATH}\saved_models\regression_model\best.h5'
steering_image_path = rf'{BASE_PATH}\assets\steer-wheel.png'

# ✅ Auto downloads pretrained YOLOv8 weights
print("Loading models...")
segmentation_model = YOLO('yolov8n-seg.pt')
detection_model    = YOLO('yolov8n.pt')

# ✅ Load your trained steering model
print("Loading steering model...")
steering_model = models.load_model(
    steering_model_path,
    custom_objects={'mse': metrics.MeanSquaredError()}
)
print("✅ All models loaded!")

# COCO classes that match your project
classes_names = {
    0:  'Person',
    1:  'Bicycle',
    2:  'Car',
    3:  'Motorcycle',
    5:  'Bus',
    7:  'Truck',
    9:  'Traffic Light',
    11: 'Stop Sign',
}

cap = cv2.VideoCapture(video_path)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

if not cap.isOpened():
    print(f"❌ Error: Could not open video at {video_path}")
    exit()

frame_width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps          = int(cap.get(cv2.CAP_PROP_FPS))
print(f"✅ Video loaded: {frame_width}x{frame_height} @ {fps}fps")


def rotate_steering_wheel(steering_image_path, steering_angle):
    steering_image = cv2.imread(steering_image_path, cv2.IMREAD_UNCHANGED)

    if steering_image is None:
        print(f"❌ Could not load steering image from {steering_image_path}")
        return None

    (h, w)        = steering_image.shape[:2]
    center        = (w // 2, h // 2)
    scaled_angle  = steering_angle * 180
    print(f"Steering Angle: {steering_angle:.4f}, Scaled: {scaled_angle:.2f}")

    rotation_matrix = cv2.getRotationMatrix2D(
        center=center,
        angle=scaled_angle * -1,
        scale=1.0
    )
    rotated_image = cv2.warpAffine(
        steering_image,
        rotation_matrix,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderValue=(0, 0, 0, 0)
    )

    # Handle both BGRA and BGR images
    if rotated_image.shape[2] == 4:
        rotated_image = cv2.cvtColor(rotated_image, cv2.COLOR_BGRA2BGR)

    return rotated_image


frame_count = 0
frame_skip  = 3  # increase to 5 if slow on CPU

print("Starting inference... Press 'q' to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Video ended!")
        break

    if frame_count % frame_skip == 0:

        # --- Lane Segmentation ---
        seg_results = segmentation_model.predict(
            frame,
            imgsz=(320, 320),
            conf=0.50,
            verbose=False
        )

        if seg_results[0].masks:
            mask         = seg_results[0].masks.data[0].cpu().numpy()
            mask         = (mask * 255).astype('uint8')
            mask_resized = cv2.resize(mask, (frame.shape[1], frame.shape[0]))
            blue_overlay = np.zeros_like(frame)
            blue_overlay[:, :, 2] = mask_resized
            colored_frame = cv2.bitwise_and(
                blue_overlay,
                blue_overlay,
                mask=mask_resized
            )
            blended = cv2.addWeighted(frame, 1.0, colored_frame, 0.3, 0)
        else:
            blended = frame

        # --- Object Detection ---
        det_results = detection_model.predict(
            frame,
            imgsz=(320, 320),
            conf=0.25,
            verbose=False
        )
        boxes = det_results[0].boxes
        for box, conf, class_id in zip(boxes.xyxy, boxes.conf, boxes.cls):
            class_name      = classes_names.get(int(class_id), None)
            if class_name is None:
                continue  # skip classes we don't care about
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(blended, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f"{class_name}: {conf:.2f}"
            cv2.putText(
                blended,
                label,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 0, 0),
                2
            )

        # --- Steering Angle Prediction ---
        gray_frame    = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        resized_frame = cv2.resize(gray_frame, (200, 66))
        input_data    = np.expand_dims(resized_frame, axis=(0, -1))

        # Expand to 3 channels to match model input
        input_data    = np.repeat(input_data, 3, axis=-1)

        prediction     = steering_model.predict(input_data, verbose=0)
        steering_angle = prediction[0][0]

        # --- Display ---
        rotated_wheel = rotate_steering_wheel(steering_image_path, steering_angle)

        if rotated_wheel is not None:
            cv2.imshow("STEERING", rotated_wheel)

        cv2.imshow("VIDEO - SEGMENTATION & DETECTION", blended)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("Stopped by user!")
            break

    frame_count += 1

cap.release()
cv2.destroyAllWindows()
print("Done!")
