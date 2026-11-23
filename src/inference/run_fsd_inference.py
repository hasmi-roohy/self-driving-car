"""Run detection, instance-segmentation visualisation, and steering inference."""

from pathlib import Path
import sys

import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.preprocessing import preprocess_steering_frame
from src.control.decision import Detection, SafetyController

VIDEO_PATH = PROJECT_ROOT / "assets" / "v3.mp4"
STEERING_MODEL_PATH = PROJECT_ROOT / "saved_models" / "regression_model" / "best.h5"
STEERING_IMAGE_PATH = PROJECT_ROOT / "assets" / "steer-wheel.png"
SEGMENTATION_WEIGHTS = PROJECT_ROOT / "yolov8n-seg.pt"
DETECTION_WEIGHTS = PROJECT_ROOT / "yolov8n.pt"

# COCO instance segmentation is not a lane/drivable-area model.
CLASS_NAMES = {
    0: "Person",
    1: "Bicycle",
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    7: "Truck",
    9: "Traffic Light",
    11: "Stop Sign",
}
INSTANCE_MASK_COLOUR = (255, 128, 0)  # BGR orange
STATE_COLOURS = {
    "DRIVE": (0, 180, 0),
    "CAUTION": (0, 215, 255),
    "SLOW": (0, 140, 255),
    "STOP": (0, 0, 255),
}


@keras.utils.register_keras_serializable(package="fsd")
def bounded_steering_angle(raw_angle):
    """Custom output activation retained when converting the legacy model."""
    return 2.0 * tf.math.atan(raw_angle)


def require_files(*paths):
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        formatted = "\n  - ".join(missing)
        raise FileNotFoundError(f"Required file(s) are missing:\n  - {formatted}")


def rotate_steering_wheel(steering_image, steering_angle):
    height, width = steering_image.shape[:2]
    matrix = cv2.getRotationMatrix2D(
        center=(width // 2, height // 2),
        angle=float(steering_angle) * -180.0,
        scale=1.0,
    )
    rotated = cv2.warpAffine(
        steering_image,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderValue=(0, 0, 0, 0),
    )
    if rotated.ndim == 3 and rotated.shape[2] == 4:
        return cv2.cvtColor(rotated, cv2.COLOR_BGRA2BGR)
    return rotated


def overlay_relevant_instance_masks(frame, segmentation_result):
    """Overlay all relevant object masks instead of an arbitrary first mask."""
    blended = frame.copy()
    masks = segmentation_result.masks
    boxes = segmentation_result.boxes
    if masks is None or boxes is None:
        return blended

    for mask_tensor, class_id in zip(masks.data, boxes.cls):
        if int(class_id.cpu().item()) not in CLASS_NAMES:
            continue
        mask = (mask_tensor.cpu().numpy() * 255).astype(np.uint8)
        mask = cv2.resize(mask, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_NEAREST)
        overlay = np.zeros_like(frame)
        overlay[mask > 0] = INSTANCE_MASK_COLOUR
        blended = cv2.addWeighted(blended, 1.0, overlay, 0.25, 0)
    return blended


def draw_control_panel(frame, command):
    """Draw the simulation-only control decision on the annotated frame."""
    colour = STATE_COLOURS[command.state]
    panel = frame.copy()
    panel_width = min(frame.shape[1] - 20, 700)
    cv2.rectangle(panel, (10, 10), (panel_width, 112), (20, 20, 20), -1)
    cv2.addWeighted(panel, 0.80, frame, 0.20, 0, dst=frame)

    steering_degrees = np.degrees(command.steering_angle_radians)
    cv2.putText(frame, "SIMULATION / ADVISORY CONTROL ONLY", (20, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (220, 220, 220), 1)
    cv2.putText(frame, f"STATE: {command.state}", (20, 59),
                cv2.FONT_HERSHEY_SIMPLEX, 0.78, colour, 2)
    cv2.putText(frame, f"Speed: {command.target_speed_percent}%  Brake: {command.brake_percent}%  Steering: {steering_degrees:+.1f} deg", (20, 83),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)
    cv2.putText(frame, command.reason, (20, 104),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 220, 220), 1)


def main():
    require_files(VIDEO_PATH, STEERING_MODEL_PATH, STEERING_IMAGE_PATH)

    print("Loading models...")
    segmentation_model = YOLO(str(SEGMENTATION_WEIGHTS))
    detection_model = YOLO(str(DETECTION_WEIGHTS))
    steering_model = keras.models.load_model(
        STEERING_MODEL_PATH,
        custom_objects={"bounded_steering_angle": bounded_steering_angle},
        compile=False,
    )

    steering_image = cv2.imread(str(STEERING_IMAGE_PATH), cv2.IMREAD_UNCHANGED)
    if steering_image is None:
        raise FileNotFoundError(f"Could not read steering image: {STEERING_IMAGE_PATH}")

    cap = cv2.VideoCapture(str(VIDEO_PATH))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {VIDEO_PATH}")
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    frame_skip = 3
    frame_count = 0
    safety_controller = SafetyController()
    print("Starting inference. Press 'q' to quit.")
    try:
        while True:
            success, frame = cap.read()
            if not success:
                print("Video ended.")
                break
            if frame_count % frame_skip == 0:
                segmentation_result = segmentation_model.predict(
                    frame, imgsz=(320, 320), conf=0.50, verbose=False
                )[0]
                blended = overlay_relevant_instance_masks(frame, segmentation_result)

                detection_result = detection_model.predict(
                    frame, imgsz=(320, 320), conf=0.25, verbose=False
                )[0]
                detections = []
                if detection_result.boxes is not None:
                    for box, confidence, class_id in zip(
                        detection_result.boxes.xyxy,
                        detection_result.boxes.conf,
                        detection_result.boxes.cls,
                    ):
                        class_id_value = int(class_id.cpu().item())
                        class_name = CLASS_NAMES.get(class_id_value)
                        if class_name is None:
                            continue
                        x1, y1, x2, y2 = (float(value) for value in box.cpu().tolist())
                        confidence_value = float(confidence.cpu().item())
                        detections.append(Detection(
                            class_id=class_id_value,
                            class_name=class_name,
                            confidence=confidence_value,
                            x1=x1,
                            y1=y1,
                            x2=x2,
                            y2=y2,
                        ))
                        cv2.rectangle(blended, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                        cv2.putText(
                            blended,
                            f"{class_name}: {confidence_value:.2f}",
                            (int(x1), max(20, int(y1) - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (255, 0, 0),
                            2,
                        )

                steering_input = np.expand_dims(preprocess_steering_frame(frame), axis=0)
                steering_angle = float(steering_model.predict(steering_input, verbose=0)[0][0])
                command = safety_controller.decide(
                    detections=detections,
                    frame_width=frame.shape[1],
                    frame_height=frame.shape[0],
                    steering_angle_radians=steering_angle,
                )
                draw_control_panel(blended, command)
                cv2.imshow("STEERING", rotate_steering_wheel(steering_image, steering_angle))
                cv2.imshow("VIDEO - PERCEPTION & CONTROL DEMO", blended)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("Stopped by user.")
                    break
            frame_count += 1
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
