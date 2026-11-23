"""Shared input preprocessing for the steering-angle model."""

import cv2
import numpy as np

INPUT_WIDTH = 200
INPUT_HEIGHT = 66
ROAD_CROP_HEIGHT = 150


def preprocess_steering_frame(frame: np.ndarray) -> np.ndarray:
    """Crop, resize, and normalise one OpenCV BGR frame for DAVE-2."""
    if frame is None or frame.size == 0:
        raise ValueError("Cannot preprocess an empty steering frame.")

    road_crop = frame[-ROAD_CROP_HEIGHT:, :, :]
    resized = cv2.resize(road_crop, (INPUT_WIDTH, INPUT_HEIGHT))
    return resized.astype(np.float32) / 255.0
