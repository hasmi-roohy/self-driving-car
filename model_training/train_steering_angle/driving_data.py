"""Load labelled driving images using the shared steering preprocessing."""

import random
from pathlib import Path

import cv2
import numpy as np

from utils.preprocessing import preprocess_steering_frame

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = PROJECT_ROOT / "data" / "driving_dataset"
LABELS_PATH = DATASET_DIR / "data.txt"

train_batch_pointer = 0
val_batch_pointer = 0

xs = []
ys = []
with LABELS_PATH.open(encoding="utf-8") as labels_file:
    for line in labels_file:
        parts = line.split()
        if not parts:
            continue
        if len(parts) != 2:
            raise ValueError(f"Invalid label row in {LABELS_PATH}: {line!r}")
        xs.append(str(DATASET_DIR / parts[0]))
        ys.append(float(parts[1]) * np.pi / 180.0)

num_images = len(xs)
if num_images < 2:
    raise ValueError(f"Expected at least two labelled images in {LABELS_PATH}.")

examples = list(zip(xs, ys))
random.Random(42).shuffle(examples)
xs, ys = zip(*examples)

split_index = int(num_images * 0.8)
train_xs, train_ys = xs[:split_index], ys[:split_index]
val_xs, val_ys = xs[split_index:], ys[split_index:]
num_train_images = len(train_xs)
num_val_images = len(val_xs)


def _load_batch(image_paths, angles, pointer, batch_size):
    images = []
    labels = []
    for offset in range(batch_size):
        index = (pointer + offset) % len(image_paths)
        image_path = image_paths[index]
        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"Could not read training image: {image_path}")
        images.append(preprocess_steering_frame(image))
        labels.append([angles[index]])
    return images, labels


def LoadTrainBatch(batch_size):
    global train_batch_pointer
    images, labels = _load_batch(train_xs, train_ys, train_batch_pointer, batch_size)
    train_batch_pointer = (train_batch_pointer + batch_size) % num_train_images
    return images, labels


def LoadValBatch(batch_size):
    global val_batch_pointer
    images, labels = _load_batch(val_xs, val_ys, val_batch_pointer, batch_size)
    val_batch_pointer = (val_batch_pointer + batch_size) % num_val_images
    return images, labels
