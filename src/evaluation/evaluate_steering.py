"""Evaluate the exported steering model on the deterministic validation split."""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRAINING_DIR = PROJECT_ROOT / "model_training" / "train_steering_angle"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

import driving_data
from utils.preprocessing import preprocess_steering_frame

MODEL_PATH = PROJECT_ROOT / "saved_models" / "regression_model" / "best.h5"


@keras.utils.register_keras_serializable(package="fsd")
def bounded_steering_angle(raw_angle):
    """Load the final angle-bounding activation used by the converted model."""
    return 2.0 * tf.math.atan(raw_angle)


def load_batch(image_paths, labels):
    """Load one batch with exactly the preprocessing used at inference time."""
    images = []
    for image_path in image_paths:
        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"Could not read validation image: {image_path}")
        images.append(preprocess_steering_frame(image))
    return np.asarray(images, dtype=np.float32), np.asarray(labels, dtype=np.float32)


def evaluate(batch_size, max_samples=None):
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Converted model not found: {MODEL_PATH}")

    image_paths = driving_data.val_xs
    labels = driving_data.val_ys
    if max_samples is not None:
        image_paths = image_paths[:max_samples]
        labels = labels[:max_samples]
    sample_count = len(image_paths)
    if sample_count == 0:
        raise ValueError("No validation images are available for evaluation.")

    model = keras.models.load_model(
        MODEL_PATH,
        custom_objects={"bounded_steering_angle": bounded_steering_angle},
        compile=False,
    )

    absolute_errors = []
    squared_error_sum = 0.0
    preprocessing_seconds = 0.0
    prediction_seconds = 0.0
    start = time.perf_counter()

    for start_index in range(0, sample_count, batch_size):
        end_index = min(start_index + batch_size, sample_count)
        preprocess_start = time.perf_counter()
        images, actual = load_batch(image_paths[start_index:end_index], labels[start_index:end_index])
        preprocessing_seconds += time.perf_counter() - preprocess_start

        predict_start = time.perf_counter()
        predicted = np.asarray(model.predict_on_batch(images)).reshape(-1)
        prediction_seconds += time.perf_counter() - predict_start

        errors = predicted - actual
        absolute_errors.extend(np.abs(errors).tolist())
        squared_error_sum += float(np.square(errors).sum())
        print(f"Evaluated {end_index}/{sample_count} validation images", end="\r", flush=True)

    total_seconds = time.perf_counter() - start
    absolute_errors = np.asarray(absolute_errors, dtype=np.float64)
    mse_radians = squared_error_sum / sample_count
    mae_radians = float(absolute_errors.mean())
    rmse_radians = float(np.sqrt(mse_radians))
    to_degrees = 180.0 / np.pi

    results = {
        "samples": sample_count,
        "mae_radians": mae_radians,
        "mae_degrees": mae_radians * to_degrees,
        "rmse_radians": rmse_radians,
        "rmse_degrees": rmse_radians * to_degrees,
        "mse_radians_squared": mse_radians,
        "median_absolute_error_degrees": float(np.median(absolute_errors) * to_degrees),
        "within_5_degrees_percent": float((absolute_errors <= np.deg2rad(5)).mean() * 100.0),
        "within_10_degrees_percent": float((absolute_errors <= np.deg2rad(10)).mean() * 100.0),
        "preprocessing_seconds": preprocessing_seconds,
        "prediction_seconds": prediction_seconds,
        "end_to_end_seconds": total_seconds,
        "model_only_fps": sample_count / prediction_seconds,
        "model_only_latency_ms": prediction_seconds * 1000.0 / sample_count,
        "preprocess_and_model_fps": sample_count / total_seconds,
        "preprocess_and_model_latency_ms": total_seconds * 1000.0 / sample_count,
    }
    return results


def print_results(results):
    print("\n\nSteering-model validation results")
    print(f"Samples:                         {results['samples']}")
    print(f"MAE:                             {results['mae_degrees']:.3f} degrees ({results['mae_radians']:.5f} rad)")
    print(f"RMSE:                            {results['rmse_degrees']:.3f} degrees ({results['rmse_radians']:.5f} rad)")
    print(f"MSE:                             {results['mse_radians_squared']:.7f} rad^2")
    print(f"Median absolute error:           {results['median_absolute_error_degrees']:.3f} degrees")
    print(f"Predictions within 5 degrees:    {results['within_5_degrees_percent']:.2f}%")
    print(f"Predictions within 10 degrees:   {results['within_10_degrees_percent']:.2f}%")
    print(f"Model-only throughput:           {results['model_only_fps']:.2f} FPS")
    print(f"Model-only latency:              {results['model_only_latency_ms']:.2f} ms/frame")
    print(f"Preprocess + model throughput:   {results['preprocess_and_model_fps']:.2f} FPS")
    print(f"Preprocess + model latency:      {results['preprocess_and_model_latency_ms']:.2f} ms/frame")
    print("\nThese are steering-regression and steering-path runtime metrics only.")
    print("Detection precision/recall/mAP and safety false-stop/missed-hazard rates require labelled ground-truth scenes, which are not in this repository.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path where the numeric results are saved as JSON.",
    )
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")
    if args.max_samples is not None and args.max_samples < 1:
        parser.error("--max-samples must be at least 1")
    results = evaluate(args.batch_size, args.max_samples)
    print_results(results)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Results saved to: {args.output_json}")


if __name__ == "__main__":
    main()
