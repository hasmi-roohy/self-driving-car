"""Convert the trained TensorFlow v1 steering checkpoint into a Keras H5 model."""

import re
from pathlib import Path

import tensorflow as tf
from tensorflow import keras

PROJECT_ROOT = Path(__file__).resolve().parent
CHECKPOINT_PATH = PROJECT_ROOT / "model_training" / "train_steering_angle" / "save" / "model.ckpt"
OUTPUT_PATH = PROJECT_ROOT / "saved_models" / "regression_model" / "best.h5"


@keras.utils.register_keras_serializable(package="fsd")
def bounded_steering_angle(raw_angle):
    """Match the final `2 * atan(...)` operation in the TensorFlow v1 model."""
    return 2.0 * tf.math.atan(raw_angle)


def build_keras_model():
    inputs = keras.Input(shape=(66, 200, 3), name="road_image")
    x = keras.layers.Conv2D(24, (5, 5), strides=(2, 2), activation="relu", name="conv1")(inputs)
    x = keras.layers.Conv2D(36, (5, 5), strides=(2, 2), activation="relu", name="conv2")(x)
    x = keras.layers.Conv2D(48, (5, 5), strides=(2, 2), activation="relu", name="conv3")(x)
    x = keras.layers.Conv2D(64, (3, 3), activation="relu", name="conv4")(x)
    x = keras.layers.Conv2D(64, (3, 3), activation="relu", name="conv5")(x)
    x = keras.layers.Flatten(name="flatten")(x)
    x = keras.layers.Dense(1164, activation="relu", name="fc1")(x)
    x = keras.layers.Dense(100, activation="relu", name="fc2")(x)
    x = keras.layers.Dense(50, activation="relu", name="fc3")(x)
    x = keras.layers.Dense(10, activation="relu", name="fc4")(x)
    raw_angle = keras.layers.Dense(1, name="raw_steering_angle")(x)
    outputs = keras.layers.Activation(bounded_steering_angle, name="steering_angle")(raw_angle)
    return keras.Model(inputs, outputs, name="dave2_steering")


def checkpoint_variable_order(reader):
    """Return legacy unnamed TensorFlow variables in their creation order."""
    def sort_key(name):
        match = re.fullmatch(r"Variable(?:_(\d+))?", name)
        if not match:
            return (1, name)
        return (0, int(match.group(1) or 0))

    names = sorted(reader.get_variable_to_shape_map(), key=sort_key)
    legacy_variables = [name for name in names if re.fullmatch(r"Variable(?:_\d+)?", name)]
    if len(legacy_variables) != 20:
        raise ValueError(
            "Expected 20 steering-model variables in the checkpoint, found "
            f"{len(legacy_variables)}: {legacy_variables}"
        )
    return legacy_variables


def transfer_weights(model, reader):
    checkpoint_names = checkpoint_variable_order(reader)
    checkpoint_values = [reader.get_tensor(name) for name in checkpoint_names]
    target_layers = [layer for layer in model.layers if layer.weights]
    if len(target_layers) != 10:
        raise RuntimeError(f"Expected 10 weighted Keras layers, found {len(target_layers)}.")

    for layer, kernel, bias in zip(target_layers, checkpoint_values[::2], checkpoint_values[1::2]):
        expected_shapes = [tuple(weight.shape) for weight in layer.get_weights()]
        source_shapes = [kernel.shape, bias.shape]
        if expected_shapes != source_shapes:
            raise ValueError(
                f"Weight shape mismatch for {layer.name}: "
                f"checkpoint {source_shapes}, Keras {expected_shapes}."
            )
        layer.set_weights([kernel, bias])
        print(f"Transferred {layer.name}: {source_shapes}")


def main():
    if not Path(f"{CHECKPOINT_PATH}.index").is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}. Train the model before conversion."
        )

    print(f"Loading checkpoint: {CHECKPOINT_PATH}")
    reader = tf.train.load_checkpoint(str(CHECKPOINT_PATH))
    model = build_keras_model()
    transfer_weights(model, reader)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.save(OUTPUT_PATH)
    print(f"Saved converted steering model: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
