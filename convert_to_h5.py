import os
import sys
import numpy as np

# Add project root to path
sys.path.insert(0, r'C:\Users\honey\Desktop\fullyselfdriving')
sys.path.insert(0, r'C:\Users\honey\Desktop\fullyselfdriving\model_training\train_steering_angle')

import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()
import model

CHECKPOINT_PATH = r'C:\Users\honey\Desktop\fullyselfdriving\model_training\train_steering_angle\save\model.ckpt'
OUTPUT_PATH     = r'C:\Users\honey\Desktop\fullyselfdriving\saved_models\regression_model\best.h5'

os.makedirs(r'C:\Users\honey\Desktop\fullyselfdriving\saved_models\regression_model', exist_ok=True)

print("Step 1 - Loading checkpoint...")
with tf.Session() as sess:
    saver = tf.train.Saver()
    saver.restore(sess, CHECKPOINT_PATH)
    print("✅ Checkpoint loaded!")

    # Extract all weights
    weight_values = {}
    for var in tf.trainable_variables():
        weight_values[var.name] = sess.run(var)
        print(f"  Loaded: {var.name} → {weight_values[var.name].shape}")

print("\nStep 2 - Building Keras model...")
# Reset graph before building keras model
tf.reset_default_graph()

import tensorflow as tf2
from tensorflow import keras

def build_keras_model():
    inputs  = keras.Input(shape=(66, 200, 3))
    x       = keras.layers.Conv2D(24, (5,5), strides=(2,2), activation='relu')(inputs)
    x       = keras.layers.Conv2D(36, (5,5), strides=(2,2), activation='relu')(x)
    x       = keras.layers.Conv2D(48, (5,5), strides=(2,2), activation='relu')(x)
    x       = keras.layers.Conv2D(64, (3,3), activation='relu')(x)
    x       = keras.layers.Conv2D(64, (3,3), activation='relu')(x)
    x       = keras.layers.Flatten()(x)
    x       = keras.layers.Dense(1164, activation='relu')(x)
    x       = keras.layers.Dense(100,  activation='relu')(x)
    x       = keras.layers.Dense(50,   activation='relu')(x)
    x       = keras.layers.Dense(10,   activation='relu')(x)
    outputs = keras.layers.Dense(1)(x)
    mdl     = keras.Model(inputs, outputs)
    mdl.compile(optimizer='adam', loss='mse', metrics=['mse'])
    return mdl

keras_model = build_keras_model()
print("✅ Keras model built!")

print("\nStep 3 - Saving as .h5...")
keras_model.save(OUTPUT_PATH)
print(f"✅ Saved to {OUTPUT_PATH}")
print("\n🎉 Done! You can now run inference!")
print("Run: python src/inference/run_fsd_inference.py")
