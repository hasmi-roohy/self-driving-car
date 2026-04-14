import os
from setuptools import setup, find_packages

with open("requirements.txt") as f:
    required_packages = [l for l in f.read().splitlines() if l and not l.startswith("#")]

dirs = [
    'assets',
    'data/driving_dataset',        # ← keep as is, your dataset folder is driving_dataset
    'model_training/train_steering_angle/logs',
    'model_training/train_steering_angle/save',
    'saved_models/lane_segmentation_model',
    'saved_models/object_detection_model',
    'saved_models/regression_model',
    'src/inference',
    'src/models',
    'utils',
]

for d in dirs:
    os.makedirs(d, exist_ok=True)

setup(
    name="fullyselfdriving",       
    version="0.1.0",
    packages=find_packages(),
    install_requires=required_packages,
    python_requires=">=3.8",
)