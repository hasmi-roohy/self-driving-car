# 🚗 Fully Self Driving — End-to-End Autonomous Driving System

An end-to-end autonomous driving pipeline that combines **deep learning steering prediction**, **real-time object detection**, and **lane segmentation** — all running on a single video feed.

---
## 📽️ Demo

| Demo 1 — Detection & Segmentation | Demo 2 — Steering Prediction | Demo 3 — Full Pipeline |
|---|---|---|
| [▶ Watch Video](https://github.com/hasmi-roohy/self-driving-car/releases/download/v1.0.0/demo1.mp4) | [▶ Watch Video](https://github.com/hasmi-roohy/self-driving-car/releases/download/v1.0.0/demo2.mp4) | [▶ Watch Video](https://github.com/hasmi-roohy/self-driving-car/releases/download/v1.0.0/demo3.mp4) |

> Full demo videos available in [Releases](https://github.com/hasmi-roohy/self-driving-car/releases/tag/v1.0.0)


---

## 🧠 How It Works

```
Road Video
    │
    ├──▶ YOLOv8n-seg     →  Lane segmentation overlay (blue mask)
    ├──▶ YOLOv8n         →  Object detection (cars, people, traffic lights...)
    └──▶ NVIDIA DAVE-2   →  Steering angle prediction → rotates steering wheel
```

### Pipeline Breakdown

1. **Lane Segmentation** — YOLOv8n-seg detects and overlays the drivable lane area as a blue mask on the video frame.
2. **Object Detection** — YOLOv8n draws bounding boxes around relevant objects: cars, people, buses, trucks, motorcycles, traffic lights, stop signs.
3. **Steering Prediction** — A custom-trained NVIDIA DAVE-2 CNN reads each frame and outputs a steering angle in radians. A steering wheel image rotates in a separate window to visualize the prediction.

---

## 🏗️ Project Structure

```
fullyselfdriving/
├── assets/
│   ├── steer-wheel.png              # Steering wheel image
│   └── v3.mp4                       # Demo video
├── data/
│   └── driving_dataset/             # Training images + data.txt labels
├── model_training/
│   └── train_steering_angle/
│       ├── model.py                 # NVIDIA DAVE-2 CNN (TF v1)
│       ├── loading_data.py          # Data loader + batch generator
│       ├── train.py                 # Training script
│       └── save/                    # TF v1 checkpoints (git ignored)
├── saved_models/
│   └── regression_model/
│       └── best.h5                  # Converted Keras model (git ignored)
├── src/
│   └── inference/
│       └── run_fsd_inference.py     # Main inference script
├── utils/
│   └── convert_model.py             # TF v1 checkpoint → Keras .h5 converter
├── setup.py
├── requirements.txt
└── README.md
```

---

## 🤖 Model Architecture — NVIDIA DAVE-2

Inspired by NVIDIA's [End to End Learning for Self-Driving Cars](https://arxiv.org/abs/1604.07316) paper.

| Layer | Type | Details |
|---|---|---|
| 1 | Conv2D | 5×5, 24 filters, stride 2, ReLU |
| 2 | Conv2D | 5×5, 36 filters, stride 2, ReLU |
| 3 | Conv2D | 5×5, 48 filters, stride 2, ReLU |
| 4 | Conv2D | 3×3, 64 filters, stride 1, ReLU |
| 5 | Conv2D | 3×3, 64 filters, stride 1, ReLU |
| 6 | Flatten | → 1152 values |
| 7 | Dense | 1164 neurons, Dropout, ReLU |
| 8 | Dense | 100 neurons, Dropout, ReLU |
| 9 | Dense | 50 neurons, Dropout, ReLU |
| 10 | Dense | 10 neurons, Dropout, ReLU |
| 11 | Output | 1 neuron → steering angle (radians) |

**Input**: `66 × 200 × 3` cropped and resized road image  
**Output**: Single float — steering angle in radians (`atan(x) × 2`)

---

## ⚙️ Setup & Installation

### 1. Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/fullyselfdriving.git
cd fullyselfdriving
```

### 2. Create a virtual environment
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac/Linux
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run project setup (creates all required folders)
```bash
python setup.py
```

---

## 🏋️ Training the Steering Model

### Dataset format
Place your dataset inside `data/driving_dataset/`. The `data.txt` file should look like:
```
image1.jpg  15.3
image2.jpg  -5.7
image3.jpg   0.0
```
Each line: `image_filename  steering_angle_in_degrees`

### Train
```bash
cd model_training/train_steering_angle
python train.py
```
Checkpoints are saved to `model_training/train_steering_angle/save/`.

### Convert checkpoint → Keras .h5
```bash
python utils/convert_model.py
```
Output saved to `saved_models/regression_model/best.h5`.

---

## 🎯 Running Inference

```bash
python src/inference/run_fsd_inference.py
```

Two windows will open:
- **VIDEO — SEGMENTATION & DETECTION** — live video with lane mask + bounding boxes
- **STEERING** — steering wheel rotating in real time

Press `q` to quit.

---

## 📦 Requirements

```
tensorflow>=2.10
keras
opencv-python
numpy
ultralytics
```

> YOLOv8 weights (`yolov8n.pt`, `yolov8n-seg.pt`) are auto-downloaded on first run.

---

## 🗂️ What's Git Ignored

```
data/                         # Dataset (too large)
saved_models/                 # Trained model weights
model_training/.../save/      # TF checkpoints
assets/*.mp4                  # Demo videos (too large)
*.pt                          # YOLO weights (auto-downloaded)
__pycache__/
```

---

## 📄 References

- [NVIDIA DAVE-2 Paper](https://arxiv.org/abs/1604.07316) — End to End Learning for Self-Driving Cars
- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- [Sully Chen's Dataset](https://github.com/SullyChen/driving-datasets)

---

## 👤 Author

**Hasmi** — built as a self-driving car deep learning project combining computer vision and end-to-end neural network steering.