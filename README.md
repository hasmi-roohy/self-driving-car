# 🚗 Fully Self Driving — End-to-End Autonomous Driving System

An autonomous-driving video prototype that combines **deep learning steering prediction**, **real-time perception**, and a **rule-based safety decision layer** on one video feed.

---
## 📽️ Demo

| Demo 1 |
|---|
| [▶ Watch Video](https://github.com/hasmi-roohy/self-driving-car/releases/download/v1.0.0/demo2.mp4) | 

> Full demo videos available in [Releases](https://github.com/hasmi-roohy/self-driving-car/releases/tag/v1.0.0)


---

## 🧠 How It Works

```
Road Video
    │
    ├──▶ YOLOv8n-seg     →  Instance-segmentation overlay
    ├──▶ YOLOv8n         →  Object detection (cars, people, traffic lights...)
    └──▶ NVIDIA DAVE-2   →  Steering proposal ─┐
                                                ├──▶ Safety decision → speed/brake/state display
    Detection results ──────────────────────────┘
```

### Pipeline Breakdown

1. **Instance Segmentation** — YOLOv8n-seg overlays masks for relevant detected road objects. The bundled COCO model is not a lane or drivable-area model.
2. **Object Detection** — YOLOv8n draws bounding boxes around relevant objects: cars, people, buses, trucks, motorcycles, traffic lights, stop signs.
3. **Steering Prediction** — A custom-trained NVIDIA DAVE-2 CNN reads each frame and outputs a steering angle in radians. A steering wheel image rotates in a separate window to visualize the prediction.
4. **Safety Decision (simulation only)** — A conservative rule-based controller combines detections with the steering proposal to display `DRIVE`, `CAUTION`, `SLOW`, or `STOP`, including target speed and brake percentage.

> The decision layer is for a video demonstration only. It does not control a physical vehicle and must not be used for real-world driving.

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
│       ├── driving_data.py          # Data loader + batch generator
│       ├── train.py                 # Training script
│       └── save/                    # TF v1 checkpoints (git ignored)
├── saved_models/
│   └── regression_model/
│       └── best.h5                  # Converted Keras model (git ignored)
├── src/
│   ├── control/
│   │   └── decision.py              # Simulation-only safety decision rules
│   └── inference/
│       └── run_fsd_inference.py     # Main inference script
├── utils/
│   └── preprocessing.py             # Shared train/inference preprocessing
├── convert_to_h5.py                 # TF v1 checkpoint → Keras .h5 converter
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

## ⚙️ Setup and Quick Start

TensorFlow `2.10.0` requires **Python 3.10 or older**. Python 3.10 is recommended for this project.

### Windows + Conda (recommended)

Create the environment once:

```powershell
conda create -p C:\fsd_env python=3.10 -y
conda activate C:\fsd_env
cd C:\Users\honey\Desktop\fullyselfdriving
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For later runs, activate the existing environment and start inference:

```powershell
conda activate C:\fsd_env
cd C:\Users\honey\Desktop\fullyselfdriving
python src\inference\run_fsd_inference.py
```

### Standard virtual environment

```bash
python -m venv .venv

# Windows PowerShell
.\.venv\Scripts\Activate.ps1

# macOS/Linux
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Required demo files

Before inference, confirm these files are present:

```powershell
Test-Path assets\v3.mp4
Test-Path assets\steer-wheel.png
Test-Path saved_models\regression_model\best.h5
```

All three commands must return `True`.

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
python model_training/train_steering_angle/train.py
```
Checkpoints are saved to `model_training/train_steering_angle/save/`.

### Convert checkpoint → Keras .h5
```bash
python convert_to_h5.py
```
Output saved to `saved_models/regression_model/best.h5`.

The converter transfers all trained TensorFlow v1 checkpoint weights and preserves the model's `2 × atan` output transform.

---

## 📊 Steering Evaluation

Evaluate the exported model on the deterministic 20% validation split:

```powershell
conda activate C:\fsd_env
python src\evaluation\evaluate_steering.py --batch-size 64 --output-json evaluation_results\steering_validation.json
```

Current checkpoint results, measured on **9,082 validation images**:

| Metric | Result |
|---|---:|
| MAE | 5.582° |
| RMSE | 10.993° |
| Median absolute error | 3.472° |
| Predictions within 5° | 62.39% |
| Predictions within 10° | 85.44% |
| Steering-model throughput, batch size 64 | 1,270 FPS |
| Steering preprocessing + model throughput | 417 FPS |

The throughput figures cover only steering preprocessing and steering prediction on this machine; they do not include YOLO or OpenCV rendering. The validation split is made from randomly shuffled frames, so it may contain visually similar adjacent driving frames in both train and validation sets. A split by complete route/trip is needed for a stronger generalisation claim.

Detection precision, recall, mAP, segmentation IoU, false-stop rate, and missed-hazard rate are not yet measured because the repository does not include bounding-box, segmentation-mask, or hazard-event ground-truth labels.

---

## 🎯 Running Inference

```bash
python src/inference/run_fsd_inference.py
```

Two windows will open:
- **VIDEO — PERCEPTION & CONTROL DEMO** — instance masks, detections, and the simulated driving decision
- **STEERING** — steering wheel rotating in real time

Press `q` to quit.

### Simulated decisions

| Perception result | Displayed state | Target speed | Brake |
|---|---:|---:|---:|
| No close hazards | `DRIVE` | 100% | 0% |
| Traffic light detected | `CAUTION` | 40% | 0% |
| Vehicle, bicycle, or motorcycle ahead | `SLOW` | 20–45% | 20–65% |
| Close person or stop sign | `STOP` | 0% | 100% |

The current YOLO model cannot identify traffic-light colour, estimate physical distance, track objects over time, or reliably identify lanes. These rules are intentionally conservative visual demonstrations rather than a road-safe controller.

---

## 📦 Requirements

```
tensorflow==2.10.0
opencv-python
numpy
ultralytics
```

> YOLOv8 weights (`yolov8n.pt`, `yolov8n-seg.pt`) are included in this workspace. Ultralytics can download them automatically if they are missing and internet access is available.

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
