# Artifacts : CS6651 : Project OASIS

OASIS is a prototype for recognizing hand gestures with a camera-assisted IMU
pipeline. During visible-hand operation, MediaPipe hand tracking labels gestures
from the camera stream and pairs those labels with time-aligned IMU windows.
After enough samples are collected, the system can fall back to IMU-only
inference when the hand is occluded or no longer visible.

The repository includes:

- ESP32 firmware for streaming MPU6050 IMU samples over UDP.
- ESP32-CAM firmware for streaming timestamped JPEG frames over UDP.
- A live Python pipeline for gesture detection, online adaptation, and dashboard
  visualization.
- Orientation-invariant feature extraction for IMU gesture windows.
- Collected feature datasets, trained model artifacts, and exploratory plots.

## Architecture

![OASIS architecture diagram](arch_diagram.png)

## Repository Layout

```text
.
├── arch_diagram.png             # System architecture diagram
├── pipeline.py                  # Live OASIS demo and online training loop
├── features.py                  # 88-D orientation-invariant IMU features
├── eda.py                       # Exploratory data analysis figure generator
├── eval_plots.py                # Presentation/evaluation figure generator
├── imu_streamer.ino             # ESP32-C3 + MPU6050 UDP streamer
├── cam_streamer.ino             # ESP32-CAM JPEG UDP streamer
├── data/                        # Collected labeled feature CSVs
├── models/                      # Foundation model, feature arrays, report
├── eda_plots/                   # Generated EDA plots
└── *.png, *.jpg, *.JPG, *.pdf   # Diagrams, screenshots, and project report
```

## Gesture Classes

The live pipeline recognizes:

- `tap`
- `swipe`
- `double_tap`

The checked-in foundation model report currently covers `tap` and `swipe` with
600 samples total, 5-fold CV accuracy of about `0.837`, and held-out accuracy of
`0.900`.

## Hardware

The full live demo expects two networked devices on the same Wi-Fi network as
the laptop running `pipeline.py`:

- ESP32-C3 with an MPU6050 IMU running `imu_streamer.ino`
- ESP32-CAM AI-Thinker module running `cam_streamer.ino`

Default UDP ports:

| Stream | Port |
| --- | ---: |
| IMU samples | `5005` |
| Camera JPEG chunks | `5006` |
| External labels | `5007` |

Before flashing the firmware, edit these constants in both `.ino` files:

```cpp
const char* WIFI_SSID = "YOUR_SSID";
const char* WIFI_PASS = "YOUR_PASS";
const char* PC_IP     = "YOUR_LAPTOP_IP";
```

The camera should be mounted roughly 45 degrees downward, pointing at the desk
surface where the hand rests. Hold the hand still for about one second before
gesturing so the tap baseline can initialize.

## Python Setup

Use Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate
pip install opencv-python mediapipe numpy scipy scikit-learn pandas matplotlib seaborn pyserial
```

`pipeline.py` downloads `hand_landmarker.task` from MediaPipe automatically on
first run if the file is missing.

## Running The Live Pipeline

Start the IMU and camera devices first, then run:

```bash
python pipeline.py
```

For serial IMU debugging instead of UDP:

```bash
python pipeline.py --transport serial
```

Dashboard controls:

| Key | Action |
| --- | --- |
| `1`, `2`, `3` | Select active user |
| `s` | Export current performance results |
| `q` | Quit and export results |

Exported performance results are written to timestamped folders under
`results_performance/`.

## Live Gesture Workflow

1. Keep the hand visible to enter Phase 1.
2. Rest the hand flat until the dashboard baseline reaches the armed state.
3. Perform taps, swipes, or double taps. Camera-derived labels are paired with
   IMU windows and added to the online training set.
4. Once enough labeled examples are available, the model retrains online.
5. Hide or occlude the hand to enter Phase 2, where IMU-only inference is used.

## Analysis And Figures

Generate exploratory plots from CSV files in `data/`:

```bash
python eda.py
```

Outputs are saved to `eda_plots/`.

Generate presentation/evaluation figures:

```bash
python eval_plots.py \
  --report ./models/training_report.json \
  --data ./data \
  --output ./presentation_figs
```

If a `logs/session_*.json` file exists, `eval_plots.py` can also use it for
session-level phase transitions, latency, confidence, and event timeline plots.

## Feature Format

`features.py` converts each IMU window into an 88-dimensional feature vector
using rotation-invariant quantities:

- Per-segment acceleration and gyro magnitude statistics
- Acceleration and gyro covariance eigenvalues and eigenvalue ratios
- Global spectral descriptors
- Acceleration/gyro cross-correlation
- Magnitude moments such as mean, standard deviation, skew, and kurtosis

CSV files in `data/` use this schema:

```text
label,f0,f1,...,f87
```

## Model Artifacts

`models/` contains:

- `foundation_model.pkl` - serialized scaler, classifier, label encoder, and
  metadata used by the live pipeline
- `foundation_X.npy` and `foundation_y.npy` - feature matrix and labels
- `training_report.json` - evaluation metrics and learning-curve data

The live pipeline loads these artifacts when present. If no foundation model is
available, it starts in Phase 1 and learns from newly collected labels.

## Notes

- Keep the ESP32 devices and laptop on the same network.
- The laptop firewall must allow incoming UDP traffic on ports `5005` and
  `5006`.
- The IMU streamer timestamps samples using NTP; the camera streamer does the
  same so the Python pipeline can align gesture labels with IMU windows.
- The live dashboard uses OpenCV windows, so it must be run in an environment
  with display access.
