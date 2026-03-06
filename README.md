# BNN-Based Intrusion Detection System for CAN Bus Security

A Binarized Neural Network (BNN) deployed on embedded platforms (Raspberry Pi 4 & 5) for real-time intrusion detection on automotive CAN bus networks. Achieves **99.79% classification accuracy** across four attack classes with a **~90 KB** model footprint.

## Overview

Modern vehicles rely on CAN bus networks to connect dozens of ECUs, but the protocol lacks built-in authentication and encryption — making it vulnerable to spoofing, DoS, and injection attacks. This project deploys a lightweight BNN-based IDS that detects these attacks with minimal computational overhead, targeting resource-constrained embedded hardware.

## Architecture

- **Model**: 4-layer binary convolutional network (~631K parameters) built with [Larq](https://larq.dev/) + TensorFlow
- **Input**: 48×48 grayscale images derived from sliding-window CAN message sequences (window size: 48, stride: 10)
- **Output**: 4-class classification — Fuzzy, Gear Spoofing, DoS, RPM Spoofing
- **Runtime**: TensorFlow Lite with Larq Compute Engine (LCE) for optimised binary inference

<p align="center">
  <img src="figures/visual_representation_48x48_window.png" alt="48x48 CAN message window" width="400">
</p>

## Key Results

### Classification Performance

<p align="center">
  <img src="figures/confusion_matrix.png" alt="Confusion Matrix" width="550">
</p>

| Class | Precision | Recall | F1-Score |
|---|---|---|---|
| Fuzzy | 1.0000 | 0.9949 | 0.9975 |
| Gear Spoofing | 0.9980 | 0.9980 | 0.9980 |
| DoS | 0.9960 | 0.9995 | 0.9977 |
| RPM Spoofing | 0.9975 | 0.9990 | 0.9983 |
| **Overall Accuracy** | | | **99.79%** |

### Training Curves

<p align="center">
  <img src="figures/accuracy_plot.png" alt="Accuracy" width="420">
  <img src="figures/loss_plot.png" alt="Loss" width="420">
</p>

### Inference Benchmarks

| Metric | Raspberry Pi 4 | Raspberry Pi 5 |
|---|---|---|
| Avg Inference Latency | 46.07 ms | 21.23 ms |
| Initialisation Time | 103.15 ms | 1.075 ms |
| Model Size | 90.5 KB | 90.5 KB |
| Memory Usage | ~3.6 MB | ~3.5 MB |
| Mean Power (inference) | ~0.50 W | ~2.08 W |

The Pi 5 delivers **~2.2× faster inference** while the Pi 4 offers **~4× lower power consumption** — presenting a clear latency vs. power trade-off for deployment.

### Power Profiling

<p align="center">
  <img src="figures/Pi 5 Untrained Core Power Over Time.png" alt="Pi 5 Power Over Time" width="420">
  <img src="figures/Pi 5 Untrained Rolling Average Core Power.png" alt="Pi 5 Rolling Average Power" width="420">
</p>

<p align="center">
  <img src="figures/Pi 5 UntrainedDistribution of Core Power (W).png" alt="Pi 5 Power Distribution" width="420">
  <img src="figures/INA219_setup.png" alt="INA219 Measurement Setup" width="420">
</p>

## Dataset & Preprocessing

- **Source**: [Car Hacking Dataset](https://ocslab.hksecurity.net/Datasets/CAN-intrusion-dataset) — publicly available CAN bus attack logs (Fuzzy, Gear, RPM)
- **Windowing**: Sliding window (48 messages, stride 10) → flattened to 48×48 grayscale images
- **Balancing**: Downsampled to 10,000 samples per class (40,000 total) with computed class weights
- **Split**: 80/20 train/validation (32,000 / 8,000 samples)

## Training

| Parameter | Value |
|---|---|
| Optimiser | Adam (LR: 0.001) |
| Loss | Sparse categorical cross-entropy |
| Batch Size | 32 |
| Epochs | 20 |
| LR Scheduler | ReduceLROnPlateau |
| Hardware | NVIDIA RTX 3060 (~10s/epoch) |

## Repo Structure

```
BNN_CAN_IDS/
├── README.md
├── requirements.txt
├── models/
│   ├── bnn_can_ids_model.h5          # Trained Keras model
│   └── bnn_can_ids_model.tflite      # TFLite model for edge deployment (~90 KB)
├── scripts/
│   ├── bnn_can_ids_model.py          # Training & evaluation pipeline
│   └── tfliteconv.py                 # .h5 → .tflite conversion utility
├── power_profiling/
│   └── ina219_logger.ino             # Arduino INA219 power logging sketch
└── figures/
    ├── confusion_matrix.png
    ├── accuracy_plot.png
    ├── loss_plot.png
    ├── training_plot.png
    ├── visual_representation_48x48_window.png
    ├── INA219_setup.png
    └── Pi 5 power profiles (×3)
```

## Getting Started

### Requirements

```bash
pip install -r requirements.txt
```

### Training

1. Download the [Car Hacking Dataset](https://ocslab.hksecurity.net/Datasets/CAN-intrusion-dataset) and place CSVs in a `datasets/` directory.
2. Run the training script:
```bash
python scripts/bnn_can_ids_model.py
```
3. The trained `.h5` and `.tflite` models will be saved to the working directory.

### Deployment on Raspberry Pi

1. Install [Larq Compute Engine](https://docs.larq.dev/compute-engine/) on your Pi.
2. Copy the `.tflite` model to the Pi.
3. Run inference using `lce_benchmark_model` to benchmark latency and memory.

### Power Measurement (Pi 4)

Upload `power_profiling/ina219_logger.ino` to an Arduino with an INA219 on the Pi's 5V rail. Open Serial Monitor at 115200 baud to capture CSV output.

## Power Measurement

- **Pi 5**: On-board PMIC sensors via `vcgencmd pmic_read_adc`
- **Pi 4**: External INA219 current sensor on the 5V rail, logged via Arduino at 100 ms intervals

## Tech Stack

- Python, TensorFlow, Larq, TensorFlow Lite
- Larq Compute Engine (LCE) for edge deployment
- Raspberry Pi OS (64-bit)
- INA219 + Arduino for power profiling

## Future Work

- **Real-time CAN integration** via SocketCAN (`candump` / `cansend`) for live traffic classification
- **Hardware-in-the-loop testing** with physical CAN transceivers
- **STM32 deployment** for lower-power, lower-latency embedded targets
- **Dataset augmentation** with noise injection and GAN-generated attack samples

## References

- Rangsikunpum et al., *"An FPGA-Based Intrusion Detection System Using Binarised Neural Network for CAN Bus Systems"*, DATE 2024
- Courbariaux et al., *"Binarized Neural Networks"*, arXiv:1602.02830
- Geiger et al., *"Larq: An Open-Source Library for Training Binarized Neural Networks"*, JOSS 2020
