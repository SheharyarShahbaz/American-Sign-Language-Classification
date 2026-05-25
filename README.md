# American Sign Language Recognition Using Deep Learning and Computer Vision

A real-time ASL alphabet recognition system built with Convolutional Neural Networks and OpenCV, capable of identifying 24 static hand gestures through a live webcam feed.

---

## Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Models](#models)
- [Results](#results)
- [Real-Time Detection](#real-time-detection)
- [Limitations](#limitations)
- [Future Work](#future-work)
- [Authors](#authors)

---

## Overview

Sign language is the primary means of communication for millions of deaf and hard-of-hearing people worldwide. This project bridges the communication gap between sign language users and non-users by building a system that recognizes ASL hand gestures in real time and displays the corresponding letter on screen.

The system supports **24 letters** of the ASL alphabet. Letters **J** and **Z** are excluded because they involve dynamic motion that cannot be captured from a single still image.

---

## Dataset

- 24 classes (one per static ASL letter)
- ~1,000 images per class — well balanced across all classes
- Images resized to **32×32 pixels**, stored as RGB (3 channels)
- Controlled, plain backgrounds with consistent lighting

### Preprocessing Steps

1. **Image Loading & Resizing** — All images loaded via OpenCV and resized to 32×32
2. **Normalization** — Pixel values scaled from [0, 255] to [0, 1] by dividing by 255
3. **Label Encoding** — String labels converted to integers via `LabelEncoder`
4. **One-Hot Encoding** — Integer labels converted to binary vectors via `to_categorical()`
5. **Shuffling** — Dataset shuffled with `np.random.seed(42)` for reproducibility
6. **Train/Test Split** — 67% training, 33% testing via `train_test_split()`

---

## Project Structure

```
ASL-Recognition/
│
├── FDS_PROJECT.ipynb        # Main notebook (data prep, training, evaluation)
├── FDS_Project_Report.pdf   # Full project report
├── README.md
│
├── dataset/                 # ASL image dataset (organized by letter)
│   ├── a/
│   ├── b/
│   └── ...
│
└── models/                  # Saved trained models
    ├── custom_cnn.h5
    └── vgg19_finetuned.h5
```

---

## Models

### 1. Custom CNN (from scratch)

A lightweight Sequential CNN built with Keras, trained for **10 epochs**.

| Layer | Details |
|---|---|
| Conv2D (32 filters, 3×3) | ReLU activation |
| MaxPooling2D | Spatial downsampling |
| Conv2D (32 filters, 3×3) | ReLU + Dropout (0.5) |
| MaxPooling2D | Spatial downsampling |
| Conv2D (64 filters, 3×3) | ReLU |
| MaxPooling2D | Spatial downsampling |
| Flatten | — |
| Dense (256) | ReLU + Dropout (0.5) |
| Dense (24) | Softmax output |

### 2. VGG19 with Transfer Learning

Built on top of VGG19 pre-trained on ImageNet, trained for **15 epochs** with a learning rate of `0.0001`.

- VGG19 base layers **frozen** to preserve learned low/mid-level features
- Custom classification head: Flatten → Dense (512, ReLU) → Dropout → BatchNorm → Dense (512, ReLU) → Dropout → BatchNorm → Dense (24, Softmax)
- Fine-tuned in a second pass at a lower learning rate for improved accuracy

---

## Results

| Model | Test Accuracy |
|---|---|
| Custom CNN | **97%** |
| VGG19 (frozen base) | 77% |
| VGG19 (fine-tuned) | **88%** |

### Custom CNN — Classification Report (macro avg)

| Metric | Score |
|---|---|
| Precision | 0.97 |
| Recall | 0.97 |
| F1-Score | 0.97 |

### Fine-Tuned VGG19 — Classification Report (macro avg)

| Metric | Score |
|---|---|
| Precision | 0.89 |
| Recall | 0.88 |
| F1-Score | 0.88 |

Notable observations:
- Best performing classes: **B**, **I**, **W** (F1 ≥ 0.95)
- Most challenging class: **G** (F1 = 0.72), due to visual similarity with other gestures

---

## Real-Time Detection

The trained model is integrated with **OpenCV** for live webcam inference:

1. Webcam feed is captured frame by frame
2. A fixed **Region of Interest (ROI)** is defined where the hand gesture should appear
3. The ROI is flipped, converted to BGR, and smoothed with **Gaussian Blur**
4. The processed ROI is resized to 32×32 and passed to the model
5. The model returns a probability distribution over 24 classes
6. The predicted letter is displayed in **red** on screen; a **green bounding box** marks the ROI

### Dependencies

```bash
pip install tensorflow keras opencv-python numpy scikit-learn matplotlib
```

### Running the Notebook

```bash
jupyter notebook FDS_PROJECT.ipynb
```

---

## Limitations

- Only **static gestures** are supported — J and Z are excluded
- Trained on controlled images; performance may degrade under poor lighting or unusual camera angles
- Not yet optimized for mobile or edge deployment

---

## Future Work

- Add **RNN/LSTM** layers for dynamic gesture recognition (J, Z)
- Expand the dataset with diverse backgrounds and lighting conditions
- Deploy as a **mobile application** for real-world accessibility use
- Explore lighter architectures (MobileNet) for faster inference

---

## Authors

**Sheharyar Shahbaz**


*Submitted to: Mr. Naveed Jamil (Course Instructor)*
*Course: Fundamentals of Data Science*
