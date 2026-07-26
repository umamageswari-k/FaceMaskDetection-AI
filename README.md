# AI-Based Face Mask Detection System 😷

## Project Overview

This project is an **Artificial Intelligence-based Face Mask Detection System** that detects whether a person is wearing a face mask or not using **Computer Vision and Deep Learning**.

The system uses a **Convolutional Neural Network (CNN)** model to classify detected faces into two categories:

* 😷 With Mask
* 🚫 Without Mask

The trained deep learning model is integrated with **OpenCV** to perform real-time face mask detection using a webcam.

---

## Features

* Real-time face detection using OpenCV
* Face mask classification using a CNN deep learning model
* Detects:

  * Person wearing a mask
  * Person not wearing a mask
* Displays prediction confidence percentage
* Real-time webcam-based monitoring

---

## Technologies Used

* Python
* TensorFlow / Keras
* OpenCV
* NumPy
* CNN (Convolutional Neural Network)
* Haar Cascade Classifier

---

## Model Performance

* Model Type: CNN
* Accuracy: **86%**
* Input: Face images
* Output Classes:

  * With Mask
  * Without Mask

---

## Project Structure

```
FaceMaskDetection/
│
├── detect_mask.py
├── train.py
├── requirements.txt
├── README.md
│
├── saved_model/
│   └── mask_detector.keras
│
└── haarcascade_frontalface_default.xml
```

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/umamageswari-k/FaceMaskDetection-AI.git
```

### 2. Navigate to project folder

```bash
cd FaceMaskDetection-AI
```

### 3. Install required libraries

```bash
pip install -r requirements.txt
```

---

## How to Run

Run the detection program:

```bash
python detect_mask.py
```

The webcam will open and detect whether a person is wearing a mask or not.

---

## Future Improvements

* Improve model accuracy using larger datasets
* Apply transfer learning models like MobileNetV2
* Deploy as a web or mobile application
* Improve detection speed for real-time environments

---

## Author

**Uma Mageswari**

AI / Machine Learning Project
