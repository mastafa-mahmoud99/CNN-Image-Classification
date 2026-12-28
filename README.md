# CNN Image Classification Using TensorFlow & Keras

A Deep Learning Computer Vision project that classifies images into 10 categories using a custom Convolutional Neural Network (CNN).

## Project Overview

This project implements an end-to-end image classification pipeline using TensorFlow and Keras on the CIFAR-10 dataset.

## Dataset

- Dataset: CIFAR-10
- Training images: 50,000
- Image dimensions: 32 × 32
- Color channels: RGB
- Number of classes: 10

### Classes

Airplane, Automobile, Bird, Cat, Deer, Dog, Frog, Horse, Ship, Truck.

### Dataset Splitting

- 70% Training
- 15% Validation
- 15% Testing

## Model Architecture

The CNN architecture includes:

- Data Augmentation
- Image Normalization
- Three Convolutional Blocks
- Batch Normalization
- ReLU Activation
- Max Pooling
- Dropout Regularization
- Global Average Pooling
- Dense Classification Layer
- Softmax Output Layer

## Technologies

- Python
- TensorFlow
- Keras
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Streamlit

## Model Evaluation

The project includes:

- Training and Validation Curves
- Classification Report
- Precision, Recall and F1-score
- Confusion Matrix
- Misclassified Images Analysis

Evaluation results are available in the `models/` directory.

## Run Locally

### 1. Clone the Repository

```bash
git clone https://github.com/mastafa-mahmoud99/CNN-Image-Classification.git
cd CNN-Image-Classification
```

### 2. Create Virtual Environment

```bash
python -m venv .venv
```

### 3. Activate Environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 5. Run Streamlit Application

```bash
python -m streamlit run app/app.py
```

## Repository Structure

```text
CNN-Image-Classification/
│
├── app/
│   └── app.py
│
├── models/
│   ├── cifar10_cnn_final.keras
│   ├── class_names.json
│   ├── test_metrics.json
│   ├── classification_report.txt
│   └── confusion_matrix.csv
│
├── notebooks/
├── src/
├── reports/
├── requirements.txt
├── .gitignore
└── README.md
```

## Project Goal

To develop and evaluate a custom CNN model for multi-class image classification using TensorFlow and Keras.

---

**Author:** Deep Learning Project
