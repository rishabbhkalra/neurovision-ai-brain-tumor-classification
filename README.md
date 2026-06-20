# NeuroVision AI: Brain Tumor MRI Classification Using Deep Learning

## Overview

NeuroVision AI is a deep learning-based brain MRI classification project designed to classify MRI scans into four categories:

* Glioma
* Meningioma
* Pituitary Tumor
* No Tumor

The project compares multiple transfer learning-based deep learning architectures for medical image classification, including ResNet50, DenseNet121, EfficientNet-B0, and EfficientNet-B3. The goal is to evaluate how different convolutional neural network architectures perform on multi-class brain tumor MRI classification.

This project is intended for research, academic, and prototype development purposes only. It is not intended for clinical diagnosis or direct medical decision-making.

## Problem Statement

Brain tumor diagnosis from MRI scans requires careful expert analysis. Manual interpretation can be time-consuming and may vary depending on radiologist experience and workload.

This project explores the use of deep learning to assist in classifying brain MRI images into tumor and non-tumor categories. By comparing multiple CNN architectures, the project aims to identify models that can achieve high classification performance while maintaining a reproducible training and evaluation pipeline.

## Dataset

The project uses a publicly available brain tumor MRI dataset containing approximately 7,023 labelled MRI images.

The dataset is organized into four classes:

```text
glioma
meningioma
pituitary
notumor
```

The dataset follows a folder-based structure with separate training and testing directories.

Expected dataset structure:

```text
dataset/
├── Training/
│   ├── glioma/
│   ├── meningioma/
│   ├── pituitary/
│   └── notumor/
│
└── Testing/
    ├── glioma/
    ├── meningioma/
    ├── pituitary/
    └── notumor/
```

The full MRI dataset is not included in this repository due to size constraints. Users should download the dataset separately and update the dataset paths inside the scripts before running them.

## Models Implemented

The following deep learning models are included in this project:

### 1. ResNet50

ResNet50 is implemented using PyTorch transfer learning. The final classification head is modified for four-class brain tumor classification.

### 2. DenseNet121

DenseNet121 is implemented using PyTorch. It uses dense connectivity between layers, which helps feature reuse and improves gradient flow during training.

### 3. EfficientNet-B0

EfficientNet-B0 is implemented using PyTorch transfer learning. It provides an efficient balance between accuracy and computational complexity.

### 4. EfficientNet-B3

EfficientNet-B3 is implemented using TensorFlow/Keras in a CPU-compatible training script. It is included for experimentation with EfficientNet scaling and TensorFlow-based workflows.

## Methodology

The project follows the below workflow:

1. Load MRI images from class-wise folders
2. Resize images to 224 × 224
3. Convert grayscale/medical images into RGB format where required
4. Apply image preprocessing and normalization
5. Apply data augmentation during training
6. Train transfer learning models
7. Evaluate models on the test dataset
8. Generate classification metrics
9. Visualize training history and confusion matrix

## Preprocessing and Augmentation

The preprocessing pipeline includes:

* Image resizing
* RGB conversion
* Tensor conversion
* ImageNet normalization for PyTorch models
* Random horizontal flipping
* Random rotation
* Train-validation split from the training dataset

These steps improve model generalization and ensure compatibility with pretrained CNN architectures.

## Results

The repository includes result visualizations and evaluation outputs in the `results/` folder.

```text
results/
├── class_distribution.png
├── preprocessing_pipeline.png
├── resnet50_confusion_matrix.png
├── resnet50_metrics.txt
└── training_history.png
```

The ResNet50 evaluation results included in this repository report:

* Accuracy: 97.56%
* Precision: 97.70%
* Recall: 97.56%
* F1-Score: 97.56%
* Test samples: 1,311
* Correct predictions: 1,279

According to the project documentation, EfficientNet-B0 achieved the best overall performance with approximately 98.55% accuracy.

## Project Structure

```text
neurovision_git/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── scripts/
│   ├── train_resnet50.py
│   ├── train_densenet121.py
│   ├── train_efficientnet_b0.py
│   ├── train_efficientnet_b3_cpu.py
│   └── evaluate_resnet50.py
│
├── results/
│   ├── class_distribution.png
│   ├── preprocessing_pipeline.png
│   ├── resnet50_confusion_matrix.png
│   ├── resnet50_metrics.txt
│   └── training_history.png
│
└── visualization/
    └── project_visuals/
```

## How to Run

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Update the dataset paths inside the scripts according to your local system.

Example paths to update:

```python
DATASET_TRAIN_PATH = "path/to/dataset/Training"
DATASET_TEST_PATH = "path/to/dataset/Testing"
```

### Train ResNet50

```bash
python scripts/train_resnet50.py
```

### Train DenseNet121

```bash
python scripts/train_densenet121.py
```

### Train EfficientNet-B0

```bash
python scripts/train_efficientnet_b0.py
```

### Train EfficientNet-B3 on CPU

```bash
python scripts/train_efficientnet_b3_cpu.py
```

### Evaluate ResNet50

```bash
python scripts/evaluate_resnet50.py
```

## Technologies Used

* Python
* PyTorch
* Torchvision
* TensorFlow/Keras
* OpenCV
* NumPy
* Pandas
* Scikit-learn
* Matplotlib
* Seaborn
* PIL

## Notes

The trained model weight files are not included in this repository to keep it lightweight.

Some scripts contain local dataset and output paths from the development environment. Users should update these paths before running the project.

This project is a research prototype and should not be used as a replacement for professional medical diagnosis.

## Future Work

Possible future improvements include:

* Adding Grad-CAM or explainable AI visualizations
* Creating a web-based upload and prediction interface
* Adding segmentation support using models such as U-Net or nnU-Net
* Improving evaluation with cross-validation
* Deploying the model using Flask, FastAPI, or Streamlit
* Comparing additional architectures such as Vision Transformers
* Adding model interpretability for clinical explainability

## Author

Rishabbh S Kalra
PSG Institute of Technology and Applied Research
