# NeuroVision AI: Brain Tumor MRI Classification Using Deep Learning

## Overview

NeuroVision AI is a deep learning-based brain MRI classification project designed to classify MRI scans into four categories:

* Glioma
* Meningioma
* Pituitary Tumor
* No Tumor

The project compares multiple transfer learning architectures for medical image classification, including ResNet50, DenseNet121, EfficientNet-B0, and EfficientNet-B3. The objective is to evaluate the performance of different CNN-based models for multi-class brain tumor MRI classification.

This project is intended for academic, research, and prototype development purposes only. It is not intended for clinical diagnosis or direct medical decision-making.

## Problem Statement

Brain tumor classification from MRI scans requires expert interpretation and can be time-consuming. Deep learning models can assist in medical image analysis by learning visual patterns from labelled MRI images and classifying them into tumor and non-tumor categories.

This project explores transfer learning-based CNN models for automated brain tumor MRI classification.

## Dataset

The project uses a publicly available brain tumor MRI dataset containing approximately 7,023 labelled MRI images.

The dataset contains four classes:

```text
glioma
meningioma
pituitary
notumor
```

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

The following deep learning models are implemented and compared in this project:

### ResNet50

ResNet50 is implemented using PyTorch transfer learning. The final classification layer is modified for four-class MRI classification.

### DenseNet121

DenseNet121 is implemented using PyTorch transfer learning. DenseNet uses dense connections between layers, which supports feature reuse and improves gradient flow during training.

### EfficientNet-B0

EfficientNet-B0 is implemented using PyTorch transfer learning. It provides a strong balance between classification accuracy and computational efficiency.

According to the project documentation, EfficientNet-B0 achieved the best overall performance with approximately 98.55% accuracy.

### EfficientNet-B3

EfficientNet-B3 is implemented using TensorFlow/Keras in a CPU-compatible script. It is included for experimentation with EfficientNet scaling and TensorFlow-based workflows.

## Methodology

The project follows the below workflow:

1. Load MRI images from class-wise folders
2. Resize images to a fixed input size
3. Convert images into RGB format where required
4. Apply preprocessing and normalization
5. Apply data augmentation during training
6. Train transfer learning models
7. Evaluate models on the test dataset
8. Generate classification metrics
9. Visualize class distribution, preprocessing flow, training history, confusion matrix, and ROC curves

## Preprocessing and Augmentation

The preprocessing pipeline includes:

* Image resizing
* RGB conversion
* Tensor conversion
* ImageNet normalization for PyTorch models
* Random horizontal flipping
* Random rotation
* Train-validation split from the training dataset

These steps improve generalization and ensure compatibility with pretrained CNN architectures.

## Results

The `results/` folder contains the main evaluation and training outputs:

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

### Per-Class ResNet50 Metrics

| Class      | Precision | Recall | F1-Score |
| ---------- | --------: | -----: | -------: |
| Glioma     |     99.3% |  91.3% |    95.1% |
| Meningioma |     91.5% |  98.7% |    95.0% |
| Pituitary  |    100.0% |  99.7% |    99.8% |
| No Tumor   |     99.5% |  99.8% |    99.6% |

### Class Distribution

![Class Distribution](results/class_distribution.png)

### Preprocessing Pipeline

![Preprocessing Pipeline](results/preprocessing_pipeline.png)

### Training History

![Training History](results/training_history.png)

### ResNet50 Confusion Matrix

![ResNet50 Confusion Matrix](results/resnet50_confusion_matrix.png)

## Model Visualizations

The `visualization/` folder contains model-wise performance visualizations and ROC curve plots.

```text
visualization/
├── densenet.jpeg
├── efficientnetb0.jpeg
├── efficientnetb3.jpeg
├── resnet50accuracy.jpeg
├── roc curves.jpeg
├── roc_densenet.jpeg
├── roc_efficientnetb0.jpeg
├── roc_efficientnetb3.jpeg
└── roc_resnet50.jpeg
```

### DenseNet121 Performance

![DenseNet121 Performance](visualization/densenet.jpeg)

### EfficientNet-B0 Performance

![EfficientNet-B0 Performance](visualization/efficientnetb0.jpeg)

### EfficientNet-B3 Performance

![EfficientNet-B3 Performance](visualization/efficientnetb3.jpeg)

### ResNet50 Accuracy

![ResNet50 Accuracy](visualization/resnet50accuracy.jpeg)

### Combined ROC Curves

![Combined ROC Curves](visualization/roc%20curves.jpeg)

### ResNet50 ROC Curve

![ResNet50 ROC Curve](visualization/roc_resnet50.jpeg)

### DenseNet121 ROC Curve

![DenseNet121 ROC Curve](visualization/roc_densenet.jpeg)

### EfficientNet-B0 ROC Curve

![EfficientNet-B0 ROC Curve](visualization/roc_efficientnetb0.jpeg)

### EfficientNet-B3 ROC Curve

![EfficientNet-B3 ROC Curve](visualization/roc_efficientnetb3.jpeg)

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
    ├── densenet.jpeg
    ├── efficientnetb0.jpeg
    ├── efficientnetb3.jpeg
    ├── resnet50accuracy.jpeg
    ├── roc curves.jpeg
    ├── roc_densenet.jpeg
    ├── roc_efficientnetb0.jpeg
    ├── roc_efficientnetb3.jpeg
    └── roc_resnet50.jpeg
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
* Pillow

## Notes

The MRI dataset and trained model weight files are not included in this repository to keep it lightweight.

Some scripts contain local dataset and output paths from the development environment. Users should update these paths before running the project.

This project is a research prototype and should not be used as a replacement for professional medical diagnosis.

## Author

Rishabbh S Kalra
PSG Institute of Technology and Applied Research
