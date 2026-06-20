"""
ResNet50 Brain Tumor Classification - Evaluation Only
Loads pre-trained model and prints metrics on test set
"""
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
import os
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from pathlib import Path

# ==================== CONFIGURATION ====================
DATASET_TEST_PATH = "E:/Ideathon/Ideathon_2k26/dataset/Testing"
MODEL_PATH = r"E:\Fingervein\resnet50_trained.pth"  # Your trained model file
BATCH_SIZE = 32
IMAGE_SIZE = 224
CLASSES = ['glioma', 'meningioma', 'pituitary', 'notumor']
NUM_CLASSES = 4


# ==================== DATA LOADING ====================
class BrainTumorDataset(Dataset):
    def __init__(self, data_dir, transform=None):
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.images = []
        self.labels = []
        self._load_data()

    def _load_data(self):
        """Load images and labels from directory structure"""
        for class_idx, class_name in enumerate(CLASSES):
            class_dir = self.data_dir / class_name
            if not class_dir.exists():
                print(f"Warning: {class_dir} not found")
                continue

            # Get all image files
            image_files = list(class_dir.glob('*.jpg')) + list(class_dir.glob('*.png'))
            if not image_files:
                print(f"Warning: No images found in {class_dir}")
                continue

            self.images.extend(image_files)
            self.labels.extend([class_idx] * len(image_files))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        label = self.labels[idx]

        # Load and convert image
        image = Image.open(img_path).convert('RGB')

        if self.transform:
            image = self.transform(image)

        return image, label


def get_test_loader():
    """Create test dataloader"""
    # Data transformation
    test_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    # Create dataset
    test_dataset = BrainTumorDataset(DATASET_TEST_PATH, test_transform)

    print(f"Test samples: {len(test_dataset)}")

    # Create dataloader
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=2
    )

    return test_loader


# ==================== MODEL ====================
def load_resnet50():
    """Load pre-trained ResNet50 model"""
    # Create model architecture
    model = models.resnet50(weights=None)  # Don't load ImageNet weights

    # Replace the final fully connected layer to match our classes
    num_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(num_features, 512),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(512, NUM_CLASSES)
    )

    return model


# ==================== EVALUATION ====================
def evaluate_model():
    """Evaluate pre-trained model on test set"""
    # Check CUDA availability
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Check if model exists
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model file '{MODEL_PATH}' not found!")
        print("Please make sure the trained model exists in the current directory.")
        return

    # Load data
    print("\nLoading test dataset...")
    test_loader = get_test_loader()

    # Create and load model
    print("Loading ResNet50 model...")
    model = load_resnet50()
    model = model.to(device)

    # Load trained weights
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()
    print(f"Model loaded from: {MODEL_PATH}")

    # Evaluation
    print("\n" + "=" * 60)
    print("Evaluating ResNet50 on Test Set")
    print("=" * 60)

    all_preds = []
    all_targets = []
    all_probs = []

    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            probs = torch.softmax(outputs, dim=1)
            _, predicted = outputs.max(1)

            all_preds.extend(predicted.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    # Convert to numpy arrays
    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)
    all_probs = np.array(all_probs)

    # Calculate overall metrics
    accuracy = 100. * accuracy_score(all_targets, all_preds)
    precision = 100. * precision_score(all_targets, all_preds, average='weighted')
    recall = 100. * recall_score(all_targets, all_preds, average='weighted')
    f1 = 100. * f1_score(all_targets, all_preds, average='weighted')

    # Calculate per-class metrics
    precision_per_class = precision_score(all_targets, all_preds, average=None) * 100
    recall_per_class = recall_score(all_targets, all_preds, average=None) * 100
    f1_per_class = f1_score(all_targets, all_preds, average=None) * 100

    # Confusion matrix
    cm = confusion_matrix(all_targets, all_preds)

    # Print results
    print("\n" + "=" * 60)
    print("RESNET50 PERFORMANCE METRICS")
    print("=" * 60)

    print(f"\nOVERALL METRICS:")
    print(f"{'-' * 40}")
    print(f"Accuracy:  {accuracy:6.2f}%")
    print(f"Precision: {precision:6.2f}%")
    print(f"Recall:    {recall:6.2f}%")
    print(f"F1-Score:  {f1:6.2f}%")

    print(f"\nPER-CLASS METRICS:")
    print(f"{'-' * 40}")
    for i, class_name in enumerate(CLASSES):
        print(f"{class_name:15} | Precision: {precision_per_class[i]:5.1f}% | "
              f"Recall: {recall_per_class[i]:5.1f}% | F1: {f1_per_class[i]:5.1f}%")

    print(f"\nCONFUSION MATRIX (Rows: True, Columns: Predicted):")
    print(f"{'-' * 40}")
    print("         " + " ".join([f"{c:8}" for c in CLASSES]))
    for i, row in enumerate(cm):
        print(f"{CLASSES[i]:9} " + " ".join([f"{val:8}" for val in row]))

    # Calculate class distribution
    print(f"\nCLASS DISTRIBUTION:")
    print(f"{'-' * 40}")
    unique, counts = np.unique(all_targets, return_counts=True)
    for i, count in enumerate(counts):
        percentage = 100 * count / len(all_targets)
        print(f"{CLASSES[i]:15}: {count:4d} samples ({percentage:.1f}%)")

    # Calculate average probabilities per class
    print(f"\nAVERAGE PREDICTION CONFIDENCE PER CLASS:")
    print(f"{'-' * 40}")
    for i, class_name in enumerate(CLASSES):
        class_mask = all_targets == i
        if np.any(class_mask):
            avg_prob = np.mean(all_probs[class_mask, i]) * 100
            print(f"{class_name:15}: {avg_prob:5.1f}%")

    # Additional statistics
    print(f"\nADDITIONAL STATISTICS:")
    print(f"{'-' * 40}")
    print(f"Total test samples: {len(all_targets)}")
    print(f"Correct predictions: {np.sum(all_preds == all_targets)}")
    print(f"Incorrect predictions: {np.sum(all_preds != all_targets)}")
    print(f"Error rate: {100 - accuracy:.2f}%")

    # Most confident correct and incorrect predictions
    max_confidences = np.max(all_probs, axis=1)
    correct_mask = all_preds == all_targets

    if np.any(correct_mask):
        max_correct_conf = np.max(max_confidences[correct_mask]) * 100
        avg_correct_conf = np.mean(max_confidences[correct_mask]) * 100
        print(f"Max confidence (correct): {max_correct_conf:.1f}%")
        print(f"Avg confidence (correct): {avg_correct_conf:.1f}%")

    if np.any(~correct_mask):
        max_incorrect_conf = np.max(max_confidences[~correct_mask]) * 100
        avg_incorrect_conf = np.mean(max_confidences[~correct_mask]) * 100
        print(f"Max confidence (incorrect): {max_incorrect_conf:.1f}%")
        print(f"Avg confidence (incorrect): {avg_incorrect_conf:.1f}%")

    print("\n" + "=" * 60)
    print("EVALUATION COMPLETE")
    print("=" * 60)

    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'precision_per_class': precision_per_class,
        'recall_per_class': recall_per_class,
        'f1_per_class': f1_per_class,
        'confusion_matrix': cm,
        'total_samples': len(all_targets),
        'correct_predictions': np.sum(all_preds == all_targets)
    }


# ==================== MAIN ====================
def main():
    """Main function"""
    print("\n" + "=" * 60)
    print("RESNET50 BRAIN TUMOR CLASSIFICATION - EVALUATION")
    print("=" * 60)

    try:
        results = evaluate_model()

        # Save results to file
        with open('resnet50_metrics.txt', 'w') as f:
            f.write("=" * 60 + "\n")
            f.write("RESNET50 PERFORMANCE METRICS\n")
            f.write("=" * 60 + "\n\n")
            f.write(f"OVERALL METRICS:\n")
            f.write(f"Accuracy:  {results['accuracy']:.2f}%\n")
            f.write(f"Precision: {results['precision']:.2f}%\n")
            f.write(f"Recall:    {results['recall']:.2f}%\n")
            f.write(f"F1-Score:  {results['f1_score']:.2f}%\n\n")

            f.write(f"PER-CLASS METRICS:\n")
            for i, class_name in enumerate(CLASSES):
                f.write(f"{class_name}: Precision={results['precision_per_class'][i]:.1f}%, "
                        f"Recall={results['recall_per_class'][i]:.1f}%, "
                        f"F1={results['f1_per_class'][i]:.1f}%\n")

            f.write(f"\nConfusion Matrix:\n")
            np.savetxt(f, results['confusion_matrix'], fmt='%d')

            f.write(f"\nTotal samples: {results['total_samples']}\n")
            f.write(f"Correct predictions: {results['correct_predictions']}\n")
            f.write(f"Accuracy: {results['accuracy']:.2f}%\n")

        print(f"\nMetrics saved to: resnet50_metrics.txt")

    except Exception as e:
        print(f"\nError during evaluation: {e}")
        print("Please check:")
        print("1. Model file 'resnet50_trained.pth' exists")
        print("2. Dataset path is correct")
        print("3. You have required packages installed")


if __name__ == "__main__":
    main()