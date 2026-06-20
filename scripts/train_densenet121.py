"""
DenseNet121 Brain Tumor Classification - Standalone PyTorch Script
Directly runnable: python densenet121_cuda.py
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
import os
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import time
from pathlib import Path

# ==================== CONFIGURATION ====================
DATASET_TRAIN_PATH = "E:/Ideathon/Ideathon_2k26/dataset/Training"
DATASET_TEST_PATH = "E:/Ideathon/Ideathon_2k26/dataset/Testing"
BATCH_SIZE = 32
EPOCHS = 15
LEARNING_RATE = 1e-4
VAL_SPLIT = 0.2  # 20% for validation
IMAGE_SIZE = 224
CLASSES = ['glioma', 'meningioma', 'pituitary', 'notumor']
NUM_CLASSES = 4


# ==================== DATA LOADING ====================
class BrainTumorDataset(Dataset):
    def __init__(self, data_dir, transform=None, mode='train'):
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.mode = mode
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

            # For training, split into train/val
            if self.mode in ['train', 'val']:
                split_idx = int(len(image_files) * (1 - VAL_SPLIT))
                if self.mode == 'train':
                    selected_files = image_files[:split_idx]
                else:  # val
                    selected_files = image_files[split_idx:]
            else:  # test
                selected_files = image_files

            self.images.extend(selected_files)
            self.labels.extend([class_idx] * len(selected_files))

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


def get_data_loaders():
    """Create train, validation, and test dataloaders"""
    # Data transformations
    train_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    test_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    # Create datasets
    train_dataset = BrainTumorDataset(DATASET_TRAIN_PATH, train_transform, 'train')
    val_dataset = BrainTumorDataset(DATASET_TRAIN_PATH, test_transform, 'val')
    test_dataset = BrainTumorDataset(DATASET_TEST_PATH, test_transform, 'test')

    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")
    print(f"Test samples: {len(test_dataset)}")

    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    return train_loader, val_loader, test_loader


# ==================== MODEL ====================
def create_densenet121():
    """Create and configure DenseNet121 model"""
    # Load pretrained DenseNet121
    model = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)

    # Freeze all layers initially
    for param in model.parameters():
        param.requires_grad = False

    # Replace the classifier
    num_features = model.classifier.in_features
    model.classifier = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(num_features, 256),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(256, NUM_CLASSES)
    )

    # Unfreeze the last dense block and classifier
    for param in model.features.denseblock4.parameters():
        param.requires_grad = True
    for param in model.classifier.parameters():
        param.requires_grad = True

    return model


# ==================== TRAINING ====================
def train_model(model, train_loader, val_loader, device):
    """Train the model"""
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_val_acc = 0.0
    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []

    print("\n" + "=" * 60)
    print("Training DenseNet121")
    print("=" * 60)

    for epoch in range(EPOCHS):
        start_time = time.time()

        # Training phase
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for batch_idx, (inputs, targets) in enumerate(train_loader):
            inputs, targets = inputs.to(device), targets.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            _, predicted = outputs.max(1)
            train_total += targets.size(0)
            train_correct += predicted.eq(targets).sum().item()

        train_acc = 100. * train_correct / train_total
        train_loss = train_loss / len(train_loader)

        # Validation phase
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, targets)

                val_loss += loss.item()
                _, predicted = outputs.max(1)
                val_total += targets.size(0)
                val_correct += predicted.eq(targets).sum().item()

        val_acc = 100. * val_correct / val_total
        val_loss = val_loss / len(val_loader)

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), 'densenet121_trained.pth')

        # Store metrics
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)

        epoch_time = time.time() - start_time

        print(f'Epoch [{epoch + 1:02d}/{EPOCHS}] | '
              f'Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | '
              f'Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}% | '
              f'Time: {epoch_time:.2f}s')

    print(f"\nBest validation accuracy: {best_val_acc:.2f}%")

    # Plot training history
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss - DenseNet121')
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(train_accs, label='Train Acc')
    plt.plot(val_accs, label='Val Acc')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.title('Training and Validation Accuracy - DenseNet121')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig('densenet121_training_history.png', dpi=300, bbox_inches='tight')
    plt.show()

    return best_val_acc


# ==================== EVALUATION ====================
def evaluate_model(model, test_loader, device):
    """Evaluate model on test set"""
    model.eval()
    all_preds = []
    all_targets = []

    print("\n" + "=" * 60)
    print("Evaluating DenseNet121 on Test Set")
    print("=" * 60)

    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            _, predicted = outputs.max(1)

            all_preds.extend(predicted.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())

    # Calculate metrics
    accuracy = 100. * accuracy_score(all_targets, all_preds)
    precision = 100. * precision_score(all_targets, all_preds, average='weighted')
    recall = 100. * recall_score(all_targets, all_preds, average='weighted')
    f1 = 100. * f1_score(all_targets, all_preds, average='weighted')

    # Confusion matrix
    cm = confusion_matrix(all_targets, all_preds)

    # Print results
    print(f"\nTest Results:")
    print(f"Accuracy:  {accuracy:.2f}%")
    print(f"Precision: {precision:.2f}%")
    print(f"Recall:    {recall:.2f}%")
    print(f"F1-Score:  {f1:.2f}%")

    # Plot confusion matrix
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=CLASSES,
                yticklabels=CLASSES)
    plt.title('Confusion Matrix - DenseNet121')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig('densenet121_confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.show()

    return accuracy, precision, recall, f1


# ==================== MAIN ====================
def main():
    # Check CUDA availability
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"CUDA available: {torch.cuda.is_available()}")

    # Load data
    print("Loading dataset...")
    train_loader, val_loader, test_loader = get_data_loaders()

    # Create model
    print("Creating DenseNet121 model...")
    model = create_densenet121()
    model = model.to(device)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    # Train model
    train_model(model, train_loader, val_loader, device)

    # Load best model for evaluation
    if os.path.exists('densenet121_trained.pth'):
        model.load_state_dict(torch.load('densenet121_trained.pth', map_location=device))
        print("\nLoaded best model for evaluation")

    # Evaluate on test set
    evaluate_model(model, test_loader, device)

    print("\n" + "=" * 60)
    print("DenseNet121 training and evaluation complete!")
    print("Saved files:")
    print("1. densenet121_trained.pth - Model weights")
    print("2. densenet121_training_history.png - Training plots")
    print("3. densenet121_confusion_matrix.png - Confusion matrix")
    print("=" * 60)


if __name__ == "__main__":
    main()