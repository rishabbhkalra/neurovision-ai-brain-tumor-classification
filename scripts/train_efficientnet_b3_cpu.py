# ============================================================================
# BRAIN TUMOR CLASSIFICATION SYSTEM - CPU VERSION
# ============================================================================

import os

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Suppress TensorFlow warnings
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'  # Disable oneDNN warnings

# ============================================================================
# 1. IMPORT ALL REQUIRED LIBRARIES
# ============================================================================

print("🚀 Loading libraries...")

# Core imports
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import cv2
from PIL import Image
import random
import warnings

warnings.filterwarnings('ignore')

# TensorFlow imports
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, applications, callbacks, optimizers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import EfficientNetB3

# Sklearn imports
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.model_selection import train_test_split

# Utility imports
import itertools
import json
import time
from datetime import datetime

# Set random seeds for reproducibility
np.random.seed(42)
random.seed(42)
tf.random.set_seed(42)

print("✅ Libraries loaded successfully!")


# ============================================================================
# 2. CONFIGURATION SETTINGS
# ============================================================================

class Config:
    """Configuration class for the brain tumor classification system."""

    # Image parameters
    IMG_HEIGHT = 224
    IMG_WIDTH = 224
    IMG_CHANNELS = 3

    # Training parameters
    BATCH_SIZE = 32
    EPOCHS_FROZEN = 5  # Reduced for CPU training
    EPOCHS_FINE_TUNE = 10  # Reduced for CPU training
    LEARNING_RATE = 1e-4
    FINE_TUNE_LR = 1e-5
    VALIDATION_SPLIT = 0.2
    NUM_CLASSES = 4

    # Data paths (UPDATE THESE FOR YOUR SYSTEM)
    TRAIN_DIR = r'E:\Ideathon\Ideathon_2k26\dataset\Training'  # Update this path
    TEST_DIR = r'E:\Ideathon\Ideathon_2k26\dataset\Testing'  # Update this path

    # Output paths
    MODEL_SAVE_PATH = r'E:\Ideathon\Ideathon_2k26\MODELS\best_brain_tumor_model_cpu.h5'
    RESULTS_DIR = r'E:\Ideathon\Ideathon_2k26\RESULTS'

    # Class names
    CLASS_NAMES = ['Glioma', 'Meningioma', 'Pituitary', 'No Tumor']

    # Visualization colors
    COLORS = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']

    # Create results directory
    os.makedirs(RESULTS_DIR, exist_ok=True)


config = Config()


# ============================================================================
# 3. SYSTEM CHECK AND SETUP
# ============================================================================

def check_system():
    """Check system configuration and TensorFlow setup."""
    print("\n" + "=" * 60)
    print("SYSTEM CHECK")
    print("=" * 60)

    # TensorFlow info
    print(f"TensorFlow Version: {tf.__version__}")
    print(f"Keras Version: {keras.__version__}")

    # Check devices
    devices = tf.config.list_physical_devices()
    print(f"\nAvailable Devices:")
    for device in devices:
        print(f"  - {device}")

    # CPU/GPU info
    cpus = tf.config.list_physical_devices('CPU')
    gpus = tf.config.list_physical_devices('GPU')

    if cpus:
        print(f"\n✅ CPU detected: {len(cpus)} device(s)")
    else:
        print("\n❌ No CPU detected")

    if gpus:
        print(f"✅ GPU detected: {len(gpus)} device(s)")
        print("   Using GPU for training")
    else:
        print("⚠️  No GPU detected. Running on CPU (training will be slower).")

    # Memory info
    print(f"\nPython version: {tf.version.VERSION}")

    # Test basic TensorFlow operation
    print("\nTesting TensorFlow operations...")
    try:
        a = tf.constant([[1.0, 2.0], [3.0, 4.0]])
        b = tf.constant([[1.0, 1.0], [0.0, 1.0]])
        c = tf.matmul(a, b)
        print(f"✅ Basic TensorFlow operation successful")
    except Exception as e:
        print(f"❌ TensorFlow error: {e}")

    print("=" * 60)
    return len(gpus) > 0


# Run system check
has_gpu = check_system()


# ============================================================================
# 4. DATA PREPROCESSING VISUALIZATION
# ============================================================================

def visualize_preprocessing_pipeline():
    """Display step-by-step preprocessing of a sample MRI image."""
    print("\n📊 Generating preprocessing visualization...")

    # Try to find a sample image
    sample_image_path = None
    for root, dirs, files in os.walk(config.TRAIN_DIR):
        if files:
            for file in files:
                if file.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff')):
                    sample_image_path = os.path.join(root, file)
                    break
            if sample_image_path:
                break

    if not sample_image_path:
        print("⚠️  No sample image found. Creating dummy visualization...")
        # Create a dummy image for demonstration
        dummy_image = np.random.randint(0, 255, (300, 300, 3), dtype=np.uint8)
        sample_image_path = os.path.join(config.RESULTS_DIR, 'dummy_sample.jpg')
        cv2.imwrite(sample_image_path, cv2.cvtColor(dummy_image, cv2.COLOR_RGB2BGR))

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle('MRI Image Preprocessing Pipeline', fontsize=16, fontweight='bold')

    try:
        # 1. Original Image
        original_img = cv2.imread(sample_image_path)
        if original_img is None:
            raise ValueError("Could not read image")

        original_img = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)
        axes[0, 0].imshow(original_img)
        axes[0, 0].set_title(f'Original Image\nShape: {original_img.shape}',
                             fontsize=12, fontweight='bold')
        axes[0, 0].axis('off')

        # 2. Resized Image
        resized_img = cv2.resize(original_img, (config.IMG_WIDTH, config.IMG_HEIGHT))
        axes[0, 1].imshow(resized_img)
        axes[0, 1].set_title(f'Resized to {config.IMG_WIDTH}x{config.IMG_HEIGHT}',
                             fontsize=12, fontweight='bold')
        axes[0, 1].axis('off')

        # 3. Normalized Image
        normalized_img = resized_img / 255.0
        axes[1, 0].imshow(normalized_img)
        axes[1, 0].set_title('Normalized (Pixel values [0, 1])',
                             fontsize=12, fontweight='bold')
        axes[1, 0].axis('off')

        # 4. Augmented Image
        datagen = ImageDataGenerator(
            rotation_range=15,
            width_shift_range=0.1,
            height_shift_range=0.1,
            shear_range=0.1,
            zoom_range=0.1,
            horizontal_flip=True,
            fill_mode='nearest'
        )

        sample_img = np.expand_dims(resized_img, 0)
        sample_img = sample_img.astype('float32') / 255.0

        augmented_images = []
        for batch in datagen.flow(sample_img, batch_size=1):
            augmented_images.append(batch[0])
            if len(augmented_images) >= 1:
                break

        axes[1, 1].imshow(augmented_images[0])
        axes[1, 1].set_title('Augmented Image\n(Rotation + Shift + Flip)',
                             fontsize=12, fontweight='bold')
        axes[1, 1].axis('off')

    except Exception as e:
        print(f"⚠️  Error in visualization: {e}")
        for ax in axes.flat:
            ax.text(0.5, 0.5, 'Image not available',
                    horizontalalignment='center',
                    verticalalignment='center',
                    transform=ax.transAxes)
            ax.axis('off')

    plt.tight_layout()
    save_path = os.path.join(config.RESULTS_DIR, 'preprocessing_pipeline.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

    print(f"✅ Preprocessing visualization saved to: {save_path}")
    return True


# ============================================================================
# 5. DATA LOADING AND AUGMENTATION
# ============================================================================

def load_and_prepare_data():
    """Load and prepare the dataset with augmentation."""
    print("\n📁 Loading and preparing dataset...")

    # Check if directories exist
    if not os.path.exists(config.TRAIN_DIR):
        print(f"❌ Training directory not found: {config.TRAIN_DIR}")
        print("Please update the TRAIN_DIR path in the Config class.")
        return None, None, None

    if not os.path.exists(config.TEST_DIR):
        print(f"❌ Test directory not found: {config.TEST_DIR}")
        print("Please update the TEST_DIR path in the Config class.")
        return None, None, None

    # Count files in each directory
    def count_files(directory):
        count = 0
        for root, dirs, files in os.walk(directory):
            count += len([f for f in files if f.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff'))])
        return count

    train_count = count_files(config.TRAIN_DIR)
    test_count = count_files(config.TEST_DIR)

    print(f"Found {train_count} training images")
    print(f"Found {test_count} test images")

    if train_count == 0 or test_count == 0:
        print("❌ No images found in directories. Please check your dataset.")
        return None, None, None

    # Data augmentation for training
    train_datagen = ImageDataGenerator(
        rescale=1. / 255,
        validation_split=config.VALIDATION_SPLIT,
        rotation_range=20,
        width_shift_range=0.1,
        height_shift_range=0.1,
        shear_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True,
        brightness_range=[0.9, 1.1],
        fill_mode='nearest'
    )

    # Validation and test generators (only rescaling)
    val_test_datagen = ImageDataGenerator(rescale=1. / 255)

    try:
        # Training generator
        train_generator = train_datagen.flow_from_directory(
            config.TRAIN_DIR,
            target_size=(config.IMG_HEIGHT, config.IMG_WIDTH),
            batch_size=config.BATCH_SIZE,
            class_mode='categorical',
            subset='training',
            shuffle=True,
            seed=42
        )

        # Validation generator
        val_generator = train_datagen.flow_from_directory(
            config.TRAIN_DIR,
            target_size=(config.IMG_HEIGHT, config.IMG_WIDTH),
            batch_size=config.BATCH_SIZE,
            class_mode='categorical',
            subset='validation',
            shuffle=False,
            seed=42
        )

        # Test generator
        test_generator = val_test_datagen.flow_from_directory(
            config.TEST_DIR,
            target_size=(config.IMG_HEIGHT, config.IMG_WIDTH),
            batch_size=config.BATCH_SIZE,
            class_mode='categorical',
            shuffle=False
        )

        print(f"\n✅ Data loaded successfully:")
        print(f"   Training samples: {train_generator.samples}")
        print(f"   Validation samples: {val_generator.samples}")
        print(f"   Test samples: {test_generator.samples}")
        print(f"   Classes: {list(train_generator.class_indices.keys())}")

        # Plot class distribution
        plot_class_distribution(train_generator, val_generator, test_generator)

        return train_generator, val_generator, test_generator

    except Exception as e:
        print(f"❌ Error loading data: {e}")
        print("\nPlease ensure your dataset structure is:")
        print("brain_tumor_dataset/")
        print("├── Training/")
        print("│   ├── glioma/")
        print("│   ├── meningioma/")
        print("│   ├── pituitary/")
        print("│   └── notumor/")
        print("└── Testing/")
        print("    ├── glioma/")
        print("    ├── meningioma/")
        print("    ├── pituitary/")
        print("    └── notumor/")
        return None, None, None


def plot_class_distribution(train_gen, val_gen, test_gen):
    """Plot class distribution for train, validation, and test sets."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Get class counts
    train_counts = np.bincount(train_gen.classes)
    val_counts = np.bincount(val_gen.classes)
    test_counts = np.bincount(test_gen.classes)

    datasets = [train_counts, val_counts, test_counts]
    titles = ['Training Set', 'Validation Set', 'Test Set']
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']

    for idx, (ax, counts, title, color) in enumerate(zip(axes, datasets, titles, colors)):
        bars = ax.bar(range(len(counts)), counts, color=color)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlabel('Class', fontsize=12)
        ax.set_ylabel('Number of Images', fontsize=12)
        ax.set_xticks(range(len(counts)))
        ax.set_xticklabels(config.CLASS_NAMES, rotation=45, ha='right')

        # Add count labels on bars
        for bar, count in zip(bars, counts):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2., height,
                    f'{count}', ha='center', va='bottom')

    plt.suptitle('Dataset Class Distribution', fontsize=16, fontweight='bold')
    plt.tight_layout()
    save_path = os.path.join(config.RESULTS_DIR, 'class_distribution.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"✅ Class distribution plot saved to: {save_path}")


# ============================================================================
# 6. MODEL ARCHITECTURE
# ============================================================================

def build_efficientnet_model():
    """Build EfficientNet-B3 model with custom classification head."""
    print("\n🏗️ Building EfficientNet-B3 model...")

    try:
        # Load pre-trained EfficientNet-B3 without top layers
        base_model = EfficientNetB3(
            include_top=False,
            weights='imagenet',
            input_shape=(config.IMG_HEIGHT, config.IMG_WIDTH, config.IMG_CHANNELS),
            pooling='avg'
        )

        # Freeze the base model initially
        base_model.trainable = False

        # Create the model architecture
        inputs = keras.Input(shape=(config.IMG_HEIGHT, config.IMG_WIDTH, config.IMG_CHANNELS))

        # EfficientNet preprocessing (built into the model)
        x = applications.efficientnet.preprocess_input(inputs)

        # Base model
        x = base_model(x)

        # Add dropout for regularization
        x = layers.Dropout(0.3)(x)

        # Custom classification head
        x = layers.Dense(256, activation='relu', kernel_regularizer=keras.regularizers.l2(0.01))(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.4)(x)

        x = layers.Dense(128, activation='relu', kernel_regularizer=keras.regularizers.l2(0.01))(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.3)(x)

        # Output layer
        outputs = layers.Dense(config.NUM_CLASSES, activation='softmax')(x)

        # Create model
        model = keras.Model(inputs=inputs, outputs=outputs, name='Brain_Tumor_Classifier')

        # Compile model
        model.compile(
            optimizer=optimizers.Adam(learning_rate=config.LEARNING_RATE),
            loss='categorical_crossentropy',
            metrics=['accuracy',
                     keras.metrics.Precision(name='precision'),
                     keras.metrics.Recall(name='recall')]
        )

        print("✅ Model built successfully!")
        print(f"   Total layers: {len(model.layers)}")
        print(f"   Trainable layers: {len([l for l in model.layers if l.trainable])}")

        # Plot model architecture (simplified)
        try:
            keras.utils.plot_model(
                model,
                to_file=os.path.join(config.RESULTS_DIR, 'model_architecture.png'),
                show_shapes=True,
                show_layer_names=True,
                dpi=100
            )
            print(f"✅ Model architecture saved to: {os.path.join(config.RESULTS_DIR, 'model_architecture.png')}")
        except:
            print("⚠️  Could not save model architecture diagram")

        return model, base_model

    except Exception as e:
        print(f"❌ Error building model: {e}")
        return None, None


# ============================================================================
# 7. TRAINING UTILITIES
# ============================================================================

def create_callbacks():
    """Create callbacks for model training."""
    callbacks_list = [
        # Model checkpoint
        callbacks.ModelCheckpoint(
            filepath=config.MODEL_SAVE_PATH,
            monitor='val_accuracy',
            mode='max',
            save_best_only=True,
            verbose=1,
            save_weights_only=False
        ),

        # Early stopping
        callbacks.EarlyStopping(
            monitor='val_loss',
            patience=8,
            restore_best_weights=True,
            verbose=1
        ),

        # Reduce learning rate on plateau
        callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=4,
            min_lr=1e-7,
            verbose=1
        ),

        # CSV logger
        callbacks.CSVLogger(
            filename=os.path.join(config.RESULTS_DIR, 'training_log.csv'),
            separator=',',
            append=False
        )
    ]

    return callbacks_list


def train_model(model, train_generator, val_generator, base_model):
    """Train the model in two phases: frozen base then fine-tuning."""
    print("\n🎯 Starting model training...")
    start_time = time.time()

    try:
        # Phase 1: Train with frozen base
        print("\n" + "=" * 60)
        print("PHASE 1: Training with frozen base model")
        print("=" * 60)
        print(f"Epochs: {config.EPOCHS_FROZEN}")
        print(f"Learning rate: {config.LEARNING_RATE}")

        history_frozen = model.fit(
            train_generator,
            epochs=config.EPOCHS_FROZEN,
            validation_data=val_generator,
            callbacks=create_callbacks(),
            verbose=1
        )

        # Phase 2: Fine-tuning
        print("\n" + "=" * 60)
        print("PHASE 2: Fine-tuning")
        print("=" * 60)
        print(f"Epochs: {config.EPOCHS_FINE_TUNE}")
        print(f"Learning rate: {config.FINE_TUNE_LR}")

        # Unfreeze the top layers of the base model
        base_model.trainable = True

        # Freeze first 150 layers, unfreeze the rest
        for layer in base_model.layers[:150]:
            layer.trainable = False
        for layer in base_model.layers[150:]:
            layer.trainable = True

        # Recompile with lower learning rate
        model.compile(
            optimizer=optimizers.Adam(learning_rate=config.FINE_TUNE_LR),
            loss='categorical_crossentropy',
            metrics=['accuracy',
                     keras.metrics.Precision(name='precision'),
                     keras.metrics.Recall(name='recall')]
        )

        # Continue training
        history_fine_tune = model.fit(
            train_generator,
            initial_epoch=history_frozen.epoch[-1] + 1,
            epochs=history_frozen.epoch[-1] + 1 + config.EPOCHS_FINE_TUNE,
            validation_data=val_generator,
            callbacks=create_callbacks(),
            verbose=1
        )

        # Combine histories
        combined_history = {}
        for key in history_frozen.history.keys():
            if key in history_fine_tune.history:
                combined_history[key] = history_frozen.history[key] + history_fine_tune.history[key]

        training_time = time.time() - start_time
        print(f"\n✅ Training completed in {training_time:.2f} seconds")

        return model, combined_history

    except Exception as e:
        print(f"❌ Error during training: {e}")
        return None, None


# ============================================================================
# 8. VISUALIZATION FUNCTIONS
# ============================================================================

def plot_training_history(history):
    """Plot training and validation metrics."""
    print("\n📈 Plotting training history...")

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    metrics = [
        ('accuracy', 'val_accuracy', 'Accuracy'),
        ('loss', 'val_loss', 'Loss'),
        ('precision', 'val_precision', 'Precision'),
        ('recall', 'val_recall', 'Recall')
    ]

    for idx, (train_metric, val_metric, title) in enumerate(metrics):
        row = idx // 2
        col = idx % 2

        if train_metric in history and val_metric in history:
            axes[row, col].plot(history[train_metric], label=f'Training {title}',
                                color=config.COLORS[0], linewidth=2)
            axes[row, col].plot(history[val_metric], label=f'Validation {title}',
                                color=config.COLORS[1], linewidth=2)
            axes[row, col].set_title(f'{title} Curves', fontsize=14, fontweight='bold')
            axes[row, col].set_xlabel('Epoch', fontsize=12)
            axes[row, col].set_ylabel(title, fontsize=12)
            axes[row, col].legend()
            axes[row, col].grid(True, alpha=0.3)

            # Mark best validation score
            best_epoch = np.argmax(history[
                                       val_metric]) if 'accuracy' in val_metric or 'precision' in val_metric or 'recall' in val_metric else np.argmin(
                history[val_metric])
            best_value = history[val_metric][best_epoch]
            axes[row, col].axvline(x=best_epoch, color='red', linestyle='--', alpha=0.5)
            axes[row, col].text(best_epoch, best_value, f'Best: {best_value:.4f}',
                                ha='center', va='bottom', fontweight='bold')

    plt.suptitle('Model Training History', fontsize=16, fontweight='bold')
    plt.tight_layout()
    save_path = os.path.join(config.RESULTS_DIR, 'training_history.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"✅ Training history plot saved to: {save_path}")


def plot_confusion_matrix(y_true, y_pred):
    """Plot confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=config.CLASS_NAMES,
                yticklabels=config.CLASS_NAMES,
                cbar_kws={'label': 'Number of Samples'})

    plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)

    # Add accuracy text
    accuracy = np.trace(cm) / np.sum(cm)
    plt.text(0.5, -0.1, f'Overall Accuracy: {accuracy:.4f}',
             ha='center', va='center', transform=plt.gca().transAxes,
             fontsize=12, fontweight='bold')

    plt.tight_layout()
    save_path = os.path.join(config.RESULTS_DIR, 'confusion_matrix.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

    print(f"✅ Confusion matrix saved to: {save_path}")
    return cm


def plot_metrics_summary(metrics_dict):
    """Plot performance metrics as a bar chart."""
    metrics_names = list(metrics_dict.keys())
    metric_values = list(metrics_dict.values())

    plt.figure(figsize=(10, 6))
    bars = plt.bar(metrics_names, metric_values, color=config.COLORS[:len(metrics_names)])

    # Add value labels on bars
    for bar, value in zip(bars, metric_values):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                 f'{value:.4f}', ha='center', va='bottom',
                 fontweight='bold', fontsize=11)

    plt.title('Model Performance Metrics', fontsize=16, fontweight='bold')
    plt.ylabel('Score', fontsize=12)
    plt.ylim([0, 1.1])
    plt.grid(True, alpha=0.3, axis='y')

    # Add horizontal line at 0.9 for reference
    plt.axhline(y=0.9, color='red', linestyle='--', alpha=0.5, label='90% Threshold')
    plt.legend()

    plt.tight_layout()
    save_path = os.path.join(config.RESULTS_DIR, 'performance_metrics.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

    print(f"✅ Performance metrics plot saved to: {save_path}")


# ============================================================================
# 9. EVALUATION FUNCTIONS
# ============================================================================

def evaluate_model(model, test_generator):
    """Evaluate the model on test data."""
    print("\n📊 Evaluating model on test set...")

    try:
        # Get predictions
        print("Generating predictions...")
        y_pred_probs = model.predict(test_generator, verbose=1)
        y_pred = np.argmax(y_pred_probs, axis=1)
        y_true = test_generator.classes

        # Calculate metrics
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, average='weighted')
        recall = recall_score(y_true, y_pred, average='weighted')
        f1 = f1_score(y_true, y_pred, average='weighted')

        # Get class-wise metrics
        class_report = classification_report(y_true, y_pred,
                                             target_names=config.CLASS_NAMES,
                                             output_dict=True)

        # Create metrics dictionary
        metrics = {
            'Accuracy': accuracy,
            'Precision': precision,
            'Recall': recall,
            'F1-Score': f1
        }

        # Print results
        print("\n" + "=" * 60)
        print("MODEL EVALUATION RESULTS")
        print("=" * 60)
        print(f"\nOverall Metrics:")
        for metric, value in metrics.items():
            print(f"  {metric}: {value:.4f}")

        print(f"\n{'=' * 40}")
        print("Classification Report:")
        print(f"{'=' * 40}")
        print(classification_report(y_true, y_pred, target_names=config.CLASS_NAMES))

        # Plot confusion matrix
        cm = plot_confusion_matrix(y_true, y_pred)

        # Plot metrics
        plot_metrics_summary(metrics)

        return metrics, cm, class_report, y_true, y_pred

    except Exception as e:
        print(f"❌ Error during evaluation: {e}")
        return None, None, None, None, None


def visualize_sample_predictions(model, test_generator):
    """Visualize sample predictions with true and predicted labels."""
    print("\n👁️ Visualizing sample predictions...")

    try:
        # Get a batch of test data
        test_images, test_labels = next(test_generator)

        # Get predictions
        predictions = model.predict(test_images, verbose=0)
        predicted_classes = np.argmax(predictions, axis=1)
        true_classes = np.argmax(test_labels, axis=1)

        # Create figure
        fig, axes = plt.subplots(3, 4, figsize=(15, 12))
        fig.suptitle('Sample Predictions on Test Data', fontsize=16, fontweight='bold')

        for i, ax in enumerate(axes.flat):
            if i < len(test_images) and i < 12:
                # Display image
                ax.imshow(test_images[i])

                # Get labels
                true_label = config.CLASS_NAMES[true_classes[i]]
                pred_label = config.CLASS_NAMES[predicted_classes[i]]
                confidence = np.max(predictions[i])

                # Set title with color coding
                color = 'green' if true_label == pred_label else 'red'
                ax.set_title(f'True: {true_label}\nPred: {pred_label}\nConf: {confidence:.2f}',
                             color=color, fontsize=10)

                ax.axis('off')
            else:
                ax.axis('off')

        plt.tight_layout()
        save_path = os.path.join(config.RESULTS_DIR, 'sample_predictions.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()

        print(f"✅ Sample predictions saved to: {save_path}")
        return True

    except Exception as e:
        print(f"⚠️  Could not visualize predictions: {e}")
        return False


# ============================================================================
# 10. MAIN PIPELINE
# ============================================================================

def main():
    """Main execution pipeline for brain tumor classification."""
    print("\n" + "=" * 60)
    print("🧠 BRAIN TUMOR CLASSIFICATION SYSTEM")
    print("=" * 60)

    start_time = time.time()

    # Step 1: System check
    has_gpu = check_system()

    # Step 2: Visualize preprocessing
    visualize_preprocessing_pipeline()

    # Step 3: Load data
    train_generator, val_generator, test_generator = load_and_prepare_data()

    if train_generator is None or val_generator is None or test_generator is None:
        print("❌ Failed to load data. Exiting...")
        return

    # Step 4: Build model
    model, base_model = build_efficientnet_model()
    if model is None:
        print("❌ Failed to build model. Exiting...")
        return

    # Step 5: Train model
    trained_model, history = train_model(model, train_generator, val_generator, base_model)
    if trained_model is None:
        print("❌ Training failed. Exiting...")
        return

    # Step 6: Plot training history
    if history:
        plot_training_history(history)

    # Step 7: Evaluate model
    metrics, cm, class_report, y_true, y_pred = evaluate_model(trained_model, test_generator)

    # Step 8: Visualize predictions
    visualize_sample_predictions(trained_model, test_generator)

    # Step 9: Save results
    print("\n💾 Saving results...")

    # Create comprehensive results dictionary
    results = {
        'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        'system_info': {
            'tensorflow_version': tf.__version__,
            'keras_version': keras.__version__,
            'has_gpu': has_gpu,
            'cpu_count': len(tf.config.list_physical_devices('CPU'))
        },
        'model_info': {
            'base_model': 'EfficientNet-B3',
            'input_shape': (config.IMG_HEIGHT, config.IMG_WIDTH, config.IMG_CHANNELS),
            'num_classes': config.NUM_CLASSES,
            'trainable_params': trained_model.count_params()
        },
        'training_info': {
            'train_samples': train_generator.samples,
            'val_samples': val_generator.samples,
            'test_samples': test_generator.samples,
            'batch_size': config.BATCH_SIZE,
            'epochs_frozen': config.EPOCHS_FROZEN,
            'epochs_fine_tune': config.EPOCHS_FINE_TUNE
        },
        'performance_metrics': metrics if metrics else {},
        'class_wise_metrics': class_report if class_report else {},
        'confusion_matrix': cm.tolist() if cm is not None else []
    }

    # Save results to JSON
    results_path = os.path.join(config.RESULTS_DIR, 'model_results.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=4)

    total_time = time.time() - start_time

    # Final summary
    print("\n" + "=" * 60)
    print("✅ PROCESS COMPLETED SUCCESSFULLY!")
    print("=" * 60)
    print(f"\n📊 Performance Summary:")
    if metrics:
        for metric, value in metrics.items():
            print(f"  {metric}: {value:.4f}")

    print(f"\n📁 Output Files:")
    print(f"  - Model weights: {config.MODEL_SAVE_PATH}")
    print(f"  - Results JSON: {results_path}")
    print(f"  - Training log: {os.path.join(config.RESULTS_DIR, 'training_log.csv')}")
    print(f"  - Visualizations: {os.path.join(config.RESULTS_DIR, '*.png')}")

    print(f"\n⏱️  Total execution time: {total_time:.2f} seconds")

    # Load and display sample prediction
    print("\n🎯 Sample Prediction:")
    if test_generator is not None and trained_model is not None:
        try:
            # Get one batch
            test_batch, test_labels = next(test_generator)
            sample_pred = trained_model.predict(test_batch[:1], verbose=0)
            pred_class = np.argmax(sample_pred[0])
            true_class = np.argmax(test_labels[0])

            print(f"  True class: {config.CLASS_NAMES[true_class]}")
            print(f"  Predicted: {config.CLASS_NAMES[pred_class]}")
            print(f"  Confidence: {np.max(sample_pred[0]):.4f}")

            # Display class probabilities
            print(f"\n  Class Probabilities:")
            for i, class_name in enumerate(config.CLASS_NAMES):
                print(f"    {class_name}: {sample_pred[0][i]:.4f}")

        except Exception as e:
            print(f"  Could not generate sample prediction: {e}")

    print("\n" + "=" * 60)
    print("Thank you for using the Brain Tumor Classification System!")
    print("=" * 60)

    return trained_model, results


# ============================================================================
# 11. RUN THE PIPELINE
# ============================================================================

if __name__ == "__main__":
    # Run the main pipeline
    try:
        model, results = main()

        # Optional: Generate a simple report
        print("\n📋 Quick Report:")
        print("To use the trained model for predictions:")
        print("""
        from tensorflow import keras
        model = keras.models.load_model('best_brain_tumor_model_cpu.h5')

        # Preprocess your image
        import cv2
        img = cv2.imread('your_image.jpg')
        img = cv2.resize(img, (224, 224))
        img = img / 255.0
        img = np.expand_dims(img, axis=0)

        # Make prediction
        prediction = model.predict(img)
        class_idx = np.argmax(prediction[0])
        class_name = ['Glioma', 'Meningioma', 'Pituitary', 'No Tumor'][class_idx]
        confidence = prediction[0][class_idx]
        print(f'Prediction: {class_name} ({confidence:.2%})')
        """)

    except KeyboardInterrupt:
        print("\n\n⚠️  Process interrupted by user.")
    except Exception as e:
        print(f"\n❌ An error occurred: {e}")
        import traceback

        traceback.print_exc()