# 16-Class Image Classification with PyTorch

A simple and professional PyTorch implementation for multi-class image classification with 16 classes.

## 📋 Project Structure

```
.
├── config.ini                          # Configuration file
├── train_classifier.py                 # Main training script
├── inference_classifier.py             # Inference script
├── requirements.txt                    # Python dependencies
├── models/
│   └── model_definition/
│       └── simple_cnn.py              # SimpleCNN model architecture
├── data_ingestion/
│   └── dataset/
│       └── classification_dataset.py  # Dataset loader with augmentation
├── data_processing/
│   └── classification_trainer.py      # Training loop and validation
└── utils/
    └── dataset_utils.py               # Dataset utilities (unzip, info, etc.)
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare Your Dataset

Your dataset should be in a zip file (`test_2.zip`) with the following structure:

```
test_2.zip
├── class_1/
│   ├── image1.jpg
│   ├── image2.jpg
│   └── ...
├── class_2/
│   ├── image1.jpg
│   └── ...
...
└── class_16/
    ├── image1.jpg
    └── ...
```

### 3. Configure Training

Edit `config.ini` to set your parameters:

```ini
[classification]
num_classes = 16
image_size = 224
batch_size = 32
num_epochs = 50
learning_rate = 0.001
dataset_zip_path = ./test_2.zip
dataset_extract_path = ./dataset
checkpoint_dir = ./checkpoints
```

### 4. Train the Model

```bash
python train_classifier.py
```

The script will:
- ✅ Unpack the dataset from the zip file
- ✅ Display dataset information (classes, image counts)
- ✅ Split data into train/validation (80/20)
- ✅ Train the model with progress bars
- ✅ Save the best model based on validation accuracy
- ✅ Save checkpoints in `./checkpoints/`

### 5. Run Inference

```bash
python inference_classifier.py
```

## 🏗️ Model Architecture

**SimpleCNN** - A straightforward CNN architecture:

```
Input (3 x 224 x 224)
    ↓
Conv Block 1: Conv2d(3→32) + BatchNorm + ReLU + MaxPool
    ↓
Conv Block 2: Conv2d(32→64) + BatchNorm + ReLU + MaxPool
    ↓
Conv Block 3: Conv2d(64→128) + BatchNorm + ReLU + MaxPool
    ↓
Conv Block 4: Conv2d(128→256) + BatchNorm + ReLU + MaxPool
    ↓
Flatten
    ↓
FC1: Linear(50176→512) + ReLU + Dropout(0.5)
    ↓
FC2: Linear(512→256) + ReLU + Dropout(0.5)
    ↓
FC3: Linear(256→16)
    ↓
Output (16 classes)
```

**Total Parameters:** ~51M trainable parameters

## 📊 Data Augmentation

**Training Transforms:**
- Resize to 224x224
- Random horizontal flip (p=0.5)
- Random rotation (±15°)
- Color jitter (brightness, contrast, saturation, hue)
- Random affine transformation
- Normalization (ImageNet stats)

**Validation Transforms:**
- Resize to 224x224
- Normalization (ImageNet stats)

## 🎯 Training Features

- ✅ **Automatic train/val split** (80/20)
- ✅ **Progress bars** with loss and accuracy
- ✅ **Learning rate scheduling** (ReduceLROnPlateau)
- ✅ **Best model checkpointing** based on validation accuracy
- ✅ **Training history** tracking
- ✅ **GPU support** with automatic device detection
- ✅ **Keyboard interrupt handling** (saves checkpoint on Ctrl+C)

## 📈 Training Output Example

```
==============================================================
16-Class Image Classification Training
==============================================================

Configuration:
  Number of classes: 16
  Image size: 224x224
  Batch size: 32
  Number of epochs: 50
  Learning rate: 0.001
  Device: cuda

==============================================================
Step 1: Unpacking Dataset
==============================================================
Unpacking dataset from ./test_2.zip to ./dataset...
Dataset unpacked successfully to ./dataset

==================================================
DATASET INFORMATION
==================================================
Number of classes: 16

Class distribution:
  class_1: 150 images
  class_2: 145 images
  ...
  class_16: 160 images

Total images: 2400
==================================================

==============================================================
Step 2: Creating Datasets and DataLoaders
==============================================================
Total samples: 2400
Number of classes: 16
Classes: ['class_1', 'class_2', ..., 'class_16']

Dataset split:
  Training samples: 1920
  Validation samples: 480

DataLoaders created:
  Train batches: 60
  Validation batches: 15

==============================================================
Step 3: Creating Model
==============================================================
Model: SimpleCNN
Total parameters: 51,234,832
Trainable parameters: 51,234,832

==============================================================
Step 4: Training
==============================================================

Training on device: cuda
Number of epochs: 50
Training samples: 1920
Validation samples: 480
------------------------------------------------------------

Epoch 1/50 [Train]: 100%|████████| 60/60 [00:15<00:00, loss: 2.7543, acc: 15.21%]
Epoch 1/50 [Val]: 100%|██████████| 15/15 [00:02<00:00, loss: 2.6234, acc: 18.75%]

Epoch 1/50:
  Train Loss: 2.7543 | Train Acc: 15.21%
  Val Loss: 2.6234 | Val Acc: 18.75%
  ✓ New best model saved! (Val Acc: 18.75%)
------------------------------------------------------------
...
```

## 🔍 Inference Example

```python
from models import SimpleCNN
from data_ingestion import get_val_transforms
import torch
from PIL import Image

# Load model
model = SimpleCNN(num_classes=16)
checkpoint = torch.load('checkpoints/best_model.pth')
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# Prepare image
transform = get_val_transforms(image_size=224)
image = Image.open('test_image.jpg').convert('RGB')
image_tensor = transform(image).unsqueeze(0)

# Predict
with torch.no_grad():
    outputs = model(image_tensor)
    probabilities = torch.nn.functional.softmax(outputs, dim=1)
    confidence, predicted = torch.max(probabilities, 1)

print(f"Predicted class: {predicted.item()}")
print(f"Confidence: {confidence.item()*100:.2f}%")
```

## 🛠️ Customization

### Change Number of Classes

Edit `config.ini`:
```ini
num_classes = 10  # Change to your number of classes
```

### Adjust Hyperparameters

```ini
batch_size = 64        # Increase for faster training (if GPU memory allows)
learning_rate = 0.0001 # Lower for fine-tuning
num_epochs = 100       # More epochs for better convergence
image_size = 256       # Larger images for more detail
```

### Modify Model Architecture

Edit `models/model_definition/simple_cnn.py` to customize the CNN architecture.

## 📝 Key Features

1. **Simple and Clean Code**: Easy to understand and modify
2. **Professional Structure**: Modular design with separation of concerns
3. **Comprehensive Logging**: Detailed progress tracking and metrics
4. **Robust Error Handling**: Graceful handling of interruptions
5. **Flexible Configuration**: Easy parameter tuning via config file
6. **Production Ready**: Includes training, validation, and inference

## 🎓 Educational Value

This implementation demonstrates:
- PyTorch dataset and dataloader creation
- Custom CNN architecture design
- Training loop with validation
- Data augmentation techniques
- Model checkpointing and saving
- Learning rate scheduling
- Progress tracking with tqdm
- Configuration management

## 📦 Requirements

- Python 3.7+
- PyTorch 2.0+
- torchvision 0.15+
- Pillow 9.0+
- numpy 1.21+
- tqdm 4.65+

## 🤝 Contributing

Feel free to modify and extend this implementation for your specific needs!

## 📄 License

This project is provided as-is for educational and research purposes.
