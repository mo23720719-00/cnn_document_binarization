# 16-Class Image Classification - Usage Guide

## 🎯 Quick Start Guide

### Step 1: Prepare Your Dataset

Your dataset should be structured as follows:

```
test_2.zip
├── class_1/
│   ├── img001.jpg
│   ├── img002.jpg
│   └── ...
├── class_2/
│   ├── img001.jpg
│   └── ...
...
└── class_16/
    ├── img001.jpg
    └── ...
```

**Important:** Each class should be in its own folder, and the folder names will be used as class labels.

### Step 2: Install Dependencies

```bash
# Install pip if not already installed
python3 -m pip install --user pip

# Install required packages
python3 -m pip install --user torch torchvision tqdm pillow numpy matplotlib
```

Or use the requirements file:

```bash
python3 -m pip install --user -r requirements.txt
```

### Step 3: Configure Training Parameters

Edit `config.ini` to match your setup:

```ini
[classification]
num_classes = 16                        # Number of classes in your dataset
image_size = 224                        # Image size (224x224)
batch_size = 32                         # Batch size (adjust based on GPU memory)
num_epochs = 50                         # Number of training epochs
learning_rate = 0.001                   # Learning rate
dataset_zip_path = ./test_2.zip        # Path to your dataset zip file
dataset_extract_path = ./dataset        # Where to extract the dataset
checkpoint_dir = ./checkpoints          # Where to save model checkpoints
num_workers = 4                         # Number of data loading workers
```

### Step 4: Train the Model

```bash
python3 train_classifier.py
```

**What happens during training:**

1. ✅ Dataset is automatically unpacked from the zip file
2. ✅ Dataset information is displayed (classes, image counts)
3. ✅ Data is split into train (80%) and validation (20%)
4. ✅ Model is created and training begins
5. ✅ Progress bars show loss and accuracy for each epoch
6. ✅ Best model is saved based on validation accuracy
7. ✅ Final model is saved after training completes

**Training Output Example:**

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

Total images: 2400
==================================================

Training on device: cuda
Number of epochs: 50
Training samples: 1920
Validation samples: 480
------------------------------------------------------------

Epoch 1/50 [Train]: 100%|████| 60/60 [00:15<00:00, loss: 2.75, acc: 15.21%]
Epoch 1/50 [Val]: 100%|██████| 15/15 [00:02<00:00, loss: 2.62, acc: 18.75%]

Epoch 1/50:
  Train Loss: 2.7543 | Train Acc: 15.21%
  Val Loss: 2.6234 | Val Acc: 18.75%
  ✓ New best model saved! (Val Acc: 18.75%)
------------------------------------------------------------
```

### Step 5: Run Inference

After training, use the trained model for predictions:

```bash
python3 inference_classifier.py
```

You'll be prompted to enter the path to a test image:

```
Enter path to test image (or press Enter to skip): /path/to/test/image.jpg

Prediction Results:
  Image: /path/to/test/image.jpg
  Predicted Class: class_5
  Confidence: 87.34%

Top 3 Predictions:
  class_5: 87.34%
  class_3: 8.21%
  class_7: 2.15%
```

## 📊 Understanding the Output

### Training Metrics

- **Train Loss**: How well the model fits the training data (lower is better)
- **Train Acc**: Accuracy on training data (higher is better)
- **Val Loss**: How well the model generalizes to unseen data (lower is better)
- **Val Acc**: Accuracy on validation data (higher is better, this is what matters!)

### Saved Files

After training, you'll find these files in the `checkpoints/` directory:

- `best_model.pth` - Model with the highest validation accuracy
- `final_model.pth` - Model after the last epoch
- `interrupted_checkpoint.pth` - Saved if you press Ctrl+C during training

## 🔧 Customization

### Adjust Batch Size

If you get **out of memory errors**, reduce the batch size:

```ini
batch_size = 16  # or even 8
```

If training is **too slow**, increase the batch size:

```ini
batch_size = 64  # or even 128 (if GPU memory allows)
```

### Change Image Size

For **faster training** (less accurate):

```ini
image_size = 128
```

For **better accuracy** (slower training):

```ini
image_size = 256
```

### Adjust Learning Rate

If **loss is not decreasing**:

```ini
learning_rate = 0.0001  # Lower learning rate
```

If **training is too slow**:

```ini
learning_rate = 0.01  # Higher learning rate (be careful!)
```

### Change Number of Epochs

For **quick testing**:

```ini
num_epochs = 10
```

For **better results**:

```ini
num_epochs = 100
```

## 🐛 Troubleshooting

### Problem: "Dataset zip not found"

**Solution:** Make sure the zip file path in `config.ini` is correct:

```ini
dataset_zip_path = ./test_2.zip  # Update this path
```

### Problem: "Out of memory error"

**Solution:** Reduce batch size or image size:

```ini
batch_size = 16
image_size = 128
```

### Problem: "No module named 'torch'"

**Solution:** Install PyTorch:

```bash
python3 -m pip install --user torch torchvision
```

### Problem: Training is very slow

**Solutions:**
1. Reduce image size: `image_size = 128`
2. Reduce batch size: `batch_size = 16`
3. Use GPU if available (automatic)
4. Reduce number of workers: `num_workers = 2`

### Problem: Accuracy is not improving

**Solutions:**
1. Train for more epochs: `num_epochs = 100`
2. Adjust learning rate: `learning_rate = 0.0001`
3. Check if dataset is balanced (similar number of images per class)
4. Add more training data

## 💡 Tips for Better Results

1. **Balanced Dataset**: Try to have similar number of images in each class
2. **More Data**: More training images = better accuracy
3. **Data Quality**: Use clear, well-lit images
4. **Patience**: Let the model train for enough epochs
5. **Monitor Validation**: Watch validation accuracy, not just training accuracy
6. **Early Stopping**: If validation accuracy stops improving, you can stop training

## 📝 Code Examples

### Using the Model in Your Own Code

```python
import torch
from PIL import Image
from models import SimpleCNN
from data_ingestion import get_val_transforms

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
    output = model(image_tensor)
    probabilities = torch.nn.functional.softmax(output, dim=1)
    predicted_class = probabilities.argmax(1).item()
    confidence = probabilities[0][predicted_class].item()

print(f"Predicted class: {predicted_class}")
print(f"Confidence: {confidence*100:.2f}%")
```

### Batch Prediction

```python
import torch
from torch.utils.data import DataLoader
from data_ingestion import ClassificationDataset, get_val_transforms

# Create dataset
transform = get_val_transforms(image_size=224)
dataset = ClassificationDataset(root_dir='./test_images', transform=transform)
dataloader = DataLoader(dataset, batch_size=32, shuffle=False)

# Load model
model = SimpleCNN(num_classes=16)
checkpoint = torch.load('checkpoints/best_model.pth')
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# Predict on all images
predictions = []
with torch.no_grad():
    for images, _ in dataloader:
        outputs = model(images)
        _, predicted = outputs.max(1)
        predictions.extend(predicted.tolist())

print(f"Predictions: {predictions}")
```

## 🎓 Understanding the Architecture

The **SimpleCNN** model consists of:

1. **4 Convolutional Blocks**: Extract features from images
   - Each block: Conv2D → BatchNorm → ReLU → MaxPool
   - Progressively increases channels: 3 → 32 → 64 → 128 → 256

2. **3 Fully Connected Layers**: Make final classification
   - FC1: 50176 → 512 (with dropout)
   - FC2: 512 → 256 (with dropout)
   - FC3: 256 → 16 (output layer)

3. **Dropout**: Prevents overfitting (50% dropout rate)

4. **BatchNorm**: Stabilizes training

**Total Parameters:** ~26 million

## 📚 Additional Resources

- **PyTorch Documentation**: https://pytorch.org/docs/
- **Torchvision Transforms**: https://pytorch.org/vision/stable/transforms.html
- **Image Classification Tutorial**: https://pytorch.org/tutorials/beginner/blitz/cifar10_tutorial.html

## 🤝 Need Help?

If you encounter any issues:

1. Check the error message carefully
2. Review the troubleshooting section above
3. Make sure all dependencies are installed
4. Verify your dataset structure is correct
5. Check the configuration in `config.ini`

Happy Training! 🚀
