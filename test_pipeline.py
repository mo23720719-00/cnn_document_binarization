"""
Test script to verify the entire pipeline works correctly
"""
import torch
import os
import tempfile
import shutil
from PIL import Image
import numpy as np

print("="*60)
print("Testing 16-Class Classification Pipeline")
print("="*60)

# Test 1: Model Creation
print("\n[Test 1] Testing Model Creation...")
from models import SimpleCNN

model = SimpleCNN(num_classes=16, input_channels=3)
print(f"✓ Model created successfully")
print(f"  Total parameters: {model.get_num_params():,}")
print(f"  Trainable parameters: {model.get_trainable_params():,}")

# Test 2: Forward Pass
print("\n[Test 2] Testing Forward Pass...")
dummy_input = torch.randn(4, 3, 224, 224)
output = model(dummy_input)
assert output.shape == (4, 16), f"Expected shape (4, 16), got {output.shape}"
print(f"✓ Forward pass successful")
print(f"  Input shape: {dummy_input.shape}")
print(f"  Output shape: {output.shape}")

# Test 3: Data Transforms
print("\n[Test 3] Testing Data Transforms...")
from data_ingestion import get_train_transforms, get_val_transforms

train_transform = get_train_transforms(image_size=224)
val_transform = get_val_transforms(image_size=224)
print(f"✓ Transforms created successfully")

# Create a dummy image and test transforms
dummy_image = Image.fromarray(np.random.randint(0, 255, (300, 300, 3), dtype=np.uint8))
transformed_train = train_transform(dummy_image)
transformed_val = val_transform(dummy_image)
assert transformed_train.shape == (3, 224, 224), f"Expected shape (3, 224, 224), got {transformed_train.shape}"
assert transformed_val.shape == (3, 224, 224), f"Expected shape (3, 224, 224), got {transformed_val.shape}"
print(f"✓ Transforms work correctly")
print(f"  Train transform output: {transformed_train.shape}")
print(f"  Val transform output: {transformed_val.shape}")

# Test 4: Dataset Creation (with dummy data)
print("\n[Test 4] Testing Dataset Creation...")
from data_ingestion import ClassificationDataset

# Create a temporary dataset directory
temp_dir = tempfile.mkdtemp()
dataset_dir = os.path.join(temp_dir, 'test_dataset')

# Create 16 class folders with dummy images
num_classes = 16
images_per_class = 5

for class_idx in range(num_classes):
    class_dir = os.path.join(dataset_dir, f'class_{class_idx:02d}')
    os.makedirs(class_dir, exist_ok=True)
    
    for img_idx in range(images_per_class):
        # Create a random image
        img_array = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        img = Image.fromarray(img_array)
        img.save(os.path.join(class_dir, f'image_{img_idx}.jpg'))

print(f"✓ Created dummy dataset with {num_classes} classes")
print(f"  Total images: {num_classes * images_per_class}")

# Create dataset
dataset = ClassificationDataset(root_dir=dataset_dir, transform=val_transform)
print(f"✓ Dataset created successfully")
print(f"  Number of samples: {len(dataset)}")
print(f"  Number of classes: {len(dataset.classes)}")
print(f"  Classes: {dataset.classes}")

# Test dataset indexing
sample_image, sample_label = dataset[0]
assert sample_image.shape == (3, 224, 224), f"Expected shape (3, 224, 224), got {sample_image.shape}"
assert isinstance(sample_label, int), f"Expected int label, got {type(sample_label)}"
print(f"✓ Dataset indexing works correctly")
print(f"  Sample image shape: {sample_image.shape}")
print(f"  Sample label: {sample_label}")

# Test 5: DataLoader
print("\n[Test 5] Testing DataLoader...")
from torch.utils.data import DataLoader

dataloader = DataLoader(dataset, batch_size=8, shuffle=True, num_workers=0)
print(f"✓ DataLoader created successfully")
print(f"  Batch size: 8")
print(f"  Number of batches: {len(dataloader)}")

# Test batch loading
for batch_images, batch_labels in dataloader:
    assert batch_images.shape[0] <= 8, f"Batch size should be <= 8"
    assert batch_images.shape[1:] == (3, 224, 224), f"Image shape should be (3, 224, 224)"
    print(f"✓ DataLoader batch loading works")
    print(f"  Batch images shape: {batch_images.shape}")
    print(f"  Batch labels shape: {batch_labels.shape}")
    break

# Test 6: Trainer Initialization
print("\n[Test 6] Testing Trainer Initialization...")
from data_processing import ClassificationTrainer

optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
trainer = ClassificationTrainer(
    model=model,
    train_loader=dataloader,
    val_loader=dataloader,
    optimizer=optimizer,
    device='cpu',
    num_epochs=2,
    checkpoint_dir=os.path.join(temp_dir, 'checkpoints')
)
print(f"✓ Trainer initialized successfully")
print(f"  Device: {trainer.device}")
print(f"  Number of epochs: {trainer.num_epochs}")

# Test 7: Single Training Step
print("\n[Test 7] Testing Single Training Step...")
model.train()
batch_images, batch_labels = next(iter(dataloader))
batch_images, batch_labels = batch_images.to(trainer.device), batch_labels.to(trainer.device)

optimizer.zero_grad()
outputs = model(batch_images)
loss = trainer.criterion(outputs, batch_labels)
loss.backward()
optimizer.step()

print(f"✓ Single training step successful")
print(f"  Loss: {loss.item():.4f}")

# Test 8: Loss Function
print("\n[Test 8] Testing Loss Function...")
criterion = torch.nn.CrossEntropyLoss()
dummy_outputs = torch.randn(4, 16)
dummy_targets = torch.randint(0, 16, (4,))
loss = criterion(dummy_outputs, dummy_targets)
print(f"✓ Loss function works correctly")
print(f"  Loss value: {loss.item():.4f}")

# Test 9: Prediction
print("\n[Test 9] Testing Prediction...")
model.eval()
with torch.no_grad():
    test_input = torch.randn(1, 3, 224, 224)
    test_output = model(test_input)
    probabilities = torch.nn.functional.softmax(test_output, dim=1)
    confidence, predicted = torch.max(probabilities, 1)

print(f"✓ Prediction works correctly")
print(f"  Predicted class: {predicted.item()}")
print(f"  Confidence: {confidence.item()*100:.2f}%")

# Test 10: Checkpoint Saving
print("\n[Test 10] Testing Checkpoint Saving...")
checkpoint_dir = os.path.join(temp_dir, 'checkpoints')
os.makedirs(checkpoint_dir, exist_ok=True)

checkpoint_path = os.path.join(checkpoint_dir, 'test_checkpoint.pth')
torch.save({
    'epoch': 0,
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'best_val_acc': 0.0,
    'history': {'train_loss': [], 'train_acc': []}
}, checkpoint_path)

assert os.path.exists(checkpoint_path), "Checkpoint file not created"
print(f"✓ Checkpoint saved successfully")
print(f"  Checkpoint path: {checkpoint_path}")

# Test 11: Checkpoint Loading
print("\n[Test 11] Testing Checkpoint Loading...")
checkpoint = torch.load(checkpoint_path, map_location='cpu')
model.load_state_dict(checkpoint['model_state_dict'])
print(f"✓ Checkpoint loaded successfully")

# Cleanup
print("\n[Cleanup] Removing temporary files...")
shutil.rmtree(temp_dir)
print(f"✓ Cleanup completed")

print("\n" + "="*60)
print("ALL TESTS PASSED! ✓")
print("="*60)
print("\nThe pipeline is ready to use!")
print("You can now run: python train_classifier.py")
print("="*60)
