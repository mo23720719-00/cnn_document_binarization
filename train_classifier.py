"""
Main training script for 16-class image classification
"""
import os
import configparser
import torch
from torch.utils.data import random_split

# Import custom modules
from models import SimpleCNN
from data_ingestion import create_dataloaders, ClassificationDataset, get_train_transforms, get_val_transforms
from data_processing import ClassificationTrainer
from utils import unpack_dataset, print_dataset_info


def main():
    """
    Main training function
    """
    print("="*60)
    print("16-Class Image Classification Training")
    print("="*60)
    
    # Load configuration
    config = configparser.ConfigParser()
    config.read('config.ini')
    
    # Get configuration parameters
    num_classes = config['classification'].getint('num_classes', 16)
    image_size = config['classification'].getint('image_size', 224)
    batch_size = config['classification'].getint('batch_size', 32)
    num_epochs = config['classification'].getint('num_epochs', 50)
    learning_rate = config['classification'].getfloat('learning_rate', 0.001)
    num_workers = config['classification'].getint('num_workers', 4)
    checkpoint_dir = config['classification'].get('checkpoint_dir', './checkpoints')
    
    # Dataset paths
    dataset_zip_path = config['classification'].get('dataset_zip_path', './test_2.zip')
    dataset_extract_path = config['classification'].get('dataset_extract_path', './dataset')
    
    print(f"\nConfiguration:")
    print(f"  Number of classes: {num_classes}")
    print(f"  Image size: {image_size}x{image_size}")
    print(f"  Batch size: {batch_size}")
    print(f"  Number of epochs: {num_epochs}")
    print(f"  Learning rate: {learning_rate}")
    print(f"  Device: {'cuda' if torch.cuda.is_available() else 'cpu'}")
    
    # Step 1: Unpack dataset
    print("\n" + "="*60)
    print("Step 1: Unpacking Dataset")
    print("="*60)
    
    if os.path.exists(dataset_zip_path):
        try:
            unpack_dataset(dataset_zip_path, dataset_extract_path)
            print_dataset_info(dataset_extract_path)
        except Exception as e:
            print(f"Error unpacking dataset: {e}")
            print(f"Please ensure the zip file exists at: {dataset_zip_path}")
            return
    else:
        print(f"Dataset zip not found at: {dataset_zip_path}")
        if os.path.exists(dataset_extract_path):
            print(f"Using existing dataset at: {dataset_extract_path}")
            print_dataset_info(dataset_extract_path)
        else:
            print("Please provide a valid dataset path in config.ini")
            return
    
    # Step 2: Create datasets and dataloaders
    print("\n" + "="*60)
    print("Step 2: Creating Datasets and DataLoaders")
    print("="*60)
    
    # Create full dataset
    full_dataset = ClassificationDataset(
        root_dir=dataset_extract_path,
        transform=get_train_transforms(image_size=image_size)
    )
    
    print(f"Total samples: {len(full_dataset)}")
    print(f"Number of classes: {len(full_dataset.classes)}")
    print(f"Classes: {full_dataset.classes}")
    
    # Split into train and validation (80-20 split)
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    
    train_dataset, val_dataset = random_split(
        full_dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    print(f"\nDataset split:")
    print(f"  Training samples: {len(train_dataset)}")
    print(f"  Validation samples: {len(val_dataset)}")
    
    # Create dataloaders
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    print(f"\nDataLoaders created:")
    print(f"  Train batches: {len(train_loader)}")
    print(f"  Validation batches: {len(val_loader)}")
    
    # Step 3: Create model
    print("\n" + "="*60)
    print("Step 3: Creating Model")
    print("="*60)
    
    model = SimpleCNN(num_classes=num_classes, input_channels=3)
    
    print(f"Model: SimpleCNN")
    print(f"Total parameters: {model.get_num_params():,}")
    print(f"Trainable parameters: {model.get_trainable_params():,}")
    
    # Step 4: Create optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    
    # Step 5: Create trainer
    print("\n" + "="*60)
    print("Step 4: Initializing Trainer")
    print("="*60)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    trainer = ClassificationTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        device=device,
        num_epochs=num_epochs,
        checkpoint_dir=checkpoint_dir
    )
    
    # Step 6: Train the model
    print("\n" + "="*60)
    print("Step 5: Training")
    print("="*60)
    
    try:
        trainer.train()
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user!")
        print("Saving checkpoint...")
        trainer.save_checkpoint('interrupted_checkpoint.pth')
        print("Checkpoint saved!")
    
    # Step 7: Save final model
    print("\n" + "="*60)
    print("Step 6: Saving Final Model")
    print("="*60)
    
    final_model_path = os.path.join(checkpoint_dir, 'final_model.pth')
    trainer.save_checkpoint('final_model.pth')
    print(f"Final model saved to: {final_model_path}")
    
    print("\n" + "="*60)
    print("Training Complete!")
    print("="*60)
    print(f"\nBest validation accuracy: {trainer.best_val_acc:.2f}%")
    print(f"Checkpoints saved in: {checkpoint_dir}")


if __name__ == "__main__":
    main()
