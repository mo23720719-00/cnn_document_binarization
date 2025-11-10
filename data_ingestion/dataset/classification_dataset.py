"""
Dataset loader for multi-class image classification
"""
import os
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms
from PIL import Image


class ClassificationDataset(Dataset):
    """
    Custom Dataset class for image classification
    Wraps torchvision.datasets.ImageFolder with additional functionality
    """
    
    def __init__(self, root_dir, transform=None):
        """
        Initialize the dataset
        
        Args:
            root_dir (str): Root directory containing class folders
            transform (callable, optional): Transform to apply to images
        """
        self.root_dir = root_dir
        self.transform = transform
        self.dataset = datasets.ImageFolder(root=root_dir, transform=transform)
        self.classes = self.dataset.classes
        self.class_to_idx = self.dataset.class_to_idx
        
    def __len__(self):
        """Return the total number of samples"""
        return len(self.dataset)
    
    def __getitem__(self, idx):
        """
        Get a sample from the dataset
        
        Args:
            idx (int): Index of the sample
        
        Returns:
            tuple: (image, label)
        """
        return self.dataset[idx]
    
    def get_class_name(self, idx):
        """
        Get class name from class index
        
        Args:
            idx (int): Class index
        
        Returns:
            str: Class name
        """
        return self.classes[idx]


def get_train_transforms(image_size=224, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]):
    """
    Get training data transforms with augmentation
    
    Args:
        image_size (int): Target image size
        mean (list): Mean values for normalization
        std (list): Standard deviation values for normalization
    
    Returns:
        torchvision.transforms.Compose: Composed transforms
    """
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])


def get_val_transforms(image_size=224, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]):
    """
    Get validation/test data transforms (no augmentation)
    
    Args:
        image_size (int): Target image size
        mean (list): Mean values for normalization
        std (list): Standard deviation values for normalization
    
    Returns:
        torchvision.transforms.Compose: Composed transforms
    """
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])


def create_dataloaders(train_dir, val_dir=None, batch_size=32, num_workers=4, image_size=224):
    """
    Create train and validation dataloaders
    
    Args:
        train_dir (str): Path to training data directory
        val_dir (str, optional): Path to validation data directory
        batch_size (int): Batch size
        num_workers (int): Number of worker processes
        image_size (int): Target image size
    
    Returns:
        tuple: (train_loader, val_loader, num_classes)
               val_loader is None if val_dir is not provided
    """
    # Create datasets
    train_dataset = ClassificationDataset(
        root_dir=train_dir,
        transform=get_train_transforms(image_size=image_size)
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = None
    if val_dir and os.path.exists(val_dir):
        val_dataset = ClassificationDataset(
            root_dir=val_dir,
            transform=get_val_transforms(image_size=image_size)
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True
        )
    
    num_classes = len(train_dataset.classes)
    
    return train_loader, val_loader, num_classes


def split_dataset(dataset_dir, train_ratio=0.8, val_ratio=0.2):
    """
    Split dataset into train and validation sets
    
    Args:
        dataset_dir (str): Path to dataset directory
        train_ratio (float): Ratio of training data
        val_ratio (float): Ratio of validation data
    
    Returns:
        tuple: (train_dataset, val_dataset)
    """
    from torch.utils.data import random_split
    
    # Create full dataset
    full_dataset = datasets.ImageFolder(
        root=dataset_dir,
        transform=get_train_transforms()
    )
    
    # Calculate split sizes
    total_size = len(full_dataset)
    train_size = int(train_ratio * total_size)
    val_size = total_size - train_size
    
    # Split dataset
    train_dataset, val_dataset = random_split(
        full_dataset,
        [train_size, val_size]
    )
    
    return train_dataset, val_dataset
