"""
Utility functions for dataset handling
"""
import os
import shutil
import zipfile
from pathlib import Path


def unpack_dataset(zip_path, extract_path):
    """
    Unpacks a zip file containing the dataset
    
    Args:
        zip_path (str): Path to the zip file
        extract_path (str): Path where to extract the dataset
    
    Returns:
        str: Path to the extracted dataset
    """
    # Create extract directory if it doesn't exist
    os.makedirs(extract_path, exist_ok=True)
    
    print(f"Unpacking dataset from {zip_path} to {extract_path}...")
    
    # Check if zip file exists
    if not os.path.exists(zip_path):
        raise FileNotFoundError(f"Zip file not found: {zip_path}")
    
    # Unpack the archive
    shutil.unpack_archive(zip_path, extract_path)
    
    print(f"Dataset unpacked successfully to {extract_path}")
    
    # List the contents
    contents = os.listdir(extract_path)
    print(f"Found {len(contents)} items in dataset directory")
    
    return extract_path


def get_class_names(dataset_path):
    """
    Get class names from dataset directory structure
    
    Args:
        dataset_path (str): Path to dataset directory
    
    Returns:
        list: List of class names
    """
    class_names = sorted([d for d in os.listdir(dataset_path) 
                         if os.path.isdir(os.path.join(dataset_path, d))])
    return class_names


def count_images_per_class(dataset_path):
    """
    Count number of images in each class folder
    
    Args:
        dataset_path (str): Path to dataset directory
    
    Returns:
        dict: Dictionary with class names as keys and image counts as values
    """
    class_counts = {}
    class_names = get_class_names(dataset_path)
    
    for class_name in class_names:
        class_path = os.path.join(dataset_path, class_name)
        image_files = [f for f in os.listdir(class_path) 
                      if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif'))]
        class_counts[class_name] = len(image_files)
    
    return class_counts


def print_dataset_info(dataset_path):
    """
    Print information about the dataset
    
    Args:
        dataset_path (str): Path to dataset directory
    """
    class_names = get_class_names(dataset_path)
    class_counts = count_images_per_class(dataset_path)
    
    print("\n" + "="*50)
    print("DATASET INFORMATION")
    print("="*50)
    print(f"Number of classes: {len(class_names)}")
    print(f"\nClass distribution:")
    
    total_images = 0
    for class_name in class_names:
        count = class_counts[class_name]
        total_images += count
        print(f"  {class_name}: {count} images")
    
    print(f"\nTotal images: {total_images}")
    print("="*50 + "\n")
