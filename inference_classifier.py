"""
Inference script for 16-class image classification
"""
import os
import torch
from PIL import Image
import configparser

from models import SimpleCNN
from data_ingestion import get_val_transforms


def load_model(checkpoint_path, num_classes=16, device='cuda'):
    """
    Load trained model from checkpoint
    
    Args:
        checkpoint_path (str): Path to checkpoint file
        num_classes (int): Number of classes
        device (str): Device to use
    
    Returns:
        nn.Module: Loaded model
    """
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    
    # Create model
    model = SimpleCNN(num_classes=num_classes, input_channels=3)
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    model = model.to(device)
    model.eval()
    
    print(f"Model loaded from: {checkpoint_path}")
    print(f"Best validation accuracy: {checkpoint['best_val_acc']:.2f}%")
    
    return model


def predict_image(model, image_path, class_names, transform, device='cuda'):
    """
    Predict class for a single image
    
    Args:
        model (nn.Module): Trained model
        image_path (str): Path to image
        class_names (list): List of class names
        transform (callable): Image transform
        device (str): Device to use
    
    Returns:
        tuple: (predicted_class, confidence, all_probabilities)
    """
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    
    # Load and transform image
    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image).unsqueeze(0).to(device)
    
    # Predict
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probabilities, 1)
    
    predicted_class = class_names[predicted.item()]
    confidence_score = confidence.item()
    
    return predicted_class, confidence_score, probabilities[0].cpu().numpy()


def main():
    """
    Main inference function
    """
    print("="*60)
    print("16-Class Image Classification - Inference")
    print("="*60)
    
    # Load configuration
    config = configparser.ConfigParser()
    config.read('config.ini')
    
    num_classes = config['classification'].getint('num_classes', 16)
    image_size = config['classification'].getint('image_size', 224)
    checkpoint_dir = config['classification'].get('checkpoint_dir', './checkpoints')
    dataset_extract_path = config['classification'].get('dataset_extract_path', './dataset')
    
    # Load class names from dataset
    from utils import get_class_names
    class_names = get_class_names(dataset_extract_path)
    
    print(f"\nClasses: {class_names}")
    
    # Load model
    checkpoint_path = os.path.join(checkpoint_dir, 'best_model.pth')
    
    if not os.path.exists(checkpoint_path):
        print(f"\nCheckpoint not found at: {checkpoint_path}")
        print("Please train the model first using train_classifier.py")
        return
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = load_model(checkpoint_path, num_classes=num_classes, device=device)
    
    # Get transform
    transform = get_val_transforms(image_size=image_size)
    
    # Example: Predict on a test image
    print("\n" + "="*60)
    print("Inference Example")
    print("="*60)
    
    # You can modify this to test on your own images
    test_image_path = input("\nEnter path to test image (or press Enter to skip): ").strip()
    
    if test_image_path and os.path.exists(test_image_path):
        predicted_class, confidence, probabilities = predict_image(
            model, test_image_path, class_names, transform, device
        )
        
        print(f"\nPrediction Results:")
        print(f"  Image: {test_image_path}")
        print(f"  Predicted Class: {predicted_class}")
        print(f"  Confidence: {confidence*100:.2f}%")
        
        print(f"\nTop 3 Predictions:")
        top3_indices = probabilities.argsort()[-3:][::-1]
        for idx in top3_indices:
            print(f"  {class_names[idx]}: {probabilities[idx]*100:.2f}%")
    else:
        print("\nNo valid image path provided. Skipping inference.")
    
    print("\n" + "="*60)
    print("Inference Complete!")
    print("="*60)


if __name__ == "__main__":
    main()
