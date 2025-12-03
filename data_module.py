"""
Data Preprocessing Module
For CS4487 AIGC Detection Project - Image Data Loading and Preprocessing

This module provides the following functionality:
- Create training and validation datasets (with labels)
- Create test dataset (without labels)
- Define data augmentation and normalization transforms
- Create PyTorch DataLoaders

Author: Member A - Data & Preprocessing
"""

import os
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import datasets, transforms
from PIL import Image
import glob


# Default path configuration (can be overridden in function calls)
TRAIN_ROOT = "AIGC-Detection-Dataset-2025"
TEST_ROOT = "AIGC-Detection-Test-1"

# ImageNet normalization parameters (for pretrained models)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_train_transform():
    """
    Create data augmentation transforms for training
    
    Includes:
    - Resize to 224x224
    - Random horizontal flip
    - Color jitter (brightness, contrast, saturation)
    - Small random rotation
    - Convert to tensor and normalize
    
    Returns:
        transforms.Compose: Training transform composition
    """
    return transforms.Compose([
        transforms.Resize((224, 224)),  # Resize to fixed size
        transforms.RandomHorizontalFlip(p=0.5),  # 50% probability horizontal flip
        transforms.ColorJitter(
            brightness=0.2,  # Brightness variation
            contrast=0.2,     # Contrast variation
            saturation=0.2,  # Saturation variation
            hue=0.1          # Hue variation
        ),
        transforms.RandomRotation(degrees=10),  # Random rotation ±10 degrees
        transforms.ToTensor(),  # Convert to tensor [0, 255] -> [0, 1]
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)  # ImageNet normalization
    ])


def get_val_test_transform():
    """
    Create transforms for validation/test (no data augmentation)
    
    Includes:
    - Resize to 224x224
    - Convert to tensor and normalize
    
    Returns:
        transforms.Compose: Validation/test transform composition
    """
    return transforms.Compose([
        transforms.Resize((224, 224)),  # Resize to fixed size
        transforms.ToTensor(),  # Convert to tensor [0, 255] -> [0, 1]
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)  # ImageNet normalization
    ])


def create_train_val_datasets(train_root=TRAIN_ROOT, val_ratio=0.2, seed=42):
    """
    Create training and validation datasets
    
    Uses ImageFolder to load data from directory structure:
    - train_root/0_real/  -> label 0 (real images)
    - train_root/1_fake/  -> label 1 (AI-generated images)
    
    Then splits the dataset into training and validation sets by ratio.
    
    Args:
        train_root (str): Training data root directory containing 0_real/ and 1_fake/ subdirectories
        val_ratio (float): Validation set ratio, default 0.2 (i.e., 20%)
        seed (int): Random seed to ensure reproducible split, default 42
    
    Returns:
        tuple: (train_dataset, val_dataset) Two dataset objects
    """
    # Create full ImageFolder dataset
    # ImageFolder automatically assigns labels based on subfolder names:
    # 0_real -> label 0
    # 1_fake -> label 1
    full_dataset = datasets.ImageFolder(
        root=train_root,
        transform=None  # Will apply different transforms to subsets later
    )
    
    # Calculate split sizes
    total_size = len(full_dataset)
    val_size = int(total_size * val_ratio)
    train_size = total_size - val_size
    
    # Use fixed seed to ensure reproducibility
    generator = torch.Generator().manual_seed(seed)
    
    # Randomly split dataset
    train_dataset, val_dataset = random_split(
        full_dataset,
        [train_size, val_size],
        generator=generator
    )
    
    # Apply different transforms to training and validation sets
    # Note: We need to manually wrap the dataset to apply different transforms
    # because random_split returns Subset which doesn't automatically apply the original dataset's transform
    
    # Create transform objects
    train_transform = get_train_transform()
    val_transform = get_val_test_transform()
    
    # Wrap dataset to apply transform
    class TransformDataset(Dataset):
        """Wrap dataset to apply custom transform"""
        def __init__(self, subset, transform):
            self.subset = subset
            self.transform = transform
        
        def __getitem__(self, index):
            image, label = self.subset[index]
            if self.transform:
                image = self.transform(image)
            return image, label
        
        def __len__(self):
            return len(self.subset)
    
    train_dataset = TransformDataset(train_dataset, train_transform)
    val_dataset = TransformDataset(val_dataset, val_transform)
    
    return train_dataset, val_dataset


def get_dataloaders(train_root=TRAIN_ROOT, batch_size=64, val_ratio=0.2, 
                    seed=42, num_workers=4):
    """
    Create training and validation DataLoaders
    
    Args:
        train_root (str): Training data root directory
        batch_size (int): Batch size, default 64
        val_ratio (float): Validation set ratio, default 0.2
        seed (int): Random seed, default 42
        num_workers (int): Number of worker processes for data loading, default 4
                          (In Colab, set to 0 or 2 if encountering issues)
    
    Returns:
        tuple: (train_loader, val_loader) Two DataLoader objects
    """
    # Create datasets
    train_dataset, val_dataset = create_train_val_datasets(
        train_root=train_root,
        val_ratio=val_ratio,
        seed=seed
    )
    
    # Create DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,  # Shuffle data during training
        num_workers=num_workers,
        pin_memory=True  # Speed up GPU transfer
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,  # Don't shuffle during validation
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader


class TestImageDataset(Dataset):
    """
    Test image dataset (without labels)
    
    Loads all .jpg image files from the specified directory, without label information.
    Used for final test set predictions.
    """
    
    def __init__(self, test_root=TEST_ROOT, transform=None):
        """
        Initialize test dataset
        
        Args:
            test_root (str): Test image directory containing all .jpg files
            transform: Image transform, defaults to validation/test transform
        """
        self.test_root = test_root
        self.transform = transform or get_val_test_transform()
        
        # Get all .jpg files (case-insensitive)
        self.image_paths = sorted(
            glob.glob(os.path.join(test_root, "*.jpg")) +
            glob.glob(os.path.join(test_root, "*.JPG"))
        )
        
        if len(self.image_paths) == 0:
            raise ValueError(f"No .jpg files found in {test_root}")
    
    def __len__(self):
        """Return dataset size"""
        return len(self.image_paths)
    
    def __getitem__(self, index):
        """
        Get a single image
        
        Args:
            index (int): Image index
        
        Returns:
            tuple: (image_tensor, filename) 
                   - image_tensor: Preprocessed image tensor
                   - filename: Image filename (without path)
        """
        # Get image path
        image_path = self.image_paths[index]
        
        # Load image
        image = Image.open(image_path).convert('RGB')
        
        # Apply transform
        if self.transform:
            image = self.transform(image)
        
        # Extract filename (without path)
        filename = os.path.basename(image_path)
        
        return image, filename


def get_test_loader(test_root=TEST_ROOT, batch_size=64, num_workers=4):
    """
    Create test set DataLoader
    
    Args:
        test_root (str): Test image directory
        batch_size (int): Batch size, default 64
        num_workers (int): Number of worker processes for data loading, default 4
                          (In Colab, set to 0 or 2 if encountering issues)
    
    Returns:
        DataLoader: Test set DataLoader object
    """
    # Create test dataset
    test_dataset = TestImageDataset(test_root=test_root)
    
    # Create DataLoader
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,  # Don't shuffle during test, maintain order
        num_workers=num_workers,
        pin_memory=True
    )
    
    return test_loader


# Example usage (if running this file directly)
if __name__ == "__main__":
    print("Testing data module...")
    
    # Test training/validation data loaders
    try:
        train_loader, val_loader = get_dataloaders(
            train_root=TRAIN_ROOT,
            batch_size=32,
            num_workers=2  # Use fewer workers for testing
        )
        print(f"✓ Training batches: {len(train_loader)}")
        print(f"✓ Validation batches: {len(val_loader)}")
        
        # Get a batch
        images, labels = next(iter(train_loader))
        print(f"✓ Image batch shape: {images.shape}")
        print(f"✓ Label batch shape: {labels.shape}")
        
    except Exception as e:
        print(f"✗ Training/validation data loading failed: {e}")
    
    # Test test set data loader
    try:
        test_loader = get_test_loader(
            test_root=TEST_ROOT,
            batch_size=32,
            num_workers=2
        )
        print(f"✓ Test batches: {len(test_loader)}")
        
        # Get a batch
        images, filenames = next(iter(test_loader))
        print(f"✓ Image batch shape: {images.shape}")
        print(f"✓ Filename batch: {filenames[:3]}...")  # Show first 3 filenames
        
    except Exception as e:
        print(f"✗ Test set data loading failed: {e}")

