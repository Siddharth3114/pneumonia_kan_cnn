"""
Data utilities for Chest X-Ray Pneumonia Detection
Handles dataset loading, augmentation, and preprocessing
Dataset: https://www.kaggle.com/code/tanishqsardana/chest-xray-pneumonia/data
Expected structure:
    data/
        chest_xray/
            train/
                NORMAL/
                PNEUMONIA/
            val/
                NORMAL/
                PNEUMONIA/
            test/
                NORMAL/
                PNEUMONIA/
"""

import os
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms
from collections import Counter
import numpy as np


# ImageNet normalization stats (works well for medical X-rays too)
MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]

IMG_SIZE = 224


def get_train_transform():
    """Aggressive augmentation for training to improve generalization"""
    return transforms.Compose([
        transforms.Resize((IMG_SIZE + 32, IMG_SIZE + 32)),
        transforms.RandomCrop(IMG_SIZE),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.RandomAffine(
            degrees=0, 
            translate=(0.1, 0.1),
            scale=(0.85, 1.15),
            shear=10
        ),
        transforms.ColorJitter(
            brightness=0.3,
            contrast=0.3,
            saturation=0.1
        ),
        transforms.RandomGrayscale(p=0.1),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.1))
    ])


def get_val_transform():
    """Clean transform for validation/test (no augmentation)"""
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD)
    ])


def get_tta_transforms():
    """Test-Time Augmentation transforms for ensemble inference"""
    return [
        # Original
        transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD)
        ]),
        # Horizontal flip
        transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.RandomHorizontalFlip(p=1.0),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD)
        ]),
        # Slight zoom
        transforms.Compose([
            transforms.Resize((IMG_SIZE + 20, IMG_SIZE + 20)),
            transforms.CenterCrop(IMG_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD)
        ]),
    ]


def build_weighted_sampler(dataset):
    """Build weighted sampler to handle class imbalance"""
    targets = [label for _, label in dataset.samples]
    class_counts = Counter(targets)
    
    # Weight inversely proportional to class frequency
    class_weights = {cls: 1.0 / count for cls, count in class_counts.items()}
    sample_weights = [class_weights[t] for t in targets]
    
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )
    return sampler


def get_dataloaders(data_dir, batch_size=32, num_workers=4, use_weighted_sampler=True):
    """
    Create train/val/test dataloaders
    
    Args:
        data_dir: Path to chest_xray directory containing train/val/test folders
        batch_size: Batch size for training
        num_workers: Number of data loading workers
        use_weighted_sampler: Whether to use class-balanced sampling
    
    Returns:
        dict with 'train', 'val', 'test' DataLoaders and 'class_names'
    """
    train_dir = os.path.join(data_dir, 'train')
    val_dir   = os.path.join(data_dir, 'val')
    test_dir  = os.path.join(data_dir, 'test')
    
    # Verify directories exist
    for d in [train_dir, val_dir, test_dir]:
        if not os.path.exists(d):
            raise FileNotFoundError(
                f"Directory not found: {d}\n"
                f"Please ensure the dataset is at: {data_dir}\n"
                "Expected structure:\n"
                "  chest_xray/train/NORMAL/, chest_xray/train/PNEUMONIA/\n"
                "  chest_xray/val/NORMAL/,   chest_xray/val/PNEUMONIA/\n"
                "  chest_xray/test/NORMAL/,  chest_xray/test/PNEUMONIA/"
            )
    
    # Create datasets
    train_dataset = datasets.ImageFolder(train_dir, transform=get_train_transform())
    val_dataset   = datasets.ImageFolder(val_dir,   transform=get_val_transform())
    test_dataset  = datasets.ImageFolder(test_dir,  transform=get_val_transform())
    
    # Print dataset info
    print(f"\n{'='*50}")
    print("Dataset Summary")
    print('='*50)
    print(f"Classes: {train_dataset.classes}")
    print(f"Train:   {len(train_dataset):,} images")
    print(f"  NORMAL:    {sum(1 for _, l in train_dataset.samples if l == 0):,}")
    print(f"  PNEUMONIA: {sum(1 for _, l in train_dataset.samples if l == 1):,}")
    print(f"Val:     {len(val_dataset):,} images")
    print(f"Test:    {len(test_dataset):,} images")
    print('='*50)
    
    # Build sampler for class imbalance
    train_sampler = build_weighted_sampler(train_dataset) if use_weighted_sampler else None
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=train_sampler,
        shuffle=(train_sampler is None),
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return {
        'train': train_loader,
        'val':   val_loader,
        'test':  test_loader,
        'class_names': train_dataset.classes,
        'train_dataset': train_dataset,
        'val_dataset':   val_dataset,
        'test_dataset':  test_dataset
    }


def get_class_weights(dataset, device):
    """Compute class weights for loss function to handle imbalance"""
    targets = [label for _, label in dataset.samples]
    class_counts = Counter(targets)
    total = len(targets)
    
    n_classes = len(class_counts)
    weights = []
    for i in range(n_classes):
        weights.append(total / (n_classes * class_counts[i]))
    
    return torch.tensor(weights, dtype=torch.float).to(device)
