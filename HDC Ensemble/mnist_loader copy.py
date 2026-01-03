"""
Simple MNIST Data Loader
Uses PyTorch's torchvision to load MNIST dataset
"""

import numpy as np
from typing import Tuple
import torch
from torchvision import datasets, transforms


def load_mnist(data_dir: str = './data') -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Load MNIST dataset using PyTorch's torchvision.
    
    Returns:
        Tuple of (X_train, y_train, X_test, y_test)
        - X_train/X_test: normalized to [0, 1], flattened to (n_samples, 784)
        - y_train/y_test: integer labels
    """
    print("Loading MNIST dataset...")
    
    # Simple transform - just convert to tensor
    transform = transforms.ToTensor()
    
    # Download and load training data
    train_dataset = datasets.MNIST(root=data_dir, train=True, 
                                   download=True, transform=transform)
    test_dataset = datasets.MNIST(root=data_dir, train=False, 
                                  download=True, transform=transform)
    
    # Convert to numpy arrays
    X_train = train_dataset.data.numpy().reshape(-1, 784).astype(np.float32) / 255.0
    y_train = train_dataset.targets.numpy().astype(np.int32)
    X_test = test_dataset.data.numpy().reshape(-1, 784).astype(np.float32) / 255.0
    y_test = test_dataset.targets.numpy().astype(np.int32)
    
    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")
    
    return X_train, y_train, X_test, y_test


def create_subset(X: np.ndarray, y: np.ndarray, 
                  n_samples: int, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create a random subset of the data
    
    Args:
        X: Input data
        y: Labels
        n_samples: Number of samples to select
        seed: Random seed
        
    Returns:
        X_subset, y_subset
    """
    rng = np.random.RandomState(seed)
    indices = rng.choice(len(X), min(n_samples, len(X)), replace=False)
    return X[indices], y[indices]


def split_train_val(X: np.ndarray, y: np.ndarray, 
                    val_ratio: float = 0.1, seed: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Split training data into train and validation sets
    
    Args:
        X: Input data
        y: Labels
        val_ratio: Fraction of data for validation
        seed: Random seed
        
    Returns:
        X_train, y_train, X_val, y_val
    """
    rng = np.random.RandomState(seed)
    n_samples = len(X)
    n_val = int(n_samples * val_ratio)
    
    indices = rng.permutation(n_samples)
    val_indices = indices[:n_val]
    train_indices = indices[n_val:]
    
    return X[train_indices], y[train_indices], X[val_indices], y[val_indices]


if __name__ == '__main__':
    # Test loading
    X_train, y_train, X_test, y_test = load_mnist()
    print(f"\nData shapes:")
    print(f"X_train: {X_train.shape}")
    print(f"y_train: {y_train.shape}")
    print(f"X_test: {X_test.shape}")
    print(f"y_test: {y_test.shape}")
    print(f"X_train range: [{X_train.min():.2f}, {X_train.max():.2f}]")
    print(f"Labels: {np.unique(y_train)}")
