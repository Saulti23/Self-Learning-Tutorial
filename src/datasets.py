"""
PyTorch Dataset classes for IU-CXR multimodal fusion.

This module provides Dataset classes for:
- Image-only training
- Text-only training  
- Fusion (image + text) training
"""

import torch
from torch.utils.data import Dataset
from PIL import Image
import pandas as pd
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
from transformers import AutoTokenizer


class CXRImageDataset(Dataset):
    """Dataset for chest X-ray images only."""
    
    def __init__(self, csv_path, train=True, size=320):
        """
        Initialize image dataset.
        
        Args:
            csv_path: Path to CSV file with columns: image_path, label_abnormal
            train: Whether to use training transforms (with augmentation)
            size: Image size (width, height)
        """
        self.df = pd.read_csv(csv_path)
        self.train = train
        
        # Training augmentations (aggressive)
        self.tf_train = A.Compose([
            A.Resize(size, size),
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(p=0.3, brightness_limit=0.2, contrast_limit=0.2),
            A.Rotate(limit=15, p=0.3),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])
        
        # Evaluation transforms (no augmentation)
        self.tf_eval = A.Compose([
            A.Resize(size, size),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        """
        Get a single image and label.
        
        Returns:
            x: Image tensor [3, size, size]
            y: Label tensor [1]
        """
        row = self.df.iloc[idx]
        
        # Load image
        img = np.array(Image.open(row["image_path"]).convert("RGB"))
        
        # Apply transforms
        if self.train:
            x = self.tf_train(image=img)["image"]
        else:
            x = self.tf_eval(image=img)["image"]
        
        # Label
        y = torch.tensor([row["label_abnormal"]], dtype=torch.float32)
        
        return x, y


class CXRTextDataset(Dataset):
    """Dataset for text-only training with transformers."""
    
    def __init__(self, csv_path, tokenizer, max_length=128, train=True):
        """
        Initialize text dataset.
        
        Args:
            csv_path: Path to CSV file with columns: text_model, label_abnormal
            tokenizer: HuggingFace tokenizer
            max_length: Maximum sequence length
            train: Whether this is training set (for compatibility with train/eval pattern)
        """
        self.df = pd.read_csv(csv_path)
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        """
        Get a single text sample and label.
        
        Returns:
            input_ids: Token IDs tensor [max_length]
            attention_mask: Attention mask tensor [max_length]
            y: Label tensor [1]
        """
        row = self.df.iloc[idx]
        
        # Get text (Indication + Comparison)
        text = row["text_model"] if isinstance(row["text_model"], str) else ""
        if pd.isna(text):
            text = ""
        
        # Tokenize
        encoded = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt"
        )
        
        input_ids = encoded["input_ids"].squeeze(0)
        attention_mask = encoded["attention_mask"].squeeze(0)
        
        # Label
        y = torch.tensor([row["label_abnormal"]], dtype=torch.float32)
        
        return input_ids, attention_mask, y


class CXRFusionDataset(Dataset):
    """Dataset for fusion training (image + text)."""
    
    def __init__(self, csv_path, tokenizer, size=320, max_length=128, train=True):
        """
        Initialize fusion dataset.
        
        Args:
            csv_path: Path to CSV file with image_path, text_model, label_abnormal
            tokenizer: HuggingFace tokenizer
            size: Image size
            max_length: Maximum text sequence length
            train: Whether to use training transforms
        """
        self.df = pd.read_csv(csv_path)
        self.tokenizer = tokenizer
        self.size = size
        self.max_length = max_length
        self.train = train
        
        # Use same transforms as image-only
        self.tf_train = A.Compose([
            A.Resize(size, size),
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(p=0.3, brightness_limit=0.2, contrast_limit=0.2),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])
        
        self.tf_eval = A.Compose([
            A.Resize(size, size),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        """
        Get a single multimodal sample.
        
        Returns:
            img: Image tensor [3, size, size]
            input_ids: Text token IDs [max_length]
            attention_mask: Text attention mask [max_length]
            y: Label tensor [1]
        """
        row = self.df.iloc[idx]
        
        # Load and transform image
        img = np.array(Image.open(row["image_path"]).convert("RGB"))
        if self.train:
            img = self.tf_train(image=img)["image"]
        else:
            img = self.tf_eval(image=img)["image"]
        
        # Tokenize text
        text = row["text_model"] if isinstance(row["text_model"], str) else ""
        if pd.isna(text):
            text = ""
        
        encoded = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt"
        )
        
        input_ids = encoded["input_ids"].squeeze(0)
        attention_mask = encoded["attention_mask"].squeeze(0)
        
        # Label
        y = torch.tensor([row["label_abnormal"]], dtype=torch.float32)
        
        return img, input_ids, attention_mask, y

