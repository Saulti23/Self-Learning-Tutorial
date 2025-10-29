"""
Model architectures for IU-CXR multimodal fusion.

This module provides:
- ImageClassifier: Image-only model
- TextClassifierTransformer: Text-only transformer model
- EarlyFusionModel: Early fusion (feature concatenation)
- Late fusion is implemented as a simple logistic regression on probabilities
"""

import torch
import torch.nn as nn
import timm
from transformers import AutoModel


class ImageClassifier(nn.Module):
    """Image-only classifier using a pretrained CNN backbone."""
    
    def __init__(self, backbone="resnet50", num_classes=1, freeze_backbone=True):
        """
        Initialize image classifier.
        
        Args:
            backbone: Timm model name (e.g., "resnet50", "efficientnet_b0")
            num_classes: Number of output classes (1 for binary)
            freeze_backbone: Whether to freeze the backbone weights
        """
        super().__init__()
        
        # Load pretrained backbone
        self.backbone = timm.create_model(
            backbone,
            pretrained=True,
            num_classes=0,  # Remove classifier, get features only
            global_pool="avg"
        )
        
        # Get feature dimension
        self.feature_dim = self.backbone.num_features
        
        # Classifier head
        self.classifier = nn.Linear(self.feature_dim, num_classes)
        
        # Freeze backbone if requested
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
            print(f"✓ Frozen {backbone} backbone ({self.feature_dim} features)")
    
    def forward(self, x):
        """
        Forward pass.
        
        Args:
            x: Image tensor [batch, 3, H, W]
            
        Returns:
            logits: Class logits [batch, 1]
        """
        # Extract features
        features = self.backbone(x)
        
        # Classify
        logits = self.classifier(features)
        
        return logits


class TextClassifierTransformer(nn.Module):
    """Text-only classifier using a transformer backbone."""
    
    def __init__(self, model_name, num_classes=1, freeze_backbone=True):
        """
        Initialize text classifier.
        
        Args:
            model_name: HuggingFace model name
            num_classes: Number of output classes
            freeze_backbone: Whether to freeze the transformer backbone
        """
        super().__init__()
        
        # Load pretrained transformer
        self.backbone = AutoModel.from_pretrained(model_name)
        
        # Get hidden size
        self.hidden_size = self.backbone.config.hidden_size
        
        # Classifier head
        self.classifier = nn.Linear(self.hidden_size, num_classes)
        
        # Freeze backbone if requested
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
            print(f"✓ Frozen {model_name} backbone ({self.hidden_size} features)")
    
    def forward(self, input_ids, attention_mask=None):
        """
        Forward pass.
        
        Args:
            input_ids: Token IDs [batch, seq_len]
            attention_mask: Attention mask [batch, seq_len]
            
        Returns:
            logits: Class logits [batch, 1]
        """
        # Extract features
        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        
        # Use pooler output if available, otherwise use CLS token
        if hasattr(outputs, 'pooler_output') and outputs.pooler_output is not None:
            features = outputs.pooler_output
        else:
            # Use CLS token
            features = outputs.last_hidden_state[:, 0, :]
        
        # Classify
        logits = self.classifier(features)
        
        return logits


class EarlyFusionModel(nn.Module):
    """Early fusion model: concatenate image + text features."""
    
    def __init__(self, img_backbone="resnet50", text_model_name="microsoft/BiomedVLP-CXR-BERT-general",
                 freeze_backbones=True):
        """
        Initialize early fusion model.
        
        Args:
            img_backbone: Timm model name for image
            text_model_name: HuggingFace model name for text
            freeze_backbones: Whether to freeze both encoders
        """
        super().__init__()
        
        # Image branch
        self.img_backbone = timm.create_model(
            img_backbone,
            pretrained=True,
            num_classes=0,
            global_pool="avg"
        )
        self.img_dim = self.img_backbone.num_features
        
        # Text branch
        self.txt_backbone = AutoModel.from_pretrained(text_model_name)
        self.txt_dim = self.txt_backbone.config.hidden_size
        
        # Fusion classifier
        fusion_dim = self.img_dim + self.txt_dim
        self.fusion = nn.Sequential(
            nn.Linear(fusion_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 1)
        )
        
        # Freeze encoders if requested
        if freeze_backbones:
            for param in self.img_backbone.parameters():
                param.requires_grad = False
            for param in self.txt_backbone.parameters():
                param.requires_grad = False
            print(f"✓ Frozen encoders ({self.img_dim} + {self.txt_dim} = {fusion_dim} features)")
    
    def forward(self, img, input_ids, attention_mask=None):
        """
        Forward pass.
        
        Args:
            img: Image tensor [batch, 3, H, W]
            input_ids: Text token IDs [batch, seq_len]
            attention_mask: Text attention mask [batch, seq_len]
            
        Returns:
            logits: Class logits [batch, 1]
        """
        # Image features
        z_img = self.img_backbone(img)
        
        # Text features
        outputs = self.txt_backbone(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        
        if hasattr(outputs, 'pooler_output') and outputs.pooler_output is not None:
            z_txt = outputs.pooler_output
        else:
            z_txt = outputs.last_hidden_state[:, 0, :]
        
        # Concatenate features
        z_fusion = torch.cat([z_img, z_txt], dim=1)
        
        # Classify
        logits = self.fusion(z_fusion)
        
        return logits

