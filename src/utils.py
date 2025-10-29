"""
Utility functions for training and evaluation.

This module provides:
- Metrics computation (AUROC, AUPRC, F1, etc.)
- Plotting functions (ROC, PR curves, confusion matrix)
- Training helpers
"""

import torch
import numpy as np
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    accuracy_score,
    confusion_matrix,
    roc_curve,
    precision_recall_curve
)
import matplotlib.pyplot as plt
import seaborn as sns


def compute_metrics(y_true, y_pred, threshold=0.5):
    """
    Compute classification metrics.
    
    Args:
        y_true: True binary labels (numpy array)
        y_pred: Predicted probabilities (numpy array)
        threshold: Threshold for binary classification
        
    Returns:
        Dictionary of metrics
    """
    # Binary predictions
    y_pred_binary = (y_pred >= threshold).astype(int)
    
    # Compute metrics
    metrics = {
        "auroc": roc_auc_score(y_true, y_pred),
        "auprc": average_precision_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred_binary, zero_division=0),
        "accuracy": accuracy_score(y_true, y_pred_binary),
        "threshold": threshold
    }
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred_binary)
    metrics["tn"], metrics["fp"], metrics["fn"], metrics["tp"] = cm.ravel()
    
    return metrics


def print_metrics(metrics, split="", verbose=True):
    """
    Print metrics in a formatted way.
    
    Args:
        metrics: Dictionary of metrics from compute_metrics
        split: Split name (e.g., "Train", "Val", "Test")
        verbose: Whether to print confusion matrix details
    """
    prefix = f"{split} " if split else ""
    
    print(f"\n{prefix}Metrics:")
    print(f"  AUROC:     {metrics['auroc']:.4f}")
    print(f"  AUPRC:     {metrics['auprc']:.4f}")
    print(f"  F1 Score:  {metrics['f1']:.4f}")
    print(f"  Accuracy:  {metrics['accuracy']:.4f}")
    
    if verbose:
        print(f"\n{prefix}Confusion Matrix:")
        print(f"  TN={metrics['tn']:4d}  FP={metrics['fp']:4d}")
        print(f"  FN={metrics['fn']:4d}  TP={metrics['tp']:4d}")


def plot_roc_curves(y_true_dict, y_pred_dict, labels=None, save_path=None):
    """
    Plot ROC curves for multiple models.
    
    Args:
        y_true_dict: Dictionary of {model_name: y_true}
        y_pred_dict: Dictionary of {model_name: y_pred}
        labels: Custom labels for each model
        save_path: Path to save figure
    """
    plt.figure(figsize=(8, 6))
    
    for i, model_name in enumerate(y_true_dict.keys()):
        y_true = y_true_dict[model_name]
        y_pred = y_pred_dict[model_name]
        
        fpr, tpr, _ = roc_curve(y_true, y_pred)
        auroc = roc_auc_score(y_true, y_pred)
        
        label = labels[model_name] if labels else model_name
        plt.plot(fpr, tpr, label=f"{label} (AUROC={auroc:.3f})", linewidth=2)
    
    plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves')
    plt.legend()
    plt.grid(alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def plot_pr_curves(y_true_dict, y_pred_dict, labels=None, save_path=None):
    """
    Plot Precision-Recall curves for multiple models.
    
    Args:
        y_true_dict: Dictionary of {model_name: y_true}
        y_pred_dict: Dictionary of {model_name: y_pred}
        labels: Custom labels for each model
        save_path: Path to save figure
    """
    plt.figure(figsize=(8, 6))
    
    # Get baseline (random performance)
    all_y_true = list(y_true_dict.values())[0]
    pos_rate = all_y_true.mean()
    
    for i, model_name in enumerate(y_true_dict.keys()):
        y_true = y_true_dict[model_name]
        y_pred = y_pred_dict[model_name]
        
        precision, recall, _ = precision_recall_curve(y_true, y_pred)
        auprc = average_precision_score(y_true, y_pred)
        
        label = labels[model_name] if labels else model_name
        plt.plot(recall, precision, label=f"{label} (AUPRC={auprc:.3f})", linewidth=2)
    
    plt.axhline(y=pos_rate, color='k', linestyle='--', linewidth=1, label=f'Baseline ({pos_rate:.3f})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curves')
    plt.legend()
    plt.grid(alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def plot_confusion_matrix(y_true, y_pred, threshold=0.5, save_path=None):
    """
    Plot confusion matrix.
    
    Args:
        y_true: True labels
        y_pred: Predicted probabilities
        threshold: Threshold for binary classification
        save_path: Path to save figure
    """
    y_pred_binary = (y_pred >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred_binary)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Normal', 'Abnormal'],
                yticklabels=['Normal', 'Abnormal'])
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title(f'Confusion Matrix (threshold={threshold:.2f})')
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def compute_pos_weight(df):
    """
    Compute pos_weight for BCEWithLogitsLoss.
    
    Args:
        df: DataFrame with 'label_abnormal' column
        
    Returns:
        pos_weight tensor
    """
    pos_count = df['label_abnormal'].sum()
    neg_count = len(df) - pos_count
    
    if pos_count == 0:
        return torch.tensor([1.0])
    
    pos_weight = neg_count / pos_count
    return torch.tensor([pos_weight])


def train_epoch(model, dataloader, loss_fn, optimizer, device):
    """
    Train for one epoch.
    
    Args:
        model: PyTorch model
        dataloader: Training dataloader
        loss_fn: Loss function
        optimizer: Optimizer
        device: Device (CPU or CUDA)
        
    Returns:
        Average loss for the epoch
    """
    model.train()
    losses = []
    
    for batch in dataloader:
        # Forward pass depends on model type
        if len(batch) == 2:  # Image-only
            x, y = batch
            x, y = x.to(device), y.to(device)
            logits = model(x)
            
        elif len(batch) == 3:  # Text-only
            input_ids, attention_mask, y = batch
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            y = y.to(device)
            logits = model(input_ids, attention_mask)
            
        elif len(batch) == 4:  # Fusion
            img, input_ids, attention_mask, y = batch
            img = img.to(device)
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            y = y.to(device)
            logits = model(img, input_ids, attention_mask)
        
        # Loss and backward
        loss = loss_fn(logits, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        losses.append(loss.item())
    
    return np.mean(losses)


@torch.no_grad()
def eval_epoch(model, dataloader, device):
    """
    Evaluate for one epoch.
    
    Args:
        model: PyTorch model
        dataloader: Evaluation dataloader
        device: Device
        
    Returns:
        y_true, y_pred (both numpy arrays)
    """
    model.eval()
    y_true_list = []
    y_pred_list = []
    
    for batch in dataloader:
        # Forward pass depends on model type
        if len(batch) == 2:  # Image-only
            x, y = batch
            x = x.to(device)
            logits = model(x)
            
        elif len(batch) == 3:  # Text-only
            input_ids, attention_mask, y = batch
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            logits = model(input_ids, attention_mask)
            
        elif len(batch) == 4:  # Fusion
            img, input_ids, attention_mask, y = batch
            img = img.to(device)
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            logits = model(img, input_ids, attention_mask)
        
        # Get probabilities
        probs = torch.sigmoid(logits).cpu().numpy().ravel()
        y_true = y.numpy().ravel()
        
        y_true_list.extend(y_true)
        y_pred_list.extend(probs)
    
    return np.array(y_true_list), np.array(y_pred_list)

