"""
Visualization utilities for the project
"""

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import seaborn as sns
import numpy as np
import torch
from pathlib import Path
import os

from src.utils import get_cifar10_classes


def denormalize_image(image, mean=(0.4914, 0.4822, 0.4465), std=(0.2023, 0.1994, 0.2010)):
    """
    Denormalize CIFAR-10 image for visualization
    
    Args:
        image: Normalized image tensor or numpy array
        mean: Mean values used for normalization
        std: Std values used for normalization
        
    Returns:
        Denormalized image array
    """
    if isinstance(image, torch.Tensor):
        image = image.cpu().numpy()
    
    # Handle different image formats
    if len(image.shape) == 3:
        if image.shape[0] == 3:
            # CHW format
            image = np.transpose(image, (1, 2, 0))
    
    # Denormalize
    mean = np.array(mean)
    std = np.array(std)
    image = image * std + mean
    image = np.clip(image, 0, 1)
    
    return image


def plot_training_history(history, save_path=None):
    """
    Plot training history (loss and accuracy)
    
    Args:
        history: Dictionary with training history
        save_path: Path to save the plot
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    # Plot loss
    axes[0].plot(epochs, history['train_loss'], 'b-', label='Train Loss', linewidth=2)
    if 'test_loss' in history:
        axes[0].plot(epochs, history['test_loss'], 'r-', label='Test Loss', linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss', fontsize=12)
    axes[0].set_title('Training and Test Loss', fontsize=14, fontweight='bold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Plot accuracy
    axes[1].plot(epochs, history['train_acc'], 'b-', label='Train Acc', linewidth=2)
    if 'test_acc' in history:
        axes[1].plot(epochs, history['test_acc'], 'r-', label='Test Acc', linewidth=2)
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Accuracy (%)', fontsize=12)
    axes[1].set_title('Training and Test Accuracy', fontsize=14, fontweight='bold')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    
    plt.close()


def visualize_adversarial_attack(clean_images, adv_images, labels, preds_clean, preds_adv, 
                                  num_samples=5, save_path=None):
    """
    Visualize clean and adversarial images with predictions
    
    Args:
        clean_images: Clean images tensor
        adv_images: Adversarial images tensor
        labels: True labels
        preds_clean: Predictions on clean images
        preds_adv: Predictions on adversarial images
        num_samples: Number of samples to visualize
        save_path: Path to save the plot
    """
    classes = get_cifar10_classes()
    
    fig, axes = plt.subplots(num_samples, 3, figsize=(15, 5*num_samples))
    if num_samples == 1:
        axes = axes.reshape(1, -1)
    
    for i in range(min(num_samples, len(clean_images))):
        # Clean image
        clean_img = denormalize_image(clean_images[i])
        axes[i, 0].imshow(clean_img)
        axes[i, 0].set_title(f'Clean\nTrue: {classes[labels[i]]}\nPred: {classes[preds_clean[i]]}', 
                           fontsize=10, fontweight='bold' if preds_clean[i] == labels[i] else 'normal')
        axes[i, 0].axis('off')
        
        # Adversarial image
        adv_img = denormalize_image(adv_images[i])
        axes[i, 1].imshow(adv_img)
        axes[i, 1].set_title(f'Adversarial\nTrue: {classes[labels[i]]}\nPred: {classes[preds_adv[i]]}', 
                           fontsize=10, fontweight='bold' if preds_adv[i] == labels[i] else 'normal')
        axes[i, 1].axis('off')
        
        # Perturbation
        perturbation = np.abs(adv_img - clean_img)
        axes[i, 2].imshow(perturbation)
        axes[i, 2].set_title('Perturbation\n(magnified)', fontsize=10, fontweight='bold')
        axes[i, 2].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    
    plt.close()


def visualize_attribution_maps(image, attributions, true_label, pred_label, save_path=None):
    """
    Visualize multiple attribution maps for an image
    
    Args:
        image: Input image
        attributions: Dictionary of attribution maps
        true_label: True label
        pred_label: Predicted label
        save_path: Path to save the plot
    """
    classes = get_cifar10_classes()
    img = denormalize_image(image)
    
    num_maps = len([k for k in attributions.keys() if attributions[k] is not None])
    if num_maps == 0:
        print("No valid attribution maps to visualize")
        return
    
    fig, axes = plt.subplots(2, num_maps + 1, figsize=(5*(num_maps+1), 10))
    axes = axes.flatten()
    
    idx = 0
    
    # Original image
    axes[idx].imshow(img)
    axes[idx].set_title(f'Original Image\nTrue: {classes[true_label]}\nPred: {classes[pred_label]}', 
                       fontsize=12, fontweight='bold')
    axes[idx].axis('off')
    idx += 1
    
    # Attribution maps
    for name, attr_map in attributions.items():
        if attr_map is not None:
            axes[idx].imshow(img)
            im = axes[idx].imshow(attr_map, cmap='jet', alpha=0.5, interpolation='bilinear')
            axes[idx].set_title(f'{name.replace("_", " ").title()}', fontsize=12, fontweight='bold')
            axes[idx].axis('off')
            plt.colorbar(im, ax=axes[idx], fraction=0.046)
            idx += 1
    
    # Hide unused subplots
    for i in range(idx, len(axes)):
        axes[i].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    
    plt.close()


def plot_confidence_vs_k(confidence_results, save_path=None):
    """
    Plot confidence vs number of masked pixels
    
    Args:
        confidence_results: Results from evaluate_top_k_masking
        save_path: Path to save the plot
    """
    k_values = sorted(confidence_results.keys())
    original_confs = [confidence_results[k]['avg_original_confidence'] for k in k_values]
    masked_confs = [confidence_results[k]['avg_masked_confidence'] for k in k_values]
    
    plt.figure(figsize=(10, 6))
    plt.plot(k_values, original_confs, 'o-', label='Original Confidence', linewidth=2, markersize=8)
    plt.plot(k_values, masked_confs, 's-', label='Masked Confidence', linewidth=2, markersize=8)
    plt.xlabel('Number of Masked Pixels (k)', fontsize=12)
    plt.ylabel('Average Confidence', fontsize=12)
    plt.title('Model Confidence vs Number of Masked Pixels', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.xticks(k_values)
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    
    plt.close()


def plot_confusion_matrix(cm, class_names, save_path=None, title='Confusion Matrix'):
    """
    Plot confusion matrix
    
    Args:
        cm: Confusion matrix array
        class_names: List of class names
        save_path: Path to save the plot
        title: Plot title
    """
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, 
                yticklabels=class_names, cbar_kws={'label': 'Count'})
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    
    plt.close()


def plot_attribution_similarity(similarity_results, save_path=None):
    """
    Plot attribution similarity metrics
    
    Args:
        similarity_results: Dictionary of similarity scores
        save_path: Path to save the plot
    """
    metrics = list(similarity_results.keys())
    scores = [similarity_results[m] for m in metrics]
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(metrics, scores, color=['#3498db', '#e74c3c', '#2ecc71'])
    plt.xlabel('Similarity Metric', fontsize=12)
    plt.ylabel('Similarity Score', fontsize=12)
    plt.title('Attribution Similarity Metrics', fontsize=14, fontweight='bold')
    plt.ylim([0, 1])
    plt.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bar, score in zip(bars, scores):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{score:.3f}', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    
    plt.close()


def plot_attack_comparison(clean_acc, adv_acc_before, adv_acc_after, save_path=None):
    """
    Plot accuracy comparison before and after defense
    
    Args:
        clean_acc: Clean accuracy
        adv_acc_before: Adversarial accuracy before defense
        adv_acc_after: Adversarial accuracy after defense
        save_path: Path to save the plot
    """
    categories = ['Clean', 'Adversarial\n(Before Defense)', 'Adversarial\n(After Defense)']
    accuracies = [clean_acc, adv_acc_before, adv_acc_after]
    colors = ['#2ecc71', '#e74c3c', '#3498db']
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(categories, accuracies, color=colors)
    plt.ylabel('Accuracy (%)', fontsize=12)
    plt.title('Model Performance: Before and After Defense', fontsize=14, fontweight='bold')
    plt.ylim([0, 100])
    plt.grid(True, alpha=0.3, axis='y')
    
    # Add value labels
    for bar, acc in zip(bars, accuracies):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'{acc:.2f}%', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    
    plt.close()

