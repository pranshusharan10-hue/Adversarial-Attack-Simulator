"""
Adversarial Attack Implementations
"""

import torch
import torch.nn as nn
import numpy as np
from src.utils import get_device


class FGSMAttack:
    """
    Fast Gradient Sign Method (FGSM) Attack
    
    Paper: "Explaining and Harnessing Adversarial Examples" (Goodfellow et al., 2014)
    """
    
    def __init__(self, model, epsilon=0.031):
        """
        Initialize FGSM attack
        
        Args:
            model: Target model to attack
            epsilon: Attack strength (perturbation budget)
        """
        self.model = model
        self.epsilon = epsilon
        self.device = get_device()
    
    def attack(self, images, labels):
        """
        Generate adversarial examples using FGSM
        
        Args:
            images: Clean input images (B, C, H, W)
            labels: True labels
            
        Returns:
            Adversarial images
        """
        self.model.eval()
        images = images.clone().detach().to(self.device).requires_grad_(True)
        labels = labels.to(self.device)
        
        # Forward pass
        outputs = self.model(images)
        loss = nn.CrossEntropyLoss()(outputs, labels)
        
        # Backward pass to get gradients
        self.model.zero_grad()
        loss.backward()
        
        # Get gradient sign
        gradient = images.grad.data
        
        # Generate adversarial examples
        perturbed_images = images + self.epsilon * gradient.sign()
        
        # Clip to valid image range [0, 1] after denormalization
        # Note: CIFAR-10 uses normalization, so we need to handle this
        # For simplicity, we'll clip assuming normalized inputs
        perturbed_images = torch.clamp(perturbed_images, -2.0, 2.0)
        
        return perturbed_images.detach()
    
    def attack_batch(self, dataloader, num_samples=None):
        """
        Attack multiple samples from dataloader
        
        Args:
            dataloader: DataLoader containing images
            num_samples: Number of samples to attack (None = all)
            
        Returns:
            clean_images, adv_images, labels
        """
        self.model.eval()
        clean_images = []
        adv_images = []
        labels_list = []
        
        count = 0
        for images, labels in dataloader:
            if num_samples and count >= num_samples:
                break
            
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            # Generate adversarial examples (needs gradients)
            adv = self.attack(images, labels)
            
            clean_images.append(images.detach().cpu())
            adv_images.append(adv.cpu())
            labels_list.append(labels.cpu())
            
            count += len(images)
        
        clean_images = torch.cat(clean_images, dim=0)
        adv_images = torch.cat(adv_images, dim=0)
        labels_list = torch.cat(labels_list, dim=0)
        
        return clean_images, adv_images, labels_list


def evaluate_attack(model, clean_images, adv_images, labels, device):
    """
    Evaluate model performance on clean and adversarial images
    
    Args:
        model: Model to evaluate
        clean_images: Clean input images
        adv_images: Adversarial images
        labels: True labels
        device: Device to run evaluation on
        
    Returns:
        clean_acc, adv_acc, attack_success_rate
    """
    model.eval()
    
    with torch.no_grad():
        clean_images = clean_images.to(device)
        adv_images = adv_images.to(device)
        labels = labels.to(device)
        
        # Clean accuracy
        clean_outputs = model(clean_images)
        _, clean_pred = torch.max(clean_outputs, 1)
        clean_correct = (clean_pred == labels).sum().item()
        clean_acc = 100 * clean_correct / len(labels)
        
        # Adversarial accuracy
        adv_outputs = model(adv_images)
        _, adv_pred = torch.max(adv_outputs, 1)
        adv_correct = (adv_pred == labels).sum().item()
        adv_acc = 100 * adv_correct / len(labels)
        
        # Attack success rate (predictions that changed)
        attack_success = (clean_pred != adv_pred).sum().item()
        attack_success_rate = 100 * attack_success / len(labels)
    
    return clean_acc, adv_acc, attack_success_rate


def perturb_top_k_pixels(image, importance_map, k, epsilon=0.2, mode='add'):
    """
    Perturb top-k important pixels based on attribution map
    
    Args:
        image: Input image (C, H, W) or (H, W, C) numpy array
        importance_map: Attribution/importance map (H, W) numpy array
        k: Number of top pixels to perturb
        epsilon: Perturbation strength
        mode: 'add' or 'mask' (zero out pixels)
        
    Returns:
        Perturbed image
    """
    if isinstance(image, torch.Tensor):
        image = image.cpu().numpy()
    
    if isinstance(importance_map, torch.Tensor):
        importance_map = importance_map.cpu().numpy()
    
    # Handle different image formats
    if len(image.shape) == 3 and image.shape[0] == 3:
        # CHW format
        image = np.transpose(image, (1, 2, 0))
    
    # Flatten importance map and get top-k indices
    flat_importance = importance_map.flatten()
    top_k_indices = np.argsort(flat_importance)[-k:]
    
    # Convert flat indices to 2D coordinates
    h, w = importance_map.shape
    rows, cols = np.unravel_index(top_k_indices, (h, w))
    
    # Create perturbed image copy
    perturbed_image = image.copy()
    
    if mode == 'mask':
        # Zero out top-k pixels
        perturbed_image[rows, cols, :] = 0
    else:
        # Add perturbation to top-k pixels
        perturbed_image[rows, cols, :] += epsilon
        perturbed_image = np.clip(perturbed_image, 0, 1)
    
    # Convert back to CHW if needed
    if len(image.shape) == 3 and image.shape[2] == 3:
        perturbed_image = np.transpose(perturbed_image, (2, 0, 1))
    
    return perturbed_image

