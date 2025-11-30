"""
Attribution Methods for Model Explainability
"""

import torch
import numpy as np
from captum.attr import IntegratedGradients, Saliency
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from src.utils import get_device


class AttributionAnalyzer:
    """
    Comprehensive attribution analysis using multiple methods
    """
    
    def __init__(self, model):
        """
        Initialize attribution analyzer
        
        Args:
            model: Model to analyze
        """
        self.model = model
        self.device = get_device()
        self.model.eval()
    
    def integrated_gradients(self, input_tensor, target_class, baseline=None, n_steps=50):
        """
        Compute Integrated Gradients attribution
        
        Args:
            input_tensor: Input image tensor (1, C, H, W)
            target_class: Target class index
            baseline: Baseline image (default: zeros)
            n_steps: Number of integration steps
            
        Returns:
            Attribution map (H, W)
        """
        if baseline is None:
            baseline = torch.zeros_like(input_tensor)
        
        ig = IntegratedGradients(self.model)
        
        input_tensor = input_tensor.to(self.device)
        baseline = baseline.to(self.device)
        target = torch.tensor([target_class]).to(self.device)
        
        attributions = ig.attribute(
            input_tensor,
            baselines=baseline,
            target=target,
            n_steps=n_steps
        )
        
        # Average across channels and convert to numpy
        attr_map = attributions[0].cpu().detach().numpy()
        attr_map = np.mean(attr_map, axis=0)
        
        return attr_map
    
    def saliency_map(self, input_tensor, target_class):
        """
        Compute Saliency Map (gradient-based)
        
        Args:
            input_tensor: Input image tensor (1, C, H, W)
            target_class: Target class index
            
        Returns:
            Saliency map (H, W)
        """
        saliency = Saliency(self.model)
        
        input_tensor = input_tensor.to(self.device)
        target = torch.tensor([target_class]).to(self.device)
        
        attributions = saliency.attribute(input_tensor, target=target)
        
        # Average across channels
        attr_map = attributions[0].cpu().detach().numpy()
        attr_map = np.mean(np.abs(attr_map), axis=0)
        
        return attr_map
    
    def grad_cam(self, input_tensor, target_class, target_layer=None):
        """
        Compute Grad-CAM attribution
        
        Args:
            input_tensor: Input image tensor (1, C, H, W)
            target_class: Target class index
            target_layer: Target layer for Grad-CAM (default: last conv layer)
            
        Returns:
            Grad-CAM heatmap (H, W)
        """
        # Auto-detect target layer if not provided
        if target_layer is None:
            # Try to find last convolutional layer
            target_layers = []
            for name, module in reversed(list(self.model.named_modules())):
                if isinstance(module, torch.nn.Conv2d):
                    target_layers.append(module)
                    if len(target_layers) >= 1:  # Use the last one
                        break
            
            if len(target_layers) == 0:
                # Fallback: try to use any Conv2d layer
                for name, module in self.model.named_modules():
                    if isinstance(module, torch.nn.Conv2d):
                        target_layers.append(module)
            
            if len(target_layers) == 0:
                raise ValueError("Could not find convolutional layer for Grad-CAM")
            
            target_layer = target_layers[0]
        
        cam = GradCAM(model=self.model, target_layers=[target_layer], use_cuda=torch.cuda.is_available())
        
        input_tensor = input_tensor.to(self.device)
        targets = [ClassifierOutputTarget(target_class)]
        
        grayscale_cam = cam(input_tensor=input_tensor, targets=targets)
        if len(grayscale_cam.shape) == 3:
            grayscale_cam = grayscale_cam[0, :]
        else:
            grayscale_cam = grayscale_cam[0]
        
        return grayscale_cam
    
    def get_attribution_maps(self, input_tensor, target_class, target_layer=None):
        """
        Get all attribution maps
        
        Args:
            input_tensor: Input image tensor (1, C, H, W)
            target_class: Target class index
            target_layer: Target layer for Grad-CAM
            
        Returns:
            Dictionary of attribution maps
        """
        input_tensor = input_tensor.to(self.device)
        
        attributions = {}
        
        try:
            attributions['integrated_gradients'] = self.integrated_gradients(input_tensor, target_class)
        except Exception as e:
            print(f"Error computing Integrated Gradients: {e}")
            attributions['integrated_gradients'] = None
        
        try:
            attributions['saliency'] = self.saliency_map(input_tensor, target_class)
        except Exception as e:
            print(f"Error computing Saliency: {e}")
            attributions['saliency'] = None
        
        try:
            attributions['grad_cam'] = self.grad_cam(input_tensor, target_class, target_layer)
        except Exception as e:
            print(f"Error computing Grad-CAM: {e}")
            attributions['grad_cam'] = None
        
        return attributions
    
    def get_top_k_pixels(self, attribution_map, k):
        """
        Get top-k most important pixel indices
        
        Args:
            attribution_map: Attribution map (H, W)
            k: Number of top pixels
            
        Returns:
            Tuple of (indices_flat, indices_2d)
        """
        flat_attr = attribution_map.flatten()
        top_k_indices_flat = np.argsort(flat_attr)[-k:][::-1]
        
        h, w = attribution_map.shape
        rows, cols = np.unravel_index(top_k_indices_flat, (h, w))
        
        return top_k_indices_flat, (rows, cols)
    
    @staticmethod
    def normalize_attribution(attr_map):
        """Normalize attribution map to [0, 1]"""
        attr_min = attr_map.min()
        attr_max = attr_map.max()
        if attr_max - attr_min > 1e-8:
            return (attr_map - attr_min) / (attr_max - attr_min)
        return attr_map

