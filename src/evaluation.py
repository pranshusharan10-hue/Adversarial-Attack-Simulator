"""
Evaluation Metrics for Attribution and Robustness
"""

import torch
import numpy as np
from sklearn.metrics import confusion_matrix
from scipy.spatial.distance import cosine
from skimage.metrics import structural_similarity as ssim
from scipy.stats import pearsonr


def cosine_similarity(attr1, attr2):
    """
    Compute cosine similarity between two attribution maps
    
    Args:
        attr1: First attribution map (flattened array)
        attr2: Second attribution map (flattened array)
        
    Returns:
        Cosine similarity score
    """
    attr1_flat = attr1.flatten()
    attr2_flat = attr2.flatten()
    
    # Normalize
    attr1_norm = attr1_flat / (np.linalg.norm(attr1_flat) + 1e-8)
    attr2_norm = attr2_flat / (np.linalg.norm(attr2_flat) + 1e-8)
    
    # Cosine similarity
    similarity = 1 - cosine(attr1_norm, attr2_norm)
    return similarity


def attribution_ssim(attr1, attr2):
    """
    Compute Structural Similarity Index (SSIM) between attribution maps
    
    Args:
        attr1: First attribution map (2D array)
        attr2: Second attribution map (2D array)
        
    Returns:
        SSIM score
    """
    # Normalize to [0, 1]
    attr1_norm = (attr1 - attr1.min()) / (attr1.max() - attr1.min() + 1e-8)
    attr2_norm = (attr2 - attr2.min()) / (attr2.max() - attr2.min() + 1e-8)
    
    # Compute SSIM
    score = ssim(attr1_norm, attr2_norm, data_range=1.0)
    return score


def pearson_correlation(attr1, attr2):
    """
    Compute Pearson correlation between attribution maps
    
    Args:
        attr1: First attribution map (flattened array)
        attr2: Second attribution map (flattened array)
        
    Returns:
        Pearson correlation coefficient
    """
    attr1_flat = attr1.flatten()
    attr2_flat = attr2.flatten()
    
    corr, _ = pearsonr(attr1_flat, attr2_flat)
    return corr


def compute_attribution_similarity(attr_before, attr_after, metrics=['cosine', 'ssim', 'pearson']):
    """
    Compute multiple similarity metrics between attribution maps
    
    Args:
        attr_before: Attribution map before attack
        attr_after: Attribution map after attack
        metrics: List of metrics to compute
        
    Returns:
        Dictionary of similarity scores
    """
    similarities = {}
    
    if 'cosine' in metrics:
        similarities['cosine'] = cosine_similarity(attr_before, attr_after)
    
    if 'ssim' in metrics:
        similarities['ssim'] = attribution_ssim(attr_before, attr_after)
    
    if 'pearson' in metrics:
        similarities['pearson'] = pearson_correlation(attr_before, attr_after)
    
    return similarities


def evaluate_top_k_masking(model, images, labels, attribution_map, k_values=[10, 50, 100, 200], device='cuda'):
    """
    Evaluate model behavior when top-k pixels are masked
    
    Args:
        model: Model to evaluate
        images: Input images (B, C, H, W)
        labels: True labels
        attribution_map: Attribution map for each image (B, H, W)
        k_values: List of k values to test
        device: Device to use
        
    Returns:
        Dictionary with confidence scores for each k
    """
    model.eval()
    results = {k: [] for k in k_values}
    
    images = images.to(device)
    labels = labels.to(device)
    
    with torch.no_grad():
        for i in range(len(images)):
            img = images[i:i+1]
            label = labels[i]
            attr = attribution_map[i]
            
            # Original prediction
            orig_output = model(img)
            orig_probs = torch.softmax(orig_output, dim=1)
            orig_conf = orig_probs[0, label].item()
            
            for k in k_values:
                # Mask top-k pixels
                attr_flat = attr.flatten()
                top_k_indices = np.argsort(attr_flat)[-k:]
                h, w = attr.shape
                rows, cols = np.unravel_index(top_k_indices, (h, w))
                
                # Create masked image
                masked_img = img.clone()
                for r, c in zip(rows, cols):
                    masked_img[0, :, r, c] = 0
                
                # Get prediction
                masked_output = model(masked_img)
                masked_probs = torch.softmax(masked_output, dim=1)
                masked_conf = masked_probs[0, label].item()
                
                results[k].append({
                    'original_confidence': orig_conf,
                    'masked_confidence': masked_conf,
                    'confidence_drop': orig_conf - masked_conf
                })
    
    # Compute averages
    avg_results = {}
    for k in k_values:
        avg_results[k] = {
            'avg_original_confidence': np.mean([r['original_confidence'] for r in results[k]]),
            'avg_masked_confidence': np.mean([r['masked_confidence'] for r in results[k]]),
            'avg_confidence_drop': np.mean([r['confidence_drop'] for r in results[k]])
        }
    
    return avg_results, results


def get_confusion_matrix(model, dataloader, device='cuda'):
    """
    Compute confusion matrix for model predictions
    
    Args:
        model: Model to evaluate
        dataloader: Data loader
        device: Device to use
        
    Returns:
        Confusion matrix and class labels
    """
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    cm = confusion_matrix(all_labels, all_preds)
    return cm, all_labels, all_preds

