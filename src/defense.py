"""
Adversarial Defense via Adversarial Training
"""

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import os

from src.attacks import FGSMAttack
from src.utils import get_device, save_checkpoint


def adversarial_training_epoch(model, train_loader, criterion, optimizer, 
                               fgsm_attack, epsilon, device, alpha=0.5):
    """
    Train for one epoch with adversarial training
    
    Args:
        model: Model to train
        train_loader: Training data loader
        criterion: Loss function
        optimizer: Optimizer
        fgsm_attack: FGSM attack instance
        epsilon: Attack strength
        device: Device to use
        alpha: Mix ratio of clean and adversarial samples (0.5 = 50% each)
        
    Returns:
        Average loss and accuracy
    """
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(train_loader, desc="Adversarial Training")
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)
        
        # Generate adversarial examples
        with torch.enable_grad():
            adv_images = fgsm_attack.attack(images, labels)
        
        # Mix clean and adversarial samples based on alpha
        num_adv = int(alpha * len(images))
        
        # Create mixed batch
        mixed_images = images.clone()
        mixed_images[:num_adv] = adv_images[:num_adv]
        mixed_labels = labels.clone()
        
        optimizer.zero_grad()
        outputs = model(mixed_images)
        loss = criterion(outputs, mixed_labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += mixed_labels.size(0)
        correct += (predicted == mixed_labels).sum().item()
        
        pbar.set_postfix({
            'loss': running_loss / total * mixed_labels.size(0),
            'acc': 100 * correct / total
        })
    
    epoch_loss = running_loss / len(train_loader)
    epoch_acc = 100 * correct / total
    return epoch_loss, epoch_acc


def evaluate_adversarial_defense(model, test_loader, fgsm_attack, criterion, device):
    """
    Evaluate defended model on clean and adversarial test sets
    
    Args:
        model: Model to evaluate
        test_loader: Test data loader
        fgsm_attack: FGSM attack instance
        criterion: Loss function
        device: Device to use
        
    Returns:
        clean_loss, clean_acc, adv_loss, adv_acc
    """
    model.eval()
    
    clean_loss = 0.0
    clean_correct = 0
    adv_loss = 0.0
    adv_correct = 0
    total = 0
    
    pbar = tqdm(test_loader, desc="Evaluating Defense")
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)
        
        # Clean evaluation
        with torch.no_grad():
            clean_outputs = model(images)
            clean_loss_batch = criterion(clean_outputs, labels)
            clean_loss += clean_loss_batch.item()
            _, clean_pred = torch.max(clean_outputs, 1)
            clean_correct += (clean_pred == labels).sum().item()
        
        # Adversarial evaluation
        with torch.enable_grad():
            adv_images = fgsm_attack.attack(images, labels)
        
        with torch.no_grad():
            adv_outputs = model(adv_images)
            adv_loss_batch = criterion(adv_outputs, labels)
            adv_loss += adv_loss_batch.item()
            _, adv_pred = torch.max(adv_outputs, 1)
            adv_correct += (adv_pred == labels).sum().item()
        
        total += labels.size(0)
        
        pbar.set_postfix({
            'clean_acc': 100 * clean_correct / total,
            'adv_acc': 100 * adv_correct / total
        })
    
    clean_loss = clean_loss / len(test_loader)
    clean_acc = 100 * clean_correct / total
    adv_loss = adv_loss / len(test_loader)
    adv_acc = 100 * adv_correct / total
    
    return clean_loss, clean_acc, adv_loss, adv_acc


def adversarial_training(model, train_loader, test_loader, num_epochs=30,
                        epsilon=0.031, lr=0.001, checkpoint_dir='models', 
                        model_name='defended_model', alpha=0.5):
    """
    Perform adversarial training to defend model
    
    Args:
        model: Model to train (can be pretrained)
        train_loader: Training data loader
        test_loader: Test data loader
        num_epochs: Number of training epochs
        epsilon: Attack strength for adversarial examples
        lr: Learning rate
        checkpoint_dir: Directory to save checkpoints
        model_name: Name for saved model
        alpha: Mix ratio of clean and adversarial samples
        
    Returns:
        Trained model and training history
    """
    device = get_device()
    model = model.to(device)
    
    # Initialize FGSM attack
    fgsm_attack = FGSMAttack(model, epsilon=epsilon)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)
    
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    history = {
        'train_loss': [],
        'train_acc': [],
        'clean_test_loss': [],
        'clean_test_acc': [],
        'adv_test_loss': [],
        'adv_test_acc': []
    }
    
    best_adv_acc = 0.0
    
    print(f"\n{'='*60}")
    print(f"Adversarial Training: {model_name}")
    print(f"Device: {device}")
    print(f"Epochs: {num_epochs}")
    print(f"Epsilon: {epsilon}")
    print(f"Alpha (adv ratio): {alpha}")
    print(f"{'='*60}\n")
    
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        print("-" * 60)
        
        # Adversarial training
        train_loss, train_acc = adversarial_training_epoch(
            model, train_loader, criterion, optimizer, fgsm_attack, epsilon, device, alpha
        )
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        
        # Evaluate on clean and adversarial test sets
        clean_loss, clean_acc, adv_loss, adv_acc = evaluate_adversarial_defense(
            model, test_loader, fgsm_attack, criterion, device
        )
        
        history['clean_test_loss'].append(clean_loss)
        history['clean_test_acc'].append(clean_acc)
        history['adv_test_loss'].append(adv_loss)
        history['adv_test_acc'].append(adv_acc)
        
        # Learning rate scheduler
        scheduler.step()
        
        # Save best model based on adversarial accuracy
        if adv_acc > best_adv_acc:
            best_adv_acc = adv_acc
            checkpoint_path = os.path.join(checkpoint_dir, f"{model_name}_best.pth")
            save_checkpoint(model, optimizer, epoch, adv_loss, checkpoint_path)
        
        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"Clean Test Loss: {clean_loss:.4f} | Clean Test Acc: {clean_acc:.2f}%")
        print(f"Adv Test Loss: {adv_loss:.4f} | Adv Test Acc: {adv_acc:.2f}%")
        print(f"Best Adv Acc: {best_adv_acc:.2f}%")
    
    # Save final model
    final_path = os.path.join(checkpoint_dir, f"{model_name}_final.pth")
    save_checkpoint(model, optimizer, num_epochs-1, adv_loss, final_path)
    
    print(f"\n{'='*60}")
    print(f"Adversarial Training Complete!")
    print(f"Best Adversarial Accuracy: {best_adv_acc:.2f}%")
    print(f"{'='*60}\n")
    
    return model, history

