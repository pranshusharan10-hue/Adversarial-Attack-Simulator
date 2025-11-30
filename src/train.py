"""
Training script for CNN models
"""

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import os

from src.model import get_model
from src.utils import get_device, save_checkpoint, load_checkpoint


def train_epoch(model, train_loader, criterion, optimizer, device):
    """Train for one epoch"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(train_loader, desc="Training")
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
        pbar.set_postfix({
            'loss': running_loss / total * labels.size(0),
            'acc': 100 * correct / total
        })
    
    epoch_loss = running_loss / len(train_loader)
    epoch_acc = 100 * correct / total
    return epoch_loss, epoch_acc


def evaluate(model, test_loader, criterion, device):
    """Evaluate model on test set"""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        pbar = tqdm(test_loader, desc="Evaluating")
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            pbar.set_postfix({
                'loss': running_loss / total * labels.size(0),
                'acc': 100 * correct / total
            })
    
    epoch_loss = running_loss / len(test_loader)
    epoch_acc = 100 * correct / total
    return epoch_loss, epoch_acc


def train_model(model, train_loader, test_loader, num_epochs=50, 
                lr=0.001, checkpoint_dir='models', model_name='cnn_model'):
    """
    Train CNN model
    
    Args:
        model: Model to train
        train_loader: Training data loader
        test_loader: Test data loader
        num_epochs: Number of training epochs
        lr: Learning rate
        checkpoint_dir: Directory to save checkpoints
        model_name: Name for saved model
        
    Returns:
        Trained model and training history
    """
    device = get_device()
    model = model.to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.1)
    
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    history = {
        'train_loss': [],
        'train_acc': [],
        'test_loss': [],
        'test_acc': []
    }
    
    best_acc = 0.0
    
    print(f"\n{'='*60}")
    print(f"Training Model: {model_name}")
    print(f"Device: {device}")
    print(f"Epochs: {num_epochs}")
    print(f"{'='*60}\n")
    
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        print("-" * 60)
        
        # Train
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        
        # Evaluate
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)
        history['test_loss'].append(test_loss)
        history['test_acc'].append(test_acc)
        
        # Learning rate scheduler
        scheduler.step()
        
        # Save best model
        if test_acc > best_acc:
            best_acc = test_acc
            checkpoint_path = os.path.join(checkpoint_dir, f"{model_name}_best.pth")
            save_checkpoint(model, optimizer, epoch, test_loss, checkpoint_path)
        
        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.2f}%")
        print(f"Best Test Acc: {best_acc:.2f}%")
    
    # Save final model
    final_path = os.path.join(checkpoint_dir, f"{model_name}_final.pth")
    save_checkpoint(model, optimizer, num_epochs-1, test_loss, final_path)
    
    print(f"\n{'='*60}")
    print(f"Training Complete! Best Accuracy: {best_acc:.2f}%")
    print(f"{'='*60}\n")
    
    return model, history

