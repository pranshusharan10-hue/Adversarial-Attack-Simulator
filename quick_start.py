"""
Quick Start Script - Run a minimal version of the pipeline for testing

This script runs a quick demo with fewer epochs for faster testing.
"""

import torch
from src.model import get_model
from src.utils import (
    get_cifar10_dataloaders, get_device, set_seed, 
    get_cifar10_classes, create_directories
)
from src.train import train_model, evaluate
from src.attacks import FGSMAttack, evaluate_attack
from src.visualization import visualize_adversarial_attack, plot_training_history
from torch.nn import CrossEntropyLoss

def quick_demo():
    """Run a quick demo of the pipeline"""
    
    print("="*70)
    print("QUICK START DEMO")
    print("="*70)
    
    # Setup
    set_seed(42)
    device = get_device()
    create_directories()
    
    print(f"\nDevice: {device}")
    print("Loading CIFAR-10 dataset...")
    train_loader, test_loader = get_cifar10_dataloaders(batch_size=128, data_dir="./data")
    print("Dataset loaded!\n")
    
    # Quick training (fewer epochs for demo)
    print("Training model (5 epochs for quick demo)...")
    model = get_model('resnet18', num_classes=10, pretrained=False)
    model, history = train_model(
        model, train_loader, test_loader,
        num_epochs=5,  # Quick demo with 5 epochs
        lr=0.001,
        checkpoint_dir='models',
        model_name='demo_model'
    )
    
    print("\nTraining complete! Plotting history...")
    plot_training_history(history, 'results/demo_training_history.png')
    
    # Quick attack demo
    print("\nGenerating adversarial examples...")
    fgsm_attack = FGSMAttack(model, epsilon=0.031)
    clean_images, adv_images, labels = fgsm_attack.attack_batch(
        test_loader, num_samples=50
    )
    
    clean_acc, adv_acc, attack_success = evaluate_attack(
        model, clean_images, adv_images, labels, device
    )
    
    print(f"\nAttack Results:")
    print(f"  Clean Accuracy: {clean_acc:.2f}%")
    print(f"  Adversarial Accuracy: {adv_acc:.2f}%")
    print(f"  Attack Success Rate: {attack_success:.2f}%")
    
    # Visualize
    print("\nGenerating visualizations...")
    model.eval()
    with torch.no_grad():
        clean_preds = torch.argmax(model(clean_images[:10].to(device)), dim=1).cpu().numpy()
        adv_preds = torch.argmax(model(adv_images[:10].to(device)), dim=1).cpu().numpy()
    
    visualize_adversarial_attack(
        clean_images[:10], adv_images[:10], labels[:10],
        clean_preds, adv_preds,
        num_samples=5,
        save_path='results/demo_adversarial_attack.png'
    )
    
    print("\n" + "="*70)
    print("QUICK DEMO COMPLETE!")
    print("="*70)
    print("\nCheck the 'results/' directory for visualizations.")
    print("For full pipeline, run: python main.py --train_model\n")

if __name__ == '__main__':
    quick_demo()

