"""
Main Pipeline Script for Adversarial Explainability and Defense Project

This script orchestrates all three phases:
1. Phase 1: CNN Training & FGSM Attack
2. Phase 2: Explainability & Pixel-Level Attack
3. Phase 3: Defense via Adversarial Training
"""

import torch
import numpy as np
import argparse
import os
from pathlib import Path

from src.model import get_model
from src.utils import (
    get_cifar10_dataloaders, get_device, set_seed, 
    get_cifar10_classes, load_checkpoint, create_directories
)
from src.train import train_model, evaluate
from src.attacks import FGSMAttack, evaluate_attack, perturb_top_k_pixels
from src.attributions import AttributionAnalyzer
from src.defense import adversarial_training, evaluate_adversarial_defense
from src.evaluation import (
    compute_attribution_similarity, evaluate_top_k_masking, 
    get_confusion_matrix
)
from src.visualization import (
    plot_training_history, visualize_adversarial_attack,
    visualize_attribution_maps, plot_confidence_vs_k,
    plot_confusion_matrix, plot_attribution_similarity,
    plot_attack_comparison
)


def phase1_training_and_attack(args):
    """
    Phase 1: Train CNN and perform FGSM attack
    """
    print("\n" + "="*70)
    print("PHASE 1: CNN TRAINING & FGSM ATTACK")
    print("="*70 + "\n")
    
    device = get_device()
    classes = get_cifar10_classes()
    
    # Create directories
    create_directories()
    
    # Get dataloaders
    print("Loading CIFAR-10 dataset...")
    train_loader, test_loader = get_cifar10_dataloaders(
        batch_size=args.batch_size, 
        data_dir=args.data_dir
    )
    print("Dataset loaded successfully!\n")
    
    # Initialize model
    print(f"Initializing {args.model_type} model...")
    model = get_model(args.model_type, num_classes=10, pretrained=False)
    model = model.to(device)
    print(f"Model initialized on {device}\n")
    
    # Train model
    model_path = f"models/{args.model_type}_best.pth"
    if args.train_model and (not os.path.exists(model_path) or args.force_train):
        print("Training model from scratch...")
        model, history = train_model(
            model, train_loader, test_loader,
            num_epochs=args.num_epochs,
            lr=args.lr,
            checkpoint_dir='models',
            model_name=f"{args.model_type}_baseline"
        )
        plot_training_history(history, 'results/phase1_training_history.png')
    else:
        print(f"Loading pretrained model from {model_path}...")
        epoch, loss = load_checkpoint(model, model_path, device)
        print(f"Model loaded (epoch {epoch}, loss {loss:.4f})\n")
    
    # Evaluate on clean test set
    print("Evaluating on clean test set...")
    from src.train import evaluate
    from torch.nn import CrossEntropyLoss
    criterion = CrossEntropyLoss()
    clean_loss, clean_acc = evaluate(model, test_loader, criterion, device)
    print(f"Clean Test Accuracy: {clean_acc:.2f}%\n")
    
    # FGSM Attack
    print("Generating FGSM adversarial examples...")
    fgsm_attack = FGSMAttack(model, epsilon=args.epsilon)
    
    # Attack a subset of test samples for analysis
    clean_images, adv_images, labels = fgsm_attack.attack_batch(
        test_loader, 
        num_samples=args.num_attack_samples
    )
    
    # Evaluate attack
    clean_acc, adv_acc, attack_success_rate = evaluate_attack(
        model, clean_images, adv_images, labels, device
    )
    
    print(f"\nAttack Results:")
    print(f"  Clean Accuracy: {clean_acc:.2f}%")
    print(f"  Adversarial Accuracy: {adv_acc:.2f}%")
    print(f"  Attack Success Rate: {attack_success_rate:.2f}%")
    print(f"  Accuracy Drop: {clean_acc - adv_acc:.2f}%\n")
    
    # Get predictions for visualization
    model.eval()
    with torch.no_grad():
        clean_images_t = clean_images[:10].to(device)
        adv_images_t = adv_images[:10].to(device)
        labels_t = labels[:10].to(device)
        
        clean_preds = torch.argmax(model(clean_images_t), dim=1).cpu().numpy()
        adv_preds = torch.argmax(model(adv_images_t), dim=1).cpu().numpy()
    
    # Visualize adversarial attack
    print("Generating adversarial attack visualizations...")
    visualize_adversarial_attack(
        clean_images[:10], adv_images[:10], labels[:10],
        clean_preds, adv_preds,
        num_samples=10,
        save_path='results/phase1_adversarial_attack.png'
    )
    
    return model, train_loader, test_loader, clean_images[:args.num_analysis_samples], \
           adv_images[:args.num_analysis_samples], labels[:args.num_analysis_samples]


def phase2_explainability(model, clean_images, adv_images, labels, args):
    """
    Phase 2: Explainability analysis and pixel-level attacks
    """
    print("\n" + "="*70)
    print("PHASE 2: EXPLAINABILITY & PIXEL-LEVEL ATTACK")
    print("="*70 + "\n")
    
    device = get_device()
    classes = get_cifar10_classes()
    
    # Initialize attribution analyzer
    print("Initializing attribution analyzer...")
    analyzer = AttributionAnalyzer(model)
    
    # Find target layer for Grad-CAM
    target_layer = None
    for name, module in reversed(list(model.named_modules())):
        if isinstance(module, torch.nn.Conv2d):
            target_layer = module
            print(f"Using layer '{name}' for Grad-CAM")
            break
    
    # Analyze a few samples
    print(f"\nAnalyzing {len(clean_images)} samples...")
    all_clean_attrs = []
    all_adv_attrs = []
    
    for i in range(min(5, len(clean_images))):
        print(f"\nSample {i+1}/{min(5, len(clean_images))}:")
        img = clean_images[i:i+1]
        adv_img = adv_images[i:i+1]
        label = labels[i].item()
        
        # Get predictions
        model.eval()
        with torch.no_grad():
            clean_pred = torch.argmax(model(img.to(device)), dim=1).item()
            adv_pred = torch.argmax(model(adv_img.to(device)), dim=1).item()
        
        print(f"  True Label: {classes[label]}")
        print(f"  Clean Prediction: {classes[clean_pred]}")
        print(f"  Adversarial Prediction: {classes[adv_pred]}")
        
        # Get attributions for clean image
        clean_attrs = analyzer.get_attribution_maps(img, clean_pred, target_layer)
        all_clean_attrs.append(clean_attrs)
        
        # Get attributions for adversarial image
        adv_attrs = analyzer.get_attribution_maps(adv_img, adv_pred, target_layer)
        all_adv_attrs.append(adv_attrs)
        
        # Visualize attributions
        visualize_attribution_maps(
            img[0], clean_attrs, label, clean_pred,
            save_path=f'results/phase2_attributions_clean_sample{i}.png'
        )
        
        if clean_pred != adv_pred:
            visualize_attribution_maps(
                adv_img[0], adv_attrs, label, adv_pred,
                save_path=f'results/phase2_attributions_adv_sample{i}.png'
            )
            
            # Compute attribution similarity
            if clean_attrs.get('integrated_gradients') is not None and \
               adv_attrs.get('integrated_gradients') is not None:
                similarity = compute_attribution_similarity(
                    clean_attrs['integrated_gradients'],
                    adv_attrs['integrated_gradients']
                )
                print(f"  Attribution Similarity: {similarity}")
    
    # Top-k pixel masking analysis
    print("\n" + "-"*70)
    print("Top-k Pixel Masking Analysis")
    print("-"*70)
    
    # Use first sample for detailed analysis
    sample_img = clean_images[0:1]
    sample_label = labels[0:1]
    sample_attr = all_clean_attrs[0]['integrated_gradients']
    
    if sample_attr is not None:
        # Convert to numpy if needed
        if isinstance(sample_attr, torch.Tensor):
            sample_attr = sample_attr.cpu().numpy()
        
        # Expand to batch format
        attr_batch = torch.tensor(sample_attr).unsqueeze(0).repeat(len(clean_images[:10]), 1, 1)
        
        k_values = [10, 50, 100, 200]
        confidence_results, _ = evaluate_top_k_masking(
            model, clean_images[:10], labels[:10], attr_batch, 
            k_values=k_values, device=device
        )
        
        print("\nConfidence Drop Results:")
        for k in k_values:
            print(f"  k={k}: {confidence_results[k]['avg_confidence_drop']:.4f}")
        
        plot_confidence_vs_k(confidence_results, 'results/phase2_confidence_vs_k.png')
    
    return analyzer, all_clean_attrs, all_adv_attrs


def phase3_defense(model, train_loader, test_loader, args):
    """
    Phase 3: Adversarial training defense
    """
    print("\n" + "="*70)
    print("PHASE 3: DEFENSE VIA ADVERSARIAL TRAINING")
    print("="*70 + "\n")
    
    device = get_device()
    
    # Create a copy of the model for adversarial training
    print("Creating model copy for adversarial training...")
    defended_model = get_model(args.model_type, num_classes=10, pretrained=False)
    defended_model.load_state_dict(model.state_dict())  # Start from baseline
    
    # Adversarial training
    defended_model_path = f"models/{args.model_type}_defended_best.pth"
    if args.train_defense and (not os.path.exists(defended_model_path) or args.force_train):
        print("Starting adversarial training...")
        defended_model, defense_history = adversarial_training(
            defended_model, train_loader, test_loader,
            num_epochs=args.defense_epochs,
            epsilon=args.epsilon,
            lr=args.defense_lr,
            checkpoint_dir='models',
            model_name=f"{args.model_type}_defended",
            alpha=0.5
        )
        
        # Plot defense training history
        plot_training_history(defense_history, 'results/phase3_defense_training_history.png')
    else:
        print(f"Loading defended model from {defended_model_path}...")
        epoch, loss = load_checkpoint(defended_model, defended_model_path, device)
        print(f"Defended model loaded (epoch {epoch}, loss {loss:.4f})\n")
    
    # Evaluate defense
    print("\nEvaluating defended model...")
    fgsm_attack = FGSMAttack(defended_model, epsilon=args.epsilon)
    from torch.nn import CrossEntropyLoss
    criterion = CrossEntropyLoss()
    
    clean_loss, clean_acc, adv_loss, adv_acc = evaluate_adversarial_defense(
        defended_model, test_loader, fgsm_attack, criterion, device
    )
    
    print(f"\nDefense Results:")
    print(f"  Clean Accuracy: {clean_acc:.2f}%")
    print(f"  Adversarial Accuracy: {adv_acc:.2f}%")
    
    # Compare with baseline
    baseline_fgsm = FGSMAttack(model, epsilon=args.epsilon)
    _, baseline_clean_acc, _, baseline_adv_acc = evaluate_adversarial_defense(
        model, test_loader, baseline_fgsm, criterion, device
    )
    
    print(f"\nBaseline (Before Defense):")
    print(f"  Clean Accuracy: {baseline_clean_acc:.2f}%")
    print(f"  Adversarial Accuracy: {baseline_adv_acc:.2f}%")
    
    # Visualize comparison
    plot_attack_comparison(
        baseline_clean_acc, baseline_adv_acc, adv_acc,
        save_path='results/phase3_attack_comparison.png'
    )
    
    # Confusion matrices
    print("\nGenerating confusion matrices...")
    cm_baseline, _, _ = get_confusion_matrix(model, test_loader, device)
    cm_defended, _, _ = get_confusion_matrix(defended_model, test_loader, device)
    
    classes = get_cifar10_classes()
    plot_confusion_matrix(
        cm_baseline, classes,
        save_path='results/phase3_confusion_baseline.png',
        title='Confusion Matrix: Baseline Model'
    )
    plot_confusion_matrix(
        cm_defended, classes,
        save_path='results/phase3_confusion_defended.png',
        title='Confusion Matrix: Defended Model'
    )
    
    return defended_model


def main():
    parser = argparse.ArgumentParser(description='Adversarial Explainability and Defense Pipeline')
    
    # General arguments
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--data_dir', type=str, default='./data', help='Data directory')
    parser.add_argument('--model_type', type=str, default='resnet18', 
                       choices=['resnet18', 'simple_cnn'], help='Model architecture')
    
    # Phase 1 arguments
    parser.add_argument('--train_model', action='store_true', help='Train baseline model')
    parser.add_argument('--force_train', action='store_true', help='Force retrain even if model exists')
    parser.add_argument('--num_epochs', type=int, default=30, help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=128, help='Batch size')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--epsilon', type=float, default=0.031, help='FGSM epsilon')
    parser.add_argument('--num_attack_samples', type=int, default=1000, 
                       help='Number of samples to attack')
    parser.add_argument('--num_analysis_samples', type=int, default=50,
                       help='Number of samples for detailed analysis')
    
    # Phase 3 arguments
    parser.add_argument('--train_defense', action='store_true', help='Train defended model')
    parser.add_argument('--defense_epochs', type=int, default=20, help='Defense training epochs')
    parser.add_argument('--defense_lr', type=float, default=0.0001, help='Defense learning rate')
    
    # Phase selection
    parser.add_argument('--phase', type=int, choices=[1, 2, 3], default=None,
                       help='Run specific phase only (1, 2, or 3). If None, runs all phases.')
    
    args = parser.parse_args()
    
    # Set seed for reproducibility
    set_seed(args.seed)
    
    # Run phases
    if args.phase == 1 or args.phase is None:
        model, train_loader, test_loader, clean_images, adv_images, labels = \
            phase1_training_and_attack(args)
    
    if args.phase == 2 or (args.phase is None and args.phase != 1):
        if args.phase == 2:
            # Load model and data for phase 2
            device = get_device()
            model = get_model(args.model_type, num_classes=10, pretrained=False)
            model_path = f"models/{args.model_type}_best.pth"
            load_checkpoint(model, model_path, device)
            model = model.to(device)
            
            # Load test data
            _, test_loader = get_cifar10_dataloaders(args.batch_size, args.data_dir)
            fgsm_attack = FGSMAttack(model, epsilon=args.epsilon)
            clean_images, adv_images, labels = fgsm_attack.attack_batch(
                test_loader, num_samples=args.num_analysis_samples
            )
            train_loader = None
        
        analyzer, clean_attrs, adv_attrs = phase2_explainability(
            model, clean_images, adv_images, labels, args
        )
    
    if args.phase == 3 or args.phase is None:
        if args.phase == 3:
            # Load model and data for phase 3
            device = get_device()
            model = get_model(args.model_type, num_classes=10, pretrained=False)
            model_path = f"models/{args.model_type}_best.pth"
            load_checkpoint(model, model_path, device)
            
            train_loader, test_loader = get_cifar10_dataloaders(
                args.batch_size, args.data_dir
            )
        
        defended_model = phase3_defense(model, train_loader, test_loader, args)
    
    print("\n" + "="*70)
    print("PIPELINE COMPLETE!")
    print("="*70)
    print("\nResults saved in 'results/' directory")
    print("Model checkpoints saved in 'models/' directory\n")


if __name__ == '__main__':
    main()

