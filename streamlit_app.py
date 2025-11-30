"""
Streamlit UI for Adversarial Explainability and Defense Project

Interactive visualization of the complete pipeline
"""

import streamlit as st
import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import os

from src.model import get_model
from src.utils import (
    get_device, load_checkpoint, get_cifar10_classes,
    get_cifar10_dataloaders
)
from src.attacks import FGSMAttack, evaluate_attack
from src.attributions import AttributionAnalyzer
from src.evaluation import compute_attribution_similarity, evaluate_top_k_masking
from src.visualization import (
    denormalize_image, visualize_attribution_maps,
    plot_confidence_vs_k
)


# Page configuration
st.set_page_config(
    page_title="Adversarial Explainability & Defense",
    page_icon="🔍",
    layout="wide"
)

# Title
st.title("🔍 Pixel Attribution Based Adversarial Analysis & Defense")
st.markdown("**Interactive Demo** | 3rd Year B.Tech Project, LNMIIT")
st.markdown("---")

# Sidebar
st.sidebar.title("⚙️ Configuration")
model_type = st.sidebar.selectbox("Model Architecture", ["resnet18", "simple_cnn"])
epsilon = st.sidebar.slider("FGSM Epsilon", 0.01, 0.1, 0.031, 0.01)
num_samples = st.sidebar.slider("Number of Samples", 1, 50, 10)

# Initialize
device = get_device()
classes = get_cifar10_classes()

# Load model
@st.cache_resource
def load_model(model_type):
    """Load trained model"""
    model = get_model(model_type, num_classes=10, pretrained=False)
    model_path = f"models/{model_type}_baseline_best.pth"
    
    if not os.path.exists(model_path):
        st.error(f"Model not found at {model_path}. Please train the model first using main.py")
        return None
    
    epoch, loss = load_checkpoint(model, model_path, device)
    model = model.to(device)
    model.eval()
    return model

# Main content
tab1, tab2, tab3, tab4 = st.tabs(["🏠 Overview", "⚔️ Attack Analysis", "🔍 Explainability", "🛡️ Defense"])

with tab1:
    st.header("Project Overview")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📌 Objectives")
        st.markdown("""
        - Train and evaluate CNN classifier on CIFAR-10
        - Identify important pixels using Grad-CAM, Integrated Gradients, and Saliency
        - Attack top-k important pixels to show prediction change
        - Quantify explainability drift using similarity metrics
        - Retrain model using adversarial training and compare robustness
        - Visualize model behavior before and after attacks/defenses
        """)
    
    with col2:
        st.subheader("🧰 Technology Stack")
        st.markdown("""
        - **PyTorch, Torchvision**: Deep learning framework
        - **Captum**: Attribution methods
        - **Grad-CAM**: Spatial attribution visualization
        - **FGSM**: Fast Gradient Sign Method attack
        - **Streamlit**: Interactive UI (this app!)
        """)
    
    st.subheader("📈 Project Phases")
    st.markdown("""
    1. **Phase 1**: CNN Training & FGSM Attack
    2. **Phase 2**: Explainability & Pixel-Level Attack
    3. **Phase 3**: Defense via Adversarial Training
    """)
    
    if st.button("🚀 Run Quick Demo"):
        with st.spinner("Loading model and data..."):
            model = load_model(model_type)
            if model:
                st.success("Model loaded successfully!")
                
                # Quick stats
                st.subheader("Quick Statistics")
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Model Type", model_type.upper())
                with col2:
                    st.metric("Device", str(device))
                with col3:
                    st.metric("Classes", len(classes))

with tab2:
    st.header("⚔️ Adversarial Attack Analysis")
    
    model = load_model(model_type)
    
    if model:
        if st.button("Generate Adversarial Examples"):
            with st.spinner("Loading data and generating attacks..."):
                _, test_loader = get_cifar10_dataloaders(batch_size=32, data_dir="./data")
                
                fgsm_attack = FGSMAttack(model, epsilon=epsilon)
                clean_images, adv_images, labels = fgsm_attack.attack_batch(
                    test_loader, num_samples=num_samples
                )
                
                # Evaluate attack
                clean_acc, adv_acc, attack_success = evaluate_attack(
                    model, clean_images, adv_images, labels, device
                )
                
                # Display metrics
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Clean Accuracy", f"{clean_acc:.2f}%")
                with col2:
                    st.metric("Adversarial Accuracy", f"{adv_acc:.2f}%", 
                             delta=f"{(adv_acc-clean_acc):.2f}%")
                with col3:
                    st.metric("Attack Success Rate", f"{attack_success:.2f}%")
                
                # Visualize samples
                st.subheader("Sample Adversarial Examples")
                num_viz = min(5, len(clean_images))
                
                for i in range(num_viz):
                    col1, col2, col3 = st.columns(3)
                    
                    # Clean image
                    clean_img = denormalize_image(clean_images[i])
                    with col1:
                        st.image(clean_img, caption=f"Clean Image\nTrue: {classes[labels[i]]}")
                    
                    # Adversarial image
                    adv_img = denormalize_image(adv_images[i])
                    with col2:
                        st.image(adv_img, caption=f"Adversarial Image")
                    
                    # Predictions
                    with torch.no_grad():
                        clean_pred = torch.argmax(model(clean_images[i:i+1].to(device)), dim=1).item()
                        adv_pred = torch.argmax(model(adv_images[i:i+1].to(device)), dim=1).item()
                    
                    with col3:
                        st.markdown(f"**Predictions:**")
                        st.markdown(f"- Clean: {classes[clean_pred]}")
                        st.markdown(f"- Adversarial: {classes[adv_pred]}")
                        if clean_pred != adv_pred:
                            st.error("⚠️ Prediction Changed!")
                        else:
                            st.success("✓ Prediction Unchanged")
    else:
        st.error("Please train the model first using: `python main.py --train_model`")

with tab3:
    st.header("🔍 Explainability Analysis")
    
    model = load_model(model_type)
    
    if model:
        st.subheader("Attribution Methods")
        
        if st.button("Generate Attributions"):
            with st.spinner("Loading data and computing attributions..."):
                _, test_loader = get_cifar10_dataloaders(batch_size=1, data_dir="./data")
                
                # Get a sample
                sample_iter = iter(test_loader)
                image, label = next(sample_iter)
                image = image.to(device)
                label = label.item()
                
                # Get prediction
                with torch.no_grad():
                    output = model(image)
                    pred = torch.argmax(output, dim=1).item()
                
                st.markdown(f"**True Label:** {classes[label]}")
                st.markdown(f"**Predicted Label:** {classes[pred]}")
                
                # Initialize analyzer
                analyzer = AttributionAnalyzer(model)
                
                # Find target layer
                target_layer = None
                for name, module in reversed(list(model.named_modules())):
                    if isinstance(module, torch.nn.Conv2d):
                        target_layer = module
                        break
                
                # Get attributions
                attributions = analyzer.get_attribution_maps(image, pred, target_layer)
                
                # Display original image
                img_display = denormalize_image(image[0])
                st.image(img_display, caption="Original Image", width=200)
                
                # Display attribution maps
                col1, col2, col3 = st.columns(3)
                
                if attributions.get('grad_cam') is not None:
                    with col1:
                        fig, ax = plt.subplots(figsize=(5, 5))
                        ax.imshow(img_display)
                        ax.imshow(attributions['grad_cam'], cmap='jet', alpha=0.5)
                        ax.set_title("Grad-CAM")
                        ax.axis('off')
                        st.pyplot(fig)
                
                if attributions.get('integrated_gradients') is not None:
                    with col2:
                        fig, ax = plt.subplots(figsize=(5, 5))
                        ax.imshow(img_display)
                        ig_norm = analyzer.normalize_attribution(attributions['integrated_gradients'])
                        ax.imshow(ig_norm, cmap='jet', alpha=0.5)
                        ax.set_title("Integrated Gradients")
                        ax.axis('off')
                        st.pyplot(fig)
                
                if attributions.get('saliency') is not None:
                    with col3:
                        fig, ax = plt.subplots(figsize=(5, 5))
                        ax.imshow(img_display)
                        sal_norm = analyzer.normalize_attribution(attributions['saliency'])
                        ax.imshow(sal_norm, cmap='jet', alpha=0.5)
                        ax.set_title("Saliency")
                        ax.axis('off')
                        st.pyplot(fig)
        
        st.subheader("Top-k Pixel Analysis")
        k_value = st.slider("Select k (number of pixels)", 10, 500, 100, 10)
        
        if st.button("Analyze Top-k Pixels"):
            with st.spinner("Analyzing top-k pixels..."):
                _, test_loader = get_cifar10_dataloaders(batch_size=32, data_dir="./data")
                
                analyzer = AttributionAnalyzer(model)
                fgsm_attack = FGSMAttack(model, epsilon=epsilon)
                clean_images, _, labels = fgsm_attack.attack_batch(test_loader, num_samples=10)
                
                # Get attribution for first sample
                sample_img = clean_images[0:1]
                with torch.no_grad():
                    pred = torch.argmax(model(sample_img.to(device)), dim=1).item()
                
                attr_map = analyzer.integrated_gradients(sample_img, pred)
                
                # Top-k analysis
                if attr_map is not None:
                    # Convert to batch format
                    attr_batch = torch.tensor(attr_map).unsqueeze(0).repeat(10, 1, 1)
                    
                    k_values = [k_value] if k_value else [10, 50, 100, 200]
                    results, _ = evaluate_top_k_masking(
                        model, clean_images[:10], labels[:10], attr_batch,
                        k_values=k_values, device=device
                    )
                    
                    for k in k_values:
                        st.markdown(f"**k={k}:**")
                        st.markdown(f"- Original Confidence: {results[k]['avg_original_confidence']:.4f}")
                        st.markdown(f"- Masked Confidence: {results[k]['avg_masked_confidence']:.4f}")
                        st.markdown(f"- Confidence Drop: {results[k]['avg_confidence_drop']:.4f}")
    else:
        st.error("Please train the model first using: `python main.py --train_model`")

with tab4:
    st.header("🛡️ Defense Analysis")
    
    st.info("This section compares baseline and defended models. Please run Phase 3 training first.")
    
    baseline_path = f"models/{model_type}_baseline_best.pth"
    defended_path = f"models/{model_type}_defended_best.pth"
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Baseline Model")
        if os.path.exists(baseline_path):
            st.success("✓ Model available")
        else:
            st.error("✗ Model not found")
    
    with col2:
        st.subheader("Defended Model")
        if os.path.exists(defended_path):
            st.success("✓ Model available")
        else:
            st.warning("✗ Model not found. Run: `python main.py --train_defense`")
    
    if os.path.exists(baseline_path) and os.path.exists(defended_path):
        if st.button("Compare Models"):
            with st.spinner("Comparing models..."):
                baseline_model = get_model(model_type, num_classes=10, pretrained=False)
                load_checkpoint(baseline_model, baseline_path, device)
                baseline_model = baseline_model.to(device)
                baseline_model.eval()
                
                defended_model = get_model(model_type, num_classes=10, pretrained=False)
                load_checkpoint(defended_model, defended_path, device)
                defended_model = defended_model.to(device)
                defended_model.eval()
                
                _, test_loader = get_cifar10_dataloaders(batch_size=128, data_dir="./data")
                
                # Evaluate
                baseline_attack = FGSMAttack(baseline_model, epsilon=epsilon)
                defended_attack = FGSMAttack(defended_model, epsilon=epsilon)
                
                from src.defense import evaluate_adversarial_defense
                from torch.nn import CrossEntropyLoss
                criterion = CrossEntropyLoss()
                
                _, baseline_clean, _, baseline_adv = evaluate_adversarial_defense(
                    baseline_model, test_loader, baseline_attack, criterion, device
                )
                
                _, defended_clean, _, defended_adv = evaluate_adversarial_defense(
                    defended_model, test_loader, defended_attack, criterion, device
                )
                
                # Display comparison
                st.subheader("Performance Comparison")
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric("Baseline Clean", f"{baseline_clean:.2f}%")
                with col2:
                    st.metric("Baseline Adversarial", f"{baseline_adv:.2f}%")
                with col3:
                    st.metric("Defended Clean", f"{defended_clean:.2f}%")
                with col4:
                    st.metric("Defended Adversarial", f"{defended_adv:.2f}%",
                             delta=f"{(defended_adv-baseline_adv):.2f}%")

# Footer
st.markdown("---")
st.markdown("**Project:** Pixel Attribution Based Adversarial Analysis & Defense in CNNs | **Supervisor:** Prof. Ankit Kumar Jain")

