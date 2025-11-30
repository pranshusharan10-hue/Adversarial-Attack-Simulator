# Pixel Attribution Based Adversarial Analysis & Defense in CNNs

## 🎯 Project Overview

This project investigates pixel-level vulnerabilities in CNN image classifiers by identifying critical pixels through attribution methods like Grad-CAM and Integrated Gradients. It demonstrates how small adversarial perturbations on these pixels drastically affect predictions and proposes a robust defense strategy using adversarial training.

## 👨‍🎓 Student
3rd Year B.Tech Student, LNMIIT

## 👨‍🏫 Supervisor
Prof. Ankit Kumar Jain

## 📁 Project Structure

```
miniproject/
├── models/              # Saved model checkpoints
├── results/             # Generated visualizations and results
├── data/                # CIFAR-10 dataset (auto-downloaded)
├── src/
│   ├── __init__.py
│   ├── model.py         # CNN model architecture
│   ├── train.py         # Training script
│   ├── attacks.py       # FGSM and other adversarial attacks
│   ├── attributions.py  # Grad-CAM, IG, Saliency
│   ├── defense.py       # Adversarial training
│   ├── evaluation.py    # Evaluation metrics
│   ├── visualization.py # Plotting utilities
│   └── utils.py         # Helper functions
├── main.py              # Main pipeline script
├── streamlit_app.py     # Streamlit UI (optional)
├── requirements.txt     # Dependencies
└── README.md           # This file
```

## 🚀 Quick Start

### Step 1: Verify Setup

```bash
python verify_setup.py
```

This will check if all dependencies are installed correctly.

### Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 3: Run Project

**Option A: Quick Demo (Fast Testing)**
```bash
python quick_start.py
```
Runs a 5-epoch demo for quick verification.

**Option B: Complete Pipeline**
```bash
# Train baseline model
python main.py --train_model --num_epochs 30

# Run explainability analysis
python main.py --phase 2

# Train defended model
python main.py --train_defense --defense_epochs 20

# Or run all at once
python main.py --train_model --train_defense --num_epochs 30 --defense_epochs 20
```

**Option C: Interactive UI (Optional)**
```bash
streamlit run streamlit_app.py
```
Opens a browser interface for interactive exploration.

### Detailed Documentation

- **`PROJECT_GUIDE.md`** - Complete guide with all commands and options
- **`IMPLEMENTATION_SUMMARY.md`** - Technical implementation details

## 📊 Features

- ✅ CNN Training on CIFAR-10
- ✅ FGSM Adversarial Attack
- ✅ Pixel Attribution (Grad-CAM, Integrated Gradients, Saliency)
- ✅ Top-k Pixel Masking & Perturbation
- ✅ Attribution Similarity Metrics
- ✅ Adversarial Training Defense
- ✅ Comprehensive Visualizations
- ✅ Interactive Streamlit UI

## 📈 Project Phases

1. **Phase 1**: CNN Training & FGSM Attack
2. **Phase 2**: Explainability & Pixel-Level Attack
3. **Phase 3**: Defense via Adversarial Training

## 📚 References

- Goodfellow et al., "Explaining and Harnessing Adversarial Examples"
- Selvaraju et al., "Grad-CAM"
- Adebayo et al., "Sanity Checks for Saliency Maps"

