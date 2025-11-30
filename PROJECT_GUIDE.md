# 📚 Complete Project Guide

## 🚀 Getting Started

### 1. Installation

```bash
# Install all dependencies
pip install -r requirements.txt
```

### 2. Quick Demo (Fast Testing)

For a quick demonstration with fewer epochs (for testing purposes):

```bash
python quick_start.py
```

This will:
- Train a model for 5 epochs
- Generate adversarial examples
- Create basic visualizations

### 3. Full Pipeline

To run the complete project pipeline:

```bash
# Phase 1: Train baseline model and generate attacks
python main.py --train_model --num_epochs 30

# Phase 2: Run explainability analysis (uses Phase 1 results)
python main.py --phase 2

# Phase 3: Train defended model
python main.py --train_defense --defense_epochs 20

# Or run all phases sequentially
python main.py --train_model --train_defense --num_epochs 30 --defense_epochs 20
```

### 4. Interactive UI

Launch the Streamlit interface:

```bash
streamlit run streamlit_app.py
```

Then open your browser to the URL shown (typically `http://localhost:8501`)

## 📁 Project Structure

```
miniproject/
├── src/                    # Source code modules
│   ├── model.py           # CNN architectures
│   ├── train.py           # Training utilities
│   ├── attacks.py         # FGSM attack implementation
│   ├── attributions.py    # Grad-CAM, IG, Saliency
│   ├── defense.py         # Adversarial training
│   ├── evaluation.py      # Metrics and evaluation
│   ├── visualization.py   # Plotting functions
│   └── utils.py           # Helper functions
├── models/                # Saved model checkpoints (auto-created)
├── results/               # Generated visualizations (auto-created)
├── data/                  # CIFAR-10 dataset (auto-downloaded)
├── main.py               # Main pipeline script
├── quick_start.py        # Quick demo script
├── streamlit_app.py      # Interactive UI
├── requirements.txt      # Dependencies
└── README.md            # Project overview
```

## 🔧 Command Line Arguments

### Main Script (`main.py`)

```bash
# General
--seed SEED                    # Random seed (default: 42)
--data_dir DIR                 # Data directory (default: ./data)
--model_type TYPE              # resnet18 or simple_cnn (default: resnet18)

# Phase 1: Training
--train_model                  # Train baseline model
--force_train                  # Force retrain even if model exists
--num_epochs N                 # Training epochs (default: 30)
--batch_size N                 # Batch size (default: 128)
--lr RATE                      # Learning rate (default: 0.001)
--epsilon EPS                  # FGSM epsilon (default: 0.031)
--num_attack_samples N         # Samples to attack (default: 1000)
--num_analysis_samples N       # Samples for analysis (default: 50)

# Phase 3: Defense
--train_defense                # Train defended model
--defense_epochs N             # Defense training epochs (default: 20)
--defense_lr RATE              # Defense learning rate (default: 0.0001)

# Phase Selection
--phase N                      # Run specific phase (1, 2, or 3). None = all phases
```

### Examples

```bash
# Train baseline model only
python main.py --train_model --num_epochs 30

# Run only Phase 2 (explainability)
python main.py --phase 2

# Full pipeline with custom settings
python main.py --train_model --train_defense \
               --num_epochs 50 \
               --defense_epochs 30 \
               --epsilon 0.05 \
               --batch_size 64

# Quick test run
python main.py --train_model --num_epochs 5 --num_attack_samples 50
```

## 📊 Expected Outputs

After running the pipeline, you'll find in `results/`:

### Phase 1
- `phase1_training_history.png` - Training curves
- `phase1_adversarial_attack.png` - Clean vs adversarial examples

### Phase 2
- `phase2_attributions_clean_sample*.png` - Attribution maps for clean images
- `phase2_attributions_adv_sample*.png` - Attribution maps for adversarial images
- `phase2_confidence_vs_k.png` - Confidence drop vs number of masked pixels

### Phase 3
- `phase3_defense_training_history.png` - Defense training curves
- `phase3_attack_comparison.png` - Before/after defense comparison
- `phase3_confusion_baseline.png` - Baseline confusion matrix
- `phase3_confusion_defended.png` - Defended model confusion matrix

## 🔬 Understanding the Results

### Phase 1 Results
- **Clean Accuracy**: Model performance on normal images (should be ~70-80%)
- **Adversarial Accuracy**: Performance on attacked images (typically drops significantly)
- **Attack Success Rate**: Percentage of predictions that changed

### Phase 2 Results
- **Attribution Maps**: Show which pixels the model considers important
- **Top-k Analysis**: Shows how masking important pixels affects predictions
- **Similarity Metrics**: Quantify how attributions change after attacks

### Phase 3 Results
- **Defense Improvement**: Compare adversarial accuracy before/after defense
- **Robustness**: Defended model should maintain higher accuracy under attack

## 💡 Tips

1. **First Run**: Start with `quick_start.py` to verify everything works
2. **Training Time**: Full training takes ~30-60 minutes on GPU, longer on CPU
3. **Memory**: If you get OOM errors, reduce `--batch_size`
4. **Custom Models**: You can modify `src/model.py` to add custom architectures

## 🐛 Troubleshooting

### Model Not Found Error
```
Solution: Run with --train_model flag first
```

### Out of Memory
```
Solution: Reduce batch_size or num_samples
```

### Import Errors
```
Solution: pip install -r requirements.txt
```

### Grad-CAM Errors
```
Solution: Ensure pytorch-grad-cam is installed correctly
```

## 📝 Notes

- Models are saved automatically in `models/` directory
- Training checkpoints allow resuming from interruptions
- All visualizations are saved automatically
- The project uses CIFAR-10 by default (auto-downloaded)

## 🎓 For Submission

Ensure you have:
1. ✅ All three phases complete
2. ✅ All visualizations generated
3. ✅ Trained models saved
4. ✅ Results documented
5. ✅ README updated (optional)

You can verify completeness by checking:
- `models/` has baseline and defended models
- `results/` has all visualization files
- Models achieve reasonable accuracy (>70% clean)

---

**Good luck with your submission!** 🚀

