# Prediction Depth for Reliable and Efficient Inference

Early exit and abstention under distribution shift using prediction depth.

## Project Structure

```
prediction-depth/
├── configs/
│   └── phase1.yaml           # All hyperparameters (single source of truth)
├── data/                      # Downloaded datasets (auto-created)
├── src/
│   ├── utils.py               # Seeding, checkpointing, logging
│   ├── datasets.py            # CIFAR-10, CIFAR-10-C, SVHN loaders
│   ├── model.py               # CIFAR-adapted ResNet-18
│   ├── train.py               # Training loop (200 epochs)
│   ├── evaluate.py            # Test eval, confusion matrix, plots
│   └── verify_setup.py        # Quick sanity check
├── checkpoints/               # Saved model weights
├── results/                   # Logs, plots, metrics
├── requirements.txt
└── README.md
```

## Setup

```bash
# 1. Create environment
conda create -n pd python=3.10 -y
conda activate pd

# 2. Install PyTorch (adjust for your CUDA version)
#    See https://pytorch.org/get-started/locally/
conda install pytorch torchvision pytorch-cuda=12.1 -c pytorch -c nvidia

# 3. Install remaining dependencies
pip install -r requirements.txt
```

## Phase 1: Baseline Training

```bash
# Step 1 — Verify everything works (downloads CIFAR-10, runs one batch)
cd prediction-depth
python src/verify_setup.py --config configs/phase1.yaml

# Step 2 — Train ResNet-18 for 200 epochs (~30-60 min on GPU)
python src/train.py --config configs/phase1.yaml

# Step 3 — Evaluate on test set, generate plots
python src/evaluate.py --config configs/phase1.yaml
```

### Expected Results
- **Val accuracy**: 93–95%
- **Test accuracy**: 93–95%
- **Outputs in `results/`**: training_log.csv, training_curves.png, confusion_matrix.png, test_results.txt

## CIFAR-10-C Setup (needed from Phase 3)

Download from: https://zenodo.org/record/2535967
Place files so the structure is:
```
data/CIFAR-10-C/
├── brightness.npy
├── contrast.npy
├── ... (19 corruption files)
└── labels.npy
```
