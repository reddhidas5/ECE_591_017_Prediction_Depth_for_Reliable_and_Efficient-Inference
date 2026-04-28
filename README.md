# Prediction Depth for Reliable and Efficient Inference

**Early Exit and Abstention Under Distribution Shift Using Prediction Depth in Deep Neural Networks**

*Reddhi Das & Labib Kasim — NC State University, ECE 591-017: Deep Learning Beyond Accuracy, Spring 2026*

---

## Overview

Standard deep networks process every input through the full network regardless of difficulty, wasting compute on easy examples and producing overconfident predictions on out-of-distribution (OOD) inputs. This project investigates **Prediction Depth (PD)** — the earliest layer at which a sample's predicted class stabilizes — as a unified signal for early exit and abstention under distribution shift.

We attach lightweight probe heads to a frozen ResNet-18 trained on CIFAR-10 and evaluate stability-based inference policies against confidence baselines (MSP, entropy, margin) across clean data, 19 corruption types (CIFAR-10-C), and OOD data (SVHN).

## Key Results

| Method | Selective Acc. | Coverage | Avg Depth | OOD Abstention |
|--------|---------------|----------|-----------|----------------|
| Full model | 95.2% | 100% | 4.0 | — |
| MSP (τ=0.9) | 97.0% | 95.4% | 4.0 | 44.2% |
| Stability m=2 | 98.4% | 27.0% | 2.5 | 98.7% |
| **Hybrid m=3, τ=0.9** | **98.1%** | **78.4%** | **3.0** | **64.9%** |

**Key findings:**
- PD reliably separates easy from hard examples (97.5% accuracy at PD=0 vs. 61.4% at PD=4)
- Stability-based early exit saves ~40% compute while maintaining competitive accuracy
- Stability abstains on 98.7% of OOD inputs vs. MSP's 44.2% — a better safety net
- 4 probes outperform 8 probes for early exit (8 probes add disagreement noise from weak early layers)
- A hybrid policy combining stability + confidence achieves the best of both worlds

## Project Structure

```
Phase 1/
├── src/
│   ├── model.py                 # ResNet-18 adapted for CIFAR-10
│   ├── probes.py                # Probe head design (4-probe and 8-probe)
│   ├── datasets.py              # CIFAR-10, CIFAR-10-C, SVHN data loaders
│   ├── train.py                 # Backbone training (200 epochs, SGD + cosine LR)
│   ├── train_probes.py          # Probe training (20 epochs, Adam, frozen backbone)
│   ├── prediction_depth.py      # Offline PD computation
│   ├── analyze_pd.py            # PD analysis and visualization
│   ├── inference_policy.py      # Stability-based early exit policy
│   ├── evaluate_policy.py       # Risk-coverage, AURC evaluation
│   ├── final_evaluation.py      # Phase 5: AURC, OOD detection, comprehensive eval
│   ├── hybrid_policy.py         # Hybrid inference (stability + confidence)
│   ├── evaluate_hybrid.py       # Hybrid evaluation functions
│   ├── run_hybrid.py            # Hybrid policy hyperparameter sweep
│   ├── evaluate.py              # General evaluation utilities
│   ├── utils.py                 # Helper functions
│   ├── verify_setup.py          # Phase 1 verification
│   └── verify_phase2.py         # Phase 2 verification
├── configs/
│   ├── phase1.yaml              # Backbone training config
│   ├── phase2.yaml              # Probe training config
│   ├── phase3.yaml              # PD analysis config
│   ├── phase4.yaml              # Inference policy config
│   └── phase5.yaml              # Final evaluation config
├── checkpoints/                 # Trained model weights (not in repo)
│   ├── best_model.pth
│   └── probe_heads.pth
├── results/                     # JSON output files
│   ├── phase3_results.json
│   ├── phase4_results.json
│   ├── phase5_final_results.json
│   └── hybrid_results.json
├── data/                        # Datasets (not in repo)
│   ├── cifar-10-batches-py/
│   ├── CIFAR-10-C/
│   └── SVHN/
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup

### Requirements

- Python 3.13+
- NVIDIA GPU with CUDA support (tested on RTX 6000 Ada)

### Installation

```bash
git clone https://github.com/YOUR_USERNAME/prediction-depth-inference.git
cd prediction-depth-inference
pip install -r requirements.txt
```

### Data

- **CIFAR-10**: Downloads automatically via torchvision
- **CIFAR-10-C**: Download from [Zenodo](https://zenodo.org/record/2535967) and extract to `data/CIFAR-10-C/`
- **SVHN**: Downloads automatically via torchvision

## Running the Pipeline

The project follows a 5-phase pipeline plus the hybrid extension:

```bash
# Phase 1: Train ResNet-18 backbone (95.15% test accuracy)
python src/train.py

# Phase 2: Train probe heads (frozen backbone)
python src/train_probes.py

# Phase 3: Offline PD analysis
python src/analyze_pd.py

# Phase 4: Evaluate inference policies
python src/evaluate_policy.py

# Phase 5: Final evaluation (AURC, OOD detection)
python src/final_evaluation.py

# Hybrid: Stability + confidence sweep
python src/run_hybrid.py
```

## Method

### Prediction Depth

Given a sample *x*, let *ŷ_k* be the predicted class at probe *k* (k = 0, 1, 2, 3, 4). Prediction Depth is defined as:

**PD(x) = min { k : ŷ_k = ŷ_{k+1} = ... = ŷ_4 }**

Low PD (0–1) = easy, prediction stabilizes early → exit early  
High PD (3–4) = hard, prediction keeps changing → continue or abstain

### Stability-Based Early Exit

At inference time, exit at the earliest probe *k* where the last *m* consecutive probes agree:

**ŷ_{k-m+1} = ŷ_{k-m+2} = ... = ŷ_k**

If no agreement is reached, the model abstains.

### Hybrid Policy

Combines stability (for early exit) with MSP confidence (for abstention):
1. Check if last *m* probes agree (stability gate)
2. If stable, check if MSP exceeds threshold τ (confidence gate)
3. Both gates must pass to return a prediction

## Results Summary

### PD vs. Accuracy (Clean CIFAR-10)

| PD | Accuracy | % of Data |
|----|----------|-----------|
| 0  | 97.5%    | 35.0%     |
| 1  | 97.8%    | 23.9%     |
| 2  | 96.2%    | 28.9%     |
| 3  | 81.5%    | 11.7%     |
| 4  | 61.4%    | 0.4%      |

### OOD Detection (CIFAR-10 vs. SVHN)

| Method | AUROC | OOD Abstention |
|--------|-------|----------------|
| Entropy | 92.2% | 55.0% |
| MSP | 91.7% | 44.2% |
| Stability (PD) | 82.0% | **98.7%** |

### Ablation: 4 vs. 8 Probes

| Metric | 4 Probes | 8 Probes |
|--------|----------|----------|
| Stability m=3 AURC | 0.79 | 13.31 |
| Coverage at τ=0.8 | 80% | 26% |
| OOD Stability AUROC | 82.0% | 86.0% |

**Finding:** More probes improve OOD detection (+4 pts) but degrade early exit. Weak early BasicBlocks add disagreement noise. 4 probes is the better design for early exit.

## Hardware

- Training and evaluation: NVIDIA RTX 6000 Ada
- Full pipeline runtime: ~3 hours (training) + ~30 minutes (evaluation)
- Hybrid sweep: ~15 minutes (inference only, no retraining)

## Citation

If you use this code, please cite:

```
@misc{das2026prediction,
  title={Prediction Depth for Reliable and Efficient Inference: 
         Early Exit and Abstention Under Distribution Shift},
  author={Das, Reddhi and Kasim, Labib},
  year={2026},
  institution={North Carolina State University}
}
```

## Acknowledgments

This project was completed for ECE 591-017: Deep Learning Beyond Accuracy (Spring 2026) at NC State University, taught by Prof. Jung-Eun Kim. The prediction depth concept builds on the analytical framework introduced by [Baldock et al. (2021)](https://arxiv.org/abs/2106.09647).
