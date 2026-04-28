"""
analyze_pd.py — Phase 3: Offline Prediction Depth Analysis.

Usage:
    python src/analyze_pd.py --config configs/phase3.yaml

This script:
  1. Loads backbone + trained probes
  2. Computes prediction depth on CIFAR-10 test set
  3. Tests PD vs accuracy (do low-PD examples have higher accuracy?)
  4. Computes PD on CIFAR-10-C (does corruption shift PD deeper?)
  5. Computes PD on SVHN (does OOD data have deepest PD?)
  6. Generates all Phase 3 plots and saves results
"""

import argparse
import os
import json
import sys

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from utils import set_seed, load_config, load_checkpoint, get_device
from datasets import get_cifar10_loaders, get_svhn_loader
from model import build_model
from probes import ProbeNetwork
from prediction_depth import (
    collect_all_predictions,
    compute_all_metrics,
)


# ------------------------------------------------------------------ #
#  Load model with probes
# ------------------------------------------------------------------ #

def load_probe_network(cfg, device):
    """Load backbone + probes from Phase 1 & 2 checkpoints."""
    # Build and load backbone
    backbone = build_model(num_classes=cfg["model"]["num_classes"])
    load_checkpoint(cfg["checkpoint"]["backbone_path"], backbone)
    backbone = backbone.to(device)

    # Create probe network (freezes backbone)
    probe_net = ProbeNetwork(backbone, num_classes=cfg["model"]["num_classes"])
    probe_net = probe_net.to(device)

    # Load trained probe weights
    probe_ckpt = torch.load(
        cfg["checkpoint"]["probe_path"],
        map_location=device,
        weights_only=False,
    )
    probe_net.probes.load_state_dict(probe_ckpt["probe_state_dict"])
    print(f"[phase3] Loaded probe weights from {cfg['checkpoint']['probe_path']}")

    probe_net.eval()
    return probe_net


# ------------------------------------------------------------------ #
#  Plotting functions
# ------------------------------------------------------------------ #

def plot_pd_vs_accuracy(accuracy_by_pd, save_path):
    """Bar chart: accuracy at each PD value. Key Phase 3 result."""
    pd_vals = sorted(accuracy_by_pd.keys())
    accs = [accuracy_by_pd[k]["accuracy"] for k in pd_vals]
    counts = [accuracy_by_pd[k]["count"] for k in pd_vals]
    fracs = [accuracy_by_pd[k]["fraction"] for k in pd_vals]

    fig, ax1 = plt.subplots(figsize=(10, 6))

    # Accuracy bars
    colors = ["#22c55e", "#84cc16", "#eab308", "#f97316", "#ef4444"]
    bars = ax1.bar(pd_vals, accs, color=[colors[v] for v in pd_vals],
                   edgecolor="white", linewidth=1.5, alpha=0.9)

    for bar, acc, count, frac in zip(bars, accs, counts, fracs):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                 f"{acc:.1f}%\n(n={count}, {frac:.1%})",
                 ha="center", va="bottom", fontsize=10, fontweight="bold")

    ax1.set_xlabel("Prediction Depth (PD)", fontsize=12)
    ax1.set_ylabel("Final Classifier Accuracy (%)", fontsize=12)
    ax1.set_title("Accuracy vs Prediction Depth — CIFAR-10 Test Set", fontsize=14)
    ax1.set_xticks(pd_vals)
    ax1.set_xticklabels([f"PD={v}\n({'easiest' if v==0 else 'hardest' if v==4 else ''})"
                         for v in pd_vals])
    ax1.set_ylim(0, 115)
    ax1.grid(axis="y", alpha=0.3)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[phase3] PD vs accuracy plot saved → {save_path}")


def plot_pd_distribution_comparison(pd_clean, pd_corrupted_dict, pd_ood,
                                     save_path):
    """
    Histogram overlay: PD distribution for clean, corrupted (one severity), and OOD.
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    bins = np.arange(-0.5, 5.5, 1)

    # Clean
    ax.hist(pd_clean, bins=bins, density=True, alpha=0.6, label="CIFAR-10 (clean)",
            color="#3b82f6", edgecolor="white")

    # Pick severity 3 (medium) and severity 5 (worst) for comparison
    if 3 in pd_corrupted_dict:
        ax.hist(pd_corrupted_dict[3], bins=bins, density=True, alpha=0.5,
                label="CIFAR-10-C (sev=3)", color="#f97316", edgecolor="white")
    if 5 in pd_corrupted_dict:
        ax.hist(pd_corrupted_dict[5], bins=bins, density=True, alpha=0.5,
                label="CIFAR-10-C (sev=5)", color="#ef4444", edgecolor="white")

    # OOD
    if pd_ood is not None:
        ax.hist(pd_ood, bins=bins, density=True, alpha=0.5, label="SVHN (OOD)",
                color="#8b5cf6", edgecolor="white")

    ax.set_xlabel("Prediction Depth (PD)", fontsize=12)
    ax.set_ylabel("Density", fontsize=12)
    ax.set_title("PD Distribution: Clean vs Corrupted vs OOD", fontsize=14)
    ax.set_xticks(range(5))
    ax.legend(fontsize=11)
    ax.grid(axis="y", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[phase3] PD distribution comparison saved → {save_path}")


def plot_severity_sweep(severity_results, save_path):
    """
    Line plots: mean PD, mean flips, and accuracy vs corruption severity.
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    severities = sorted(severity_results.keys())

    # Aggregate across corruptions for each severity
    mean_pds = []
    mean_flips_list = []
    mean_accs = []

    for sev in severities:
        pds = [v["mean_pd"] for v in severity_results[sev].values()]
        flips = [v["mean_flips"] for v in severity_results[sev].values()]
        accs = [v["overall_accuracy"] for v in severity_results[sev].values()]
        mean_pds.append(np.mean(pds))
        mean_flips_list.append(np.mean(flips))
        mean_accs.append(np.mean(accs))

    # Mean PD vs severity
    axes[0].plot(severities, mean_pds, "o-", color="#ef4444", linewidth=2, markersize=8)
    axes[0].set_xlabel("Corruption Severity")
    axes[0].set_ylabel("Mean Prediction Depth")
    axes[0].set_title("Mean PD vs Corruption Severity")
    axes[0].grid(True, alpha=0.3)

    # Mean flips vs severity
    axes[1].plot(severities, mean_flips_list, "s-", color="#f97316", linewidth=2, markersize=8)
    axes[1].set_xlabel("Corruption Severity")
    axes[1].set_ylabel("Mean Prediction Flips")
    axes[1].set_title("Mean Flips vs Corruption Severity")
    axes[1].grid(True, alpha=0.3)

    # Accuracy vs severity
    axes[2].plot(severities, mean_accs, "^-", color="#3b82f6", linewidth=2, markersize=8)
    axes[2].set_xlabel("Corruption Severity")
    axes[2].set_ylabel("Accuracy (%)")
    axes[2].set_title("Accuracy vs Corruption Severity")
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[phase3] Severity sweep plot saved → {save_path}")


def plot_flips_distribution(flips_clean, flips_corrupted, flips_ood, save_path):
    """
    Histogram: number of prediction flips for clean, corrupted, and OOD.
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    bins = np.arange(-0.5, 5.5, 1)

    ax.hist(flips_clean, bins=bins, density=True, alpha=0.6,
            label="CIFAR-10 (clean)", color="#3b82f6", edgecolor="white")
    if flips_corrupted is not None:
        ax.hist(flips_corrupted, bins=bins, density=True, alpha=0.5,
                label="CIFAR-10-C (sev=5)", color="#ef4444", edgecolor="white")
    if flips_ood is not None:
        ax.hist(flips_ood, bins=bins, density=True, alpha=0.5,
                label="SVHN (OOD)", color="#8b5cf6", edgecolor="white")

    ax.set_xlabel("Number of Prediction Flips", fontsize=12)
    ax.set_ylabel("Density", fontsize=12)
    ax.set_title("Prediction Stability: Flips Across Probes", fontsize=14)
    ax.set_xticks(range(5))
    ax.legend(fontsize=11)
    ax.grid(axis="y", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[phase3] Flips distribution saved → {save_path}")


def plot_per_corruption_pd(severity_results, save_path):
    """
    Heatmap: mean PD for each corruption type × severity level.
    """
    # Get corruption names from severity 1
    first_sev = min(severity_results.keys())
    corruptions = sorted(severity_results[first_sev].keys())
    severities = sorted(severity_results.keys())

    # Build matrix [num_corruptions × num_severities]
    matrix = np.zeros((len(corruptions), len(severities)))
    for j, sev in enumerate(severities):
        for i, corr in enumerate(corruptions):
            if corr in severity_results[sev]:
                matrix[i, j] = severity_results[sev][corr]["mean_pd"]

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(matrix, cmap="YlOrRd", aspect="auto")
    ax.figure.colorbar(im, ax=ax, label="Mean Prediction Depth")

    ax.set_xticks(range(len(severities)))
    ax.set_xticklabels(severities)
    ax.set_yticks(range(len(corruptions)))
    ax.set_yticklabels(corruptions)
    ax.set_xlabel("Corruption Severity", fontsize=12)
    ax.set_ylabel("Corruption Type", fontsize=12)
    ax.set_title("Mean Prediction Depth by Corruption", fontsize=14)

    # Add text
    for i in range(len(corruptions)):
        for j in range(len(severities)):
            ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center",
                    fontsize=9, color="black" if matrix[i, j] < matrix.max() * 0.7 else "white")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[phase3] Per-corruption PD heatmap saved → {save_path}")


# ------------------------------------------------------------------ #
#  Main analysis
# ------------------------------------------------------------------ #

def main():
    parser = argparse.ArgumentParser(description="Phase 3: Prediction Depth Analysis")
    parser.add_argument("--config", type=str, default="configs/phase3.yaml")
    parser.add_argument("--skip-cifar10c", action="store_true",
                        help="Skip CIFAR-10-C analysis (if not downloaded yet)")
    parser.add_argument("--skip-svhn", action="store_true",
                        help="Skip SVHN analysis")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    device = get_device()

    results_dir = cfg["logging"]["log_dir"]
    os.makedirs(results_dir, exist_ok=True)

    # --- Load model ---
    probe_net = load_probe_network(cfg, device)

    dcfg = cfg["data"]
    p3cfg = cfg["phase3"]

    # ============================================================
    #  1. CIFAR-10 clean test set
    # ============================================================
    print(f"\n{'='*60}")
    print("  1. Analyzing CIFAR-10 (clean test set)")
    print(f"{'='*60}\n")

    _, _, test_loader = get_cifar10_loaders(
        data_dir=dcfg["data_dir"],
        batch_size=dcfg["batch_size"],
        val_split=dcfg["val_split"],
        num_workers=dcfg["num_workers"],
        pin_memory=dcfg["pin_memory"],
        mean=tuple(dcfg["mean"]),
        std=tuple(dcfg["std"]),
        seed=cfg["seed"],
    )

    preds_clean, logits_clean, labels_clean, confs_clean = \
        collect_all_predictions(probe_net, test_loader, device)

    metrics_clean = compute_all_metrics(preds_clean, labels_clean, confs_clean)
    overall_acc_clean = 100.0 * metrics_clean["final_correct"].mean()

    print(f"  Overall accuracy: {overall_acc_clean:.2f}%")
    print(f"  Mean PD: {metrics_clean['mean_pd']}")
    print(f"  Mean flips: {metrics_clean['mean_flips']}")
    print(f"\n  Accuracy by Prediction Depth:")
    for pd_val in sorted(metrics_clean["accuracy_by_pd"].keys()):
        info = metrics_clean["accuracy_by_pd"][pd_val]
        print(f"    PD={pd_val}: {info['accuracy']:.1f}%  "
              f"(n={info['count']}, {info['fraction']:.1%} of data)")

    # Plot PD vs accuracy
    plot_pd_vs_accuracy(
        metrics_clean["accuracy_by_pd"],
        save_path=os.path.join(results_dir, "pd_vs_accuracy.png"),
    )

    # ============================================================
    #  2. CIFAR-10-C (corruption sweep)
    # ============================================================
    severity_results = {}  # {severity: {corruption: metrics_summary}}
    pd_by_severity = {}    # {severity: concatenated PD array}
    flips_sev5 = None

    if not args.skip_cifar10c:
        # Check if CIFAR-10-C exists
        c10c_dir = os.path.join(dcfg["data_dir"], "CIFAR-10-C")
        if not os.path.exists(c10c_dir):
            print(f"\n  ⚠ CIFAR-10-C not found at {c10c_dir}")
            print("    Download from: https://zenodo.org/record/2535967")
            print("    Skipping CIFAR-10-C analysis.\n")
            args.skip_cifar10c = True
        else:
            from datasets import get_cifar10c_loader

            print(f"\n{'='*60}")
            print("  2. Analyzing CIFAR-10-C (corruption sweep)")
            print(f"{'='*60}\n")

            for sev in p3cfg["severities"]:
                severity_results[sev] = {}
                all_pd_this_sev = []

                for corr in p3cfg["corruptions"]:
                    loader = get_cifar10c_loader(
                        data_dir=dcfg["data_dir"],
                        corruption=corr,
                        severity=sev,
                        batch_size=dcfg["batch_size"],
                        num_workers=dcfg["num_workers"],
                        pin_memory=dcfg["pin_memory"],
                        mean=tuple(dcfg["mean"]),
                        std=tuple(dcfg["std"]),
                    )

                    preds_c, _, labels_c, confs_c = \
                        collect_all_predictions(probe_net, loader, device)
                    metrics_c = compute_all_metrics(preds_c, labels_c, confs_c)
                    acc_c = 100.0 * metrics_c["final_correct"].mean()

                    severity_results[sev][corr] = {
                        "mean_pd": metrics_c["mean_pd"],
                        "mean_flips": metrics_c["mean_flips"],
                        "overall_accuracy": round(float(acc_c), 2),
                        "accuracy_by_pd": metrics_c["accuracy_by_pd"],
                    }
                    all_pd_this_sev.append(metrics_c["pd_values"])

                    # Save flips for severity 5 (for plotting)
                    if sev == 5 and flips_sev5 is None:
                        flips_sev5 = metrics_c["num_flips"]
                    elif sev == 5:
                        flips_sev5 = np.concatenate([flips_sev5, metrics_c["num_flips"]])

                pd_by_severity[sev] = np.concatenate(all_pd_this_sev)

                # Print summary for this severity
                avg_pd = np.mean([v["mean_pd"] for v in severity_results[sev].values()])
                avg_acc = np.mean([v["overall_accuracy"] for v in severity_results[sev].values()])
                print(f"  Severity {sev}:  mean_PD={avg_pd:.3f}  accuracy={avg_acc:.1f}%")

            # Plots
            plot_severity_sweep(
                severity_results,
                save_path=os.path.join(results_dir, "severity_sweep.png"),
            )
            plot_per_corruption_pd(
                severity_results,
                save_path=os.path.join(results_dir, "corruption_pd_heatmap.png"),
            )

    # ============================================================
    #  3. SVHN (OOD)
    # ============================================================
    metrics_ood = None
    pd_ood = None
    flips_ood = None

    if not args.skip_svhn:
        print(f"\n{'='*60}")
        print("  3. Analyzing SVHN (OOD)")
        print(f"{'='*60}\n")

        try:
            svhn_loader = get_svhn_loader(
                data_dir=dcfg["data_dir"],
                batch_size=dcfg["batch_size"],
                num_workers=dcfg["num_workers"],
                pin_memory=dcfg["pin_memory"],
                mean=tuple(dcfg["mean"]),
                std=tuple(dcfg["std"]),
            )

            preds_ood, _, labels_ood, confs_ood = \
                collect_all_predictions(probe_net, svhn_loader, device)
            metrics_ood = compute_all_metrics(preds_ood, labels_ood, confs_ood)
            pd_ood = metrics_ood["pd_values"]
            flips_ood = metrics_ood["num_flips"]

            print(f"  SVHN mean PD: {metrics_ood['mean_pd']}")
            print(f"  SVHN mean flips: {metrics_ood['mean_flips']}")
            print(f"\n  PD distribution (SVHN):")
            for pd_val in sorted(metrics_ood["accuracy_by_pd"].keys()):
                info = metrics_ood["accuracy_by_pd"][pd_val]
                print(f"    PD={pd_val}: n={info['count']} ({info['fraction']:.1%})")

        except Exception as e:
            print(f"  ⚠ SVHN download/loading failed: {e}")
            print("    Skipping SVHN analysis.")
            args.skip_svhn = True

    # ============================================================
    #  4. Comparison plots
    # ============================================================
    print(f"\n{'='*60}")
    print("  4. Generating comparison plots")
    print(f"{'='*60}\n")

    # PD distribution: clean vs corrupted vs OOD
    plot_pd_distribution_comparison(
        pd_clean=metrics_clean["pd_values"],
        pd_corrupted_dict=pd_by_severity if not args.skip_cifar10c else {},
        pd_ood=pd_ood,
        save_path=os.path.join(results_dir, "pd_distribution_comparison.png"),
    )

    # Flips distribution
    plot_flips_distribution(
        flips_clean=metrics_clean["num_flips"],
        flips_corrupted=flips_sev5 if not args.skip_cifar10c else None,
        flips_ood=flips_ood,
        save_path=os.path.join(results_dir, "flips_distribution.png"),
    )

    # ============================================================
    #  5. Save all results
    # ============================================================
    print(f"\n{'='*60}")
    print("  5. Saving results")
    print(f"{'='*60}\n")

    # Summary JSON
    summary = {
        "cifar10_clean": {
            "overall_accuracy": round(float(overall_acc_clean), 2),
            "mean_pd": metrics_clean["mean_pd"],
            "mean_flips": metrics_clean["mean_flips"],
            "accuracy_by_pd": {str(k): v for k, v in metrics_clean["accuracy_by_pd"].items()},
        },
    }

    if not args.skip_cifar10c:
        # Convert severity results for JSON
        summary["cifar10c_severity_sweep"] = {}
        for sev in sorted(severity_results.keys()):
            summary["cifar10c_severity_sweep"][str(sev)] = {}
            for corr, vals in severity_results[sev].items():
                summary["cifar10c_severity_sweep"][str(sev)][corr] = {
                    "mean_pd": vals["mean_pd"],
                    "mean_flips": vals["mean_flips"],
                    "overall_accuracy": vals["overall_accuracy"],
                }

    if metrics_ood is not None:
        summary["svhn_ood"] = {
            "mean_pd": metrics_ood["mean_pd"],
            "mean_flips": metrics_ood["mean_flips"],
            "pd_distribution": {
                str(k): v for k, v in metrics_ood["accuracy_by_pd"].items()
            },
        }

    results_path = os.path.join(results_dir, "phase3_results.json")
    with open(results_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"  Results saved → {results_path}")

    # Save raw PD arrays for later phases
    np.savez(
        os.path.join(results_dir, "phase3_pd_arrays.npz"),
        pd_clean=metrics_clean["pd_values"],
        flips_clean=metrics_clean["num_flips"],
        preds_clean=preds_clean,
        labels_clean=labels_clean,
        confs_clean=confs_clean,
    )
    print(f"  Raw arrays saved → {os.path.join(results_dir, 'phase3_pd_arrays.npz')}")

    # ============================================================
    #  Summary
    # ============================================================
    print(f"\n{'='*60}")
    print("  PHASE 3 SUMMARY")
    print(f"{'='*60}")
    print(f"\n  CIFAR-10 (clean):")
    print(f"    Mean PD = {metrics_clean['mean_pd']}")
    print(f"    Mean flips = {metrics_clean['mean_flips']}")

    if not args.skip_cifar10c:
        sev1_pd = np.mean([v["mean_pd"] for v in severity_results[1].values()])
        sev5_pd = np.mean([v["mean_pd"] for v in severity_results[5].values()])
        print(f"\n  CIFAR-10-C:")
        print(f"    Mean PD at severity 1 = {sev1_pd:.4f}")
        print(f"    Mean PD at severity 5 = {sev5_pd:.4f}")
        if sev5_pd > sev1_pd:
            print(f"    ✓ PD increases with corruption severity (expected)")
        else:
            print(f"    ⚠ PD does NOT increase with severity")

    if metrics_ood is not None:
        print(f"\n  SVHN (OOD):")
        print(f"    Mean PD = {metrics_ood['mean_pd']}")
        print(f"    Mean flips = {metrics_ood['mean_flips']}")
        if metrics_ood["mean_pd"] > metrics_clean["mean_pd"]:
            print(f"    ✓ OOD has higher PD than clean data (expected)")
        else:
            print(f"    ⚠ OOD does NOT have higher PD than clean data")

    print(f"\n  All Phase 3 outputs saved to {results_dir}/")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
