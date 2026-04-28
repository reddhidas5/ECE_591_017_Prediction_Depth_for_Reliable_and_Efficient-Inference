"""
evaluate_policy.py — Phase 4: Inference-Time Policy Evaluation.

Usage:
    python src/evaluate_policy.py --config configs/phase4.yaml

This script:
  1. Collects logits from all 5 depth points on CIFAR-10, CIFAR-10-C, SVHN
  2. Applies stability-based early exit policy (our method)
  3. Applies confidence-only baselines (MSP, entropy, margin)
  4. Applies confidence-based early exit (ablation)
  5. Generates risk-coverage curves, exit-depth histograms, comparison plots
  6. Evaluates all methods under corruption shift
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
from prediction_depth import collect_all_predictions
from inference_policy import (
    stability_early_exit,
    msp_baseline,
    entropy_baseline,
    margin_baseline,
    confidence_early_exit,
    compute_selective_metrics,
    compute_risk_coverage_curve,
    compute_aurc,
)


# ------------------------------------------------------------------ #
#  Load model
# ------------------------------------------------------------------ #

def load_probe_network(cfg, device):
    """Load backbone + probes from Phase 1 & 2 checkpoints."""
    backbone = build_model(num_classes=cfg["model"]["num_classes"])
    load_checkpoint(cfg["checkpoint"]["backbone_path"], backbone)
    backbone = backbone.to(device)

    probe_net = ProbeNetwork(backbone, num_classes=cfg["model"]["num_classes"])
    probe_net = probe_net.to(device)

    probe_ckpt = torch.load(
        cfg["checkpoint"]["probe_path"], map_location=device, weights_only=False
    )
    probe_net.probes.load_state_dict(probe_ckpt["probe_state_dict"])
    probe_net.eval()
    return probe_net


# ------------------------------------------------------------------ #
#  Plotting
# ------------------------------------------------------------------ #

def plot_risk_coverage(results_dict, title, save_path):
    """
    Risk-coverage curves for multiple methods.
    results_dict: {method_name: list_of_metric_dicts}
    """
    fig, ax = plt.subplots(figsize=(10, 7))

    colors = {
        "Stability m=2": "#ef4444",
        "Stability m=3": "#dc2626",
        "Stability m=2 + conf": "#f97316",
        "Stability m=3 + conf": "#ea580c",
        "MSP baseline": "#3b82f6",
        "Entropy baseline": "#8b5cf6",
        "Margin baseline": "#06b6d4",
        "Conf early exit": "#84cc16",
    }
    markers = {
        "Stability m=2": "o",
        "Stability m=3": "s",
        "Stability m=2 + conf": "o",
        "Stability m=3 + conf": "s",
        "MSP baseline": "^",
        "Entropy baseline": "D",
        "Margin baseline": "v",
        "Conf early exit": "P",
    }

    for method_name, points in results_dict.items():
        coverages = [p["coverage"] for p in points if p["coverage"] > 0]
        risks = [p["selective_risk"] for p in points if p["coverage"] > 0]

        # Sort by coverage
        sorted_pairs = sorted(zip(coverages, risks))
        coverages = [p[0] for p in sorted_pairs]
        risks = [p[1] for p in sorted_pairs]

        color = colors.get(method_name, "#666666")
        marker = markers.get(method_name, "o")
        ax.plot(coverages, risks, f"-{marker}", label=method_name,
                color=color, linewidth=2, markersize=6, alpha=0.8)

    ax.set_xlabel("Coverage (fraction predicted)", fontsize=12)
    ax.set_ylabel("Selective Risk (error rate on predicted) %", fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend(fontsize=10, loc="upper left")
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 1.05)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[phase4] Risk-coverage plot saved → {save_path}")


def plot_exit_depth_histograms(depth_data_dict, title, save_path):
    """
    Side-by-side exit depth histograms for different methods/datasets.
    depth_data_dict: {label: exit_depths_array}
    """
    n = len(depth_data_dict)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 5), sharey=True)
    if n == 1:
        axes = [axes]

    for ax, (label, depths) in zip(axes, depth_data_dict.items()):
        counts = [np.sum(depths == d) for d in range(5)]
        colors = ["#22c55e", "#84cc16", "#eab308", "#f97316", "#ef4444"]
        ax.bar(range(5), counts, color=colors, edgecolor="white", linewidth=1.5)

        for d, c in enumerate(counts):
            if c > 0:
                ax.text(d, c + max(counts) * 0.02, str(c),
                        ha="center", fontsize=9, fontweight="bold")

        ax.set_xlabel("Exit Depth")
        ax.set_title(label)
        ax.set_xticks(range(5))
        ax.set_xticklabels(["P1", "P2", "P3", "P4", "Final"])
        ax.grid(axis="y", alpha=0.3)

    axes[0].set_ylabel("Number of Examples")
    fig.suptitle(title, fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[phase4] Exit depth histograms saved → {save_path}")


def plot_accuracy_vs_compute(results_list, save_path):
    """
    Scatter: selective accuracy vs average exit depth for different methods.
    results_list: list of (method_name, metrics_dict)
    """
    fig, ax = plt.subplots(figsize=(10, 7))

    colors_map = {
        "Stability": "#ef4444",
        "MSP": "#3b82f6",
        "Entropy": "#8b5cf6",
        "Margin": "#06b6d4",
        "Conf exit": "#84cc16",
        "Full model": "#1e1e1e",
    }

    for method_name, metrics in results_list:
        # Determine color
        color = "#666666"
        for key, c in colors_map.items():
            if key in method_name:
                color = c
                break

        if metrics["coverage"] > 0:
            ax.scatter(
                metrics["avg_exit_depth"],
                metrics["selective_accuracy"],
                s=100 * metrics["coverage"],  # size = coverage
                color=color,
                alpha=0.7,
                edgecolors="white",
                linewidth=1,
            )
            ax.annotate(
                f"{method_name}\ncov={metrics['coverage']:.0%}",
                (metrics["avg_exit_depth"], metrics["selective_accuracy"]),
                fontsize=7, ha="center", va="bottom",
            )

    ax.set_xlabel("Average Exit Depth (compute proxy)", fontsize=12)
    ax.set_ylabel("Selective Accuracy (%)", fontsize=12)
    ax.set_title("Accuracy vs Compute Tradeoff", fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[phase4] Accuracy vs compute plot saved → {save_path}")


def plot_shift_comparison(shift_results, save_path):
    """
    Bar chart comparing methods across clean, corrupted, and OOD.
    shift_results: {dataset_label: {method: metrics}}
    """
    datasets = list(shift_results.keys())
    methods = list(shift_results[datasets[0]].keys())

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    x = np.arange(len(datasets))
    width = 0.8 / len(methods)

    colors = ["#ef4444", "#f97316", "#3b82f6", "#8b5cf6", "#06b6d4", "#84cc16"]

    # Selective accuracy
    for i, method in enumerate(methods):
        vals = [shift_results[d][method]["selective_accuracy"] for d in datasets]
        axes[0].bar(x + i * width, vals, width, label=method,
                    color=colors[i % len(colors)], alpha=0.8)
    axes[0].set_ylabel("Selective Accuracy (%)")
    axes[0].set_title("Selective Accuracy Under Shift")
    axes[0].set_xticks(x + width * len(methods) / 2)
    axes[0].set_xticklabels(datasets, rotation=15, ha="right")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)

    # Coverage
    for i, method in enumerate(methods):
        vals = [shift_results[d][method]["coverage"] for d in datasets]
        axes[1].bar(x + i * width, vals, width, label=method,
                    color=colors[i % len(colors)], alpha=0.8)
    axes[1].set_ylabel("Coverage")
    axes[1].set_title("Coverage Under Shift")
    axes[1].set_xticks(x + width * len(methods) / 2)
    axes[1].set_xticklabels(datasets, rotation=15, ha="right")
    axes[1].grid(axis="y", alpha=0.3)

    # Average exit depth
    for i, method in enumerate(methods):
        vals = [shift_results[d][method]["avg_exit_depth"] for d in datasets]
        axes[2].bar(x + i * width, vals, width, label=method,
                    color=colors[i % len(colors)], alpha=0.8)
    axes[2].set_ylabel("Avg Exit Depth")
    axes[2].set_title("Compute Usage Under Shift")
    axes[2].set_xticks(x + width * len(methods) / 2)
    axes[2].set_xticklabels(datasets, rotation=15, ha="right")
    axes[2].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[phase4] Shift comparison plot saved → {save_path}")


# ------------------------------------------------------------------ #
#  Helper: run all methods on one dataset
# ------------------------------------------------------------------ #

def evaluate_all_methods(all_logits, labels, m_values, tau_val=0.8):
    """
    Run all methods at a single operating point and return metrics.
    Used for cross-dataset comparison.
    """
    results = {}

    # Stability-based (our method)
    for m in m_values:
        preds, depths, confs = stability_early_exit(all_logits, m=m, tau=tau_val)
        metrics = compute_selective_metrics(preds, depths, labels)
        results[f"Stability m={m}"] = metrics

    # MSP baseline
    preds, depths, confs = msp_baseline(all_logits, tau=tau_val)
    results["MSP baseline"] = compute_selective_metrics(preds, depths, labels)

    # Entropy baseline (calibrate threshold roughly)
    preds, depths, confs = entropy_baseline(all_logits, threshold=0.5)
    results["Entropy baseline"] = compute_selective_metrics(preds, depths, labels)

    # Confidence early exit (ablation)
    preds, depths, confs = confidence_early_exit(all_logits, tau=tau_val)
    results["Conf early exit"] = compute_selective_metrics(preds, depths, labels)

    return results


# ------------------------------------------------------------------ #
#  Main
# ------------------------------------------------------------------ #

def main():
    parser = argparse.ArgumentParser(description="Phase 4: Policy Evaluation")
    parser.add_argument("--config", type=str, default="configs/phase4.yaml")
    parser.add_argument("--skip-cifar10c", action="store_true")
    parser.add_argument("--skip-svhn", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    device = get_device()

    results_dir = cfg["logging"]["log_dir"]
    os.makedirs(results_dir, exist_ok=True)

    # --- Load model ---
    probe_net = load_probe_network(cfg, device)

    dcfg = cfg["data"]
    pcfg = cfg["policy"]
    p4cfg = cfg["phase4"]

    # ============================================================
    #  1. Collect logits on CIFAR-10 test set
    # ============================================================
    print(f"\n{'='*60}")
    print("  1. Collecting predictions on CIFAR-10 test set")
    print(f"{'='*60}\n")

    _, _, test_loader = get_cifar10_loaders(
        data_dir=dcfg["data_dir"], batch_size=dcfg["batch_size"],
        val_split=dcfg["val_split"], num_workers=dcfg["num_workers"],
        pin_memory=dcfg["pin_memory"], mean=tuple(dcfg["mean"]),
        std=tuple(dcfg["std"]), seed=cfg["seed"],
    )

    _, logits_clean, labels_clean, _ = collect_all_predictions(
        probe_net, test_loader, device
    )

    # ============================================================
    #  2. Risk-coverage curves on clean CIFAR-10
    # ============================================================
    print(f"\n{'='*60}")
    print("  2. Computing risk-coverage curves (CIFAR-10 clean)")
    print(f"{'='*60}\n")

    rc_results = {}

    # Stability-based with different m and tau sweeps
    for m in pcfg["m_values"]:
        points = []
        # Stability only (tau=0 means no confidence gating)
        preds, depths, confs = stability_early_exit(logits_clean, m=m, tau=0.0)
        metrics = compute_selective_metrics(preds, depths, labels_clean)
        points.append(metrics)
        # With confidence gating
        for tau in pcfg["tau_values"]:
            preds, depths, confs = stability_early_exit(logits_clean, m=m, tau=tau)
            metrics = compute_selective_metrics(preds, depths, labels_clean)
            metrics["threshold"] = tau
            points.append(metrics)
        rc_results[f"Stability m={m}"] = points

    # MSP baseline (sweep tau)
    msp_points = []
    for tau in pcfg["baseline_tau_values"]:
        preds, depths, confs = msp_baseline(logits_clean, tau=tau)
        metrics = compute_selective_metrics(preds, depths, labels_clean)
        metrics["threshold"] = tau
        msp_points.append(metrics)
    # Add full coverage point (tau=0)
    preds, depths, confs = msp_baseline(logits_clean, tau=0.0)
    metrics = compute_selective_metrics(preds, depths, labels_clean)
    msp_points.append(metrics)
    rc_results["MSP baseline"] = msp_points

    # Entropy baseline (sweep thresholds)
    entropy_thresholds = [0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.5]
    ent_points = []
    for t in entropy_thresholds:
        preds, depths, confs = entropy_baseline(logits_clean, threshold=t)
        metrics = compute_selective_metrics(preds, depths, labels_clean)
        metrics["threshold"] = t
        ent_points.append(metrics)
    rc_results["Entropy baseline"] = ent_points

    # Margin baseline (sweep thresholds)
    margin_thresholds = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    mar_points = []
    for t in margin_thresholds:
        preds, depths, confs = margin_baseline(logits_clean, threshold=t)
        metrics = compute_selective_metrics(preds, depths, labels_clean)
        metrics["threshold"] = t
        mar_points.append(metrics)
    rc_results["Margin baseline"] = mar_points

    # Confidence early exit (sweep tau)
    conf_exit_points = []
    for tau in pcfg["tau_values"]:
        preds, depths, confs = confidence_early_exit(logits_clean, tau=tau)
        metrics = compute_selective_metrics(preds, depths, labels_clean)
        metrics["threshold"] = tau
        conf_exit_points.append(metrics)
    rc_results["Conf early exit"] = conf_exit_points

    # Compute AURC for each
    print("  AURC values (lower = better):")
    aurc_results = {}
    for name, points in rc_results.items():
        aurc = compute_aurc(points)
        aurc_results[name] = aurc
        print(f"    {name}: AURC = {aurc}")

    # Plot risk-coverage
    plot_risk_coverage(
        rc_results,
        "Risk-Coverage Curves — CIFAR-10 Clean",
        save_path=os.path.join(results_dir, "risk_coverage_clean.png"),
    )

    # ============================================================
    #  3. Exit depth histograms
    # ============================================================
    print(f"\n{'='*60}")
    print("  3. Exit depth analysis")
    print(f"{'='*60}\n")

    # Get exit depths for our best method at a reasonable operating point
    depth_data = {}
    for m in pcfg["m_values"]:
        preds, depths, confs = stability_early_exit(logits_clean, m=m, tau=0.8)
        metrics = compute_selective_metrics(preds, depths, labels_clean)
        depth_data[f"Stability m={m}\n(tau=0.8, cov={metrics['coverage']:.0%})"] = depths
        print(f"  Stability m={m}, tau=0.8: "
              f"acc={metrics['selective_accuracy']:.1f}%, "
              f"cov={metrics['coverage']:.0%}, "
              f"avg_depth={metrics['avg_exit_depth']:.2f}")

    # Also get confidence early exit for comparison
    preds, depths, confs = confidence_early_exit(logits_clean, tau=0.8)
    metrics = compute_selective_metrics(preds, depths, labels_clean)
    depth_data[f"Conf early exit\n(tau=0.8, cov={metrics['coverage']:.0%})"] = depths

    plot_exit_depth_histograms(
        depth_data,
        "Exit Depth Distribution — CIFAR-10 Clean",
        save_path=os.path.join(results_dir, "exit_depth_histograms.png"),
    )

    # ============================================================
    #  4. Accuracy vs compute tradeoff
    # ============================================================
    print(f"\n{'='*60}")
    print("  4. Accuracy vs compute tradeoff")
    print(f"{'='*60}\n")

    scatter_data = []

    # Full model (no selective prediction)
    preds_full, depths_full, _ = msp_baseline(logits_clean, tau=0.0)
    metrics_full = compute_selective_metrics(preds_full, depths_full, labels_clean)
    scatter_data.append(("Full model (no abstain)", metrics_full))

    # Stability at various tau
    for m in pcfg["m_values"]:
        for tau in [0.0, 0.7, 0.8, 0.9, 0.95]:
            preds, depths, _ = stability_early_exit(logits_clean, m=m, tau=tau)
            metrics = compute_selective_metrics(preds, depths, labels_clean)
            scatter_data.append((f"Stability m={m} tau={tau}", metrics))

    # MSP at various tau
    for tau in [0.7, 0.8, 0.9, 0.95]:
        preds, depths, _ = msp_baseline(logits_clean, tau=tau)
        metrics = compute_selective_metrics(preds, depths, labels_clean)
        scatter_data.append((f"MSP tau={tau}", metrics))

    # Confidence early exit
    for tau in [0.7, 0.8, 0.9, 0.95]:
        preds, depths, _ = confidence_early_exit(logits_clean, tau=tau)
        metrics = compute_selective_metrics(preds, depths, labels_clean)
        scatter_data.append((f"Conf exit tau={tau}", metrics))

    plot_accuracy_vs_compute(
        scatter_data,
        save_path=os.path.join(results_dir, "accuracy_vs_compute.png"),
    )

    # ============================================================
    #  5. Evaluation under distribution shift
    # ============================================================
    print(f"\n{'='*60}")
    print("  5. Evaluation under distribution shift")
    print(f"{'='*60}\n")

    shift_results = {}

    # Clean CIFAR-10
    shift_results["CIFAR-10\n(clean)"] = evaluate_all_methods(
        logits_clean, labels_clean, pcfg["m_values"], tau_val=0.8
    )

    # CIFAR-10-C
    if not args.skip_cifar10c:
        c10c_dir = os.path.join(dcfg["data_dir"], "CIFAR-10-C")
        if os.path.exists(c10c_dir):
            from datasets import get_cifar10c_loader

            for sev in p4cfg["severities"]:
                all_logits_sev = []
                all_labels_sev = []

                for corr in p4cfg["corruptions"]:
                    loader = get_cifar10c_loader(
                        data_dir=dcfg["data_dir"], corruption=corr, severity=sev,
                        batch_size=dcfg["batch_size"],
                        num_workers=dcfg["num_workers"],
                        pin_memory=dcfg["pin_memory"],
                        mean=tuple(dcfg["mean"]), std=tuple(dcfg["std"]),
                    )
                    _, logits_c, labels_c, _ = collect_all_predictions(
                        probe_net, loader, device
                    )
                    all_logits_sev.append(logits_c)
                    all_labels_sev.append(labels_c)

                logits_sev = np.concatenate(all_logits_sev, axis=0)
                labels_sev = np.concatenate(all_labels_sev, axis=0)

                shift_results[f"CIFAR-10-C\n(sev={sev})"] = evaluate_all_methods(
                    logits_sev, labels_sev, pcfg["m_values"], tau_val=0.8
                )
                print(f"  Evaluated severity {sev}")

            # Risk-coverage on corrupted data (severity 5)
            rc_corrupted = {}
            for m in pcfg["m_values"]:
                points = []
                for tau in [0.0] + pcfg["tau_values"]:
                    preds, depths, _ = stability_early_exit(logits_sev, m=m, tau=tau)
                    metrics = compute_selective_metrics(preds, depths, labels_sev)
                    points.append(metrics)
                rc_corrupted[f"Stability m={m}"] = points

            msp_pts = []
            for tau in [0.0] + pcfg["baseline_tau_values"]:
                preds, depths, _ = msp_baseline(logits_sev, tau=tau)
                metrics = compute_selective_metrics(preds, depths, labels_sev)
                msp_pts.append(metrics)
            rc_corrupted["MSP baseline"] = msp_pts

            plot_risk_coverage(
                rc_corrupted,
                "Risk-Coverage Curves — CIFAR-10-C (Severity 5)",
                save_path=os.path.join(results_dir, "risk_coverage_corrupted.png"),
            )
        else:
            print("  ⚠ CIFAR-10-C not found, skipping.")

    # SVHN (OOD)
    if not args.skip_svhn:
        try:
            svhn_loader = get_svhn_loader(
                data_dir=dcfg["data_dir"], batch_size=dcfg["batch_size"],
                num_workers=dcfg["num_workers"], pin_memory=dcfg["pin_memory"],
                mean=tuple(dcfg["mean"]), std=tuple(dcfg["std"]),
            )
            _, logits_ood, labels_ood, _ = collect_all_predictions(
                probe_net, svhn_loader, device
            )
            shift_results["SVHN\n(OOD)"] = evaluate_all_methods(
                logits_ood, labels_ood, pcfg["m_values"], tau_val=0.8
            )
            print("  Evaluated SVHN")

            # OOD detection: what fraction of SVHN gets abstained?
            print("\n  OOD Abstention Rates (higher = better OOD detection):")
            for method, metrics in shift_results["SVHN\n(OOD)"].items():
                print(f"    {method}: abstention={metrics['abstention_rate']:.1%}")

        except Exception as e:
            print(f"  ⚠ SVHN failed: {e}")

    # Cross-dataset comparison plot
    if len(shift_results) > 1:
        plot_shift_comparison(
            shift_results,
            save_path=os.path.join(results_dir, "shift_comparison.png"),
        )

    # ============================================================
    #  6. Save all results
    # ============================================================
    print(f"\n{'='*60}")
    print("  6. Saving results")
    print(f"{'='*60}\n")

    # Convert all results to JSON-serializable format
    all_results = {
        "aurc_clean": aurc_results,
        "risk_coverage_clean": {
            name: [
                {k: v for k, v in p.items() if k != "depth_histogram"}
                for p in points
            ]
            for name, points in rc_results.items()
        },
        "shift_comparison": {
            dataset: {
                method: {k: v for k, v in m.items() if k != "depth_histogram"}
                for method, m in methods.items()
            }
            for dataset, methods in shift_results.items()
        },
    }

    results_path = os.path.join(results_dir, "phase4_results.json")
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"  Results saved → {results_path}")

    # ============================================================
    #  Summary
    # ============================================================
    print(f"\n{'='*60}")
    print("  PHASE 4 SUMMARY")
    print(f"{'='*60}")

    print("\n  AURC on clean CIFAR-10 (lower = better):")
    for name, aurc in sorted(aurc_results.items(), key=lambda x: x[1]):
        print(f"    {name}: {aurc}")

    print("\n  At tau=0.8, clean CIFAR-10:")
    if "CIFAR-10\n(clean)" in shift_results:
        for method, m in shift_results["CIFAR-10\n(clean)"].items():
            print(f"    {method}: acc={m['selective_accuracy']:.1f}%, "
                  f"cov={m['coverage']:.0%}, depth={m['avg_exit_depth']:.2f}")

    print(f"\n  All Phase 4 outputs saved to {results_dir}/")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
