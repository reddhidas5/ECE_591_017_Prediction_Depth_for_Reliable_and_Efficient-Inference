"""
inference_policy.py — Inference-time decision rules.

Three types of policies:

1. STABILITY-BASED EARLY EXIT (our method):
   - At each probe, check if the last m consecutive probes agree.
   - If yes: exit with that prediction (if confidence >= tau, else abstain).
   - If no agreement by the final layer: abstain.

2. CONFIDENCE-ONLY BASELINES (always run to final layer):
   - MSP baseline: abstain if max softmax probability < tau
   - Entropy baseline: abstain if entropy > threshold
   - Margin baseline: abstain if (top1_prob - top2_prob) < threshold

3. CONFIDENCE-BASED EARLY EXIT (ablation):
   - Exit at first probe where MSP > tau (no stability check).
   - This isolates confidence vs stability contributions.

Each policy returns per-example:
   - prediction (or -1 for abstain)
   - exit_depth (which probe was used, 0-4)
   - confidence at exit point
"""

import numpy as np
from scipy.special import softmax as sp_softmax


# ================================================================== #
#  1. Stability-based early exit (our method)
# ================================================================== #

def stability_early_exit(all_logits, m=2, tau=0.0):
    """
    Stability-based early exit policy.
    
    Args:
        all_logits: numpy array [N, 5, C] — logits at each of 5 depth points
        m: int — require m consecutive agreeing probes to exit
        tau: float — minimum confidence (MSP) to accept prediction.
                     If confidence < tau at exit point, abstain.
                     Set tau=0 to disable confidence gating.
    
    Returns:
        predictions: [N] int — predicted class (-1 = abstain)
        exit_depths: [N] int — depth at which decision was made (0-4)
        confidences: [N] float — MSP at exit point
    """
    N, D, C = all_logits.shape  # N examples, D=5 depths, C=10 classes
    
    probs = sp_softmax(all_logits, axis=-1)    # [N, 5, C]
    preds = all_logits.argmax(axis=-1)          # [N, 5]
    confs = probs.max(axis=-1)                  # [N, 5]
    
    predictions = np.full(N, -1, dtype=np.int32)
    exit_depths = np.full(N, D - 1, dtype=np.int32)
    confidences = np.zeros(N, dtype=np.float64)
    
    for i in range(N):
        exited = False
        
        for k in range(m - 1, D):  # earliest possible exit is at probe index (m-1)
            # Check if last m probes agree
            window = preds[i, k - m + 1 : k + 1]
            if len(set(window)) == 1:  # all same prediction
                exit_depths[i] = k
                confidences[i] = confs[i, k]
                
                if confs[i, k] >= tau:
                    predictions[i] = int(preds[i, k])
                else:
                    predictions[i] = -1  # abstain (low confidence)
                exited = True
                break
        
        if not exited:
            # Reached end without stability — abstain
            exit_depths[i] = D - 1
            confidences[i] = confs[i, D - 1]
            predictions[i] = -1
    
    return predictions, exit_depths, confidences


# ================================================================== #
#  2. Confidence-only baselines (always use final layer)
# ================================================================== #

def msp_baseline(all_logits, tau=0.0):
    """
    MSP (Maximum Softmax Probability) baseline.
    Always runs to final layer. Abstains if MSP < tau.
    """
    N = all_logits.shape[0]
    final_logits = all_logits[:, -1, :]  # [N, C]
    
    probs = sp_softmax(final_logits, axis=-1)
    confs = probs.max(axis=-1)
    preds = final_logits.argmax(axis=-1)
    
    predictions = np.where(confs >= tau, preds, -1).astype(np.int32)
    exit_depths = np.full(N, 4, dtype=np.int32)  # always full depth
    
    return predictions, exit_depths, confs


def entropy_baseline(all_logits, threshold=1.0):
    """
    Entropy baseline. Abstains if entropy > threshold.
    Higher entropy = more uncertain.
    """
    N = all_logits.shape[0]
    final_logits = all_logits[:, -1, :]
    
    probs = sp_softmax(final_logits, axis=-1)
    entropy = -np.sum(probs * np.log(probs + 1e-10), axis=-1)  # [N]
    preds = final_logits.argmax(axis=-1)
    confs = probs.max(axis=-1)
    
    predictions = np.where(entropy <= threshold, preds, -1).astype(np.int32)
    exit_depths = np.full(N, 4, dtype=np.int32)
    
    return predictions, exit_depths, confs


def margin_baseline(all_logits, threshold=0.0):
    """
    Margin baseline. Abstains if (top1_prob - top2_prob) < threshold.
    Small margin = ambiguous prediction.
    """
    N = all_logits.shape[0]
    final_logits = all_logits[:, -1, :]
    
    probs = sp_softmax(final_logits, axis=-1)
    sorted_probs = np.sort(probs, axis=-1)[:, ::-1]  # descending
    margin = sorted_probs[:, 0] - sorted_probs[:, 1]  # [N]
    
    preds = final_logits.argmax(axis=-1)
    confs = probs.max(axis=-1)
    
    predictions = np.where(margin >= threshold, preds, -1).astype(np.int32)
    exit_depths = np.full(N, 4, dtype=np.int32)
    
    return predictions, exit_depths, confs


# ================================================================== #
#  3. Confidence-based early exit (ablation)
# ================================================================== #

def confidence_early_exit(all_logits, tau=0.9):
    """
    Exit at first probe where MSP > tau. No stability check.
    This ablation isolates confidence vs stability.
    """
    N, D, C = all_logits.shape
    
    probs = sp_softmax(all_logits, axis=-1)
    confs = probs.max(axis=-1)       # [N, 5]
    preds = all_logits.argmax(axis=-1)  # [N, 5]
    
    predictions = np.full(N, -1, dtype=np.int32)
    exit_depths = np.full(N, D - 1, dtype=np.int32)
    confidences = np.zeros(N, dtype=np.float64)
    
    for i in range(N):
        for k in range(D):
            if confs[i, k] >= tau:
                predictions[i] = int(preds[i, k])
                exit_depths[i] = k
                confidences[i] = confs[i, k]
                break
        else:
            # Never confident enough — abstain
            exit_depths[i] = D - 1
            confidences[i] = confs[i, D - 1]
            predictions[i] = -1
    
    return predictions, exit_depths, confidences


# ================================================================== #
#  Evaluation metrics
# ================================================================== #

def compute_selective_metrics(predictions, exit_depths, labels, num_depths=5):
    """
    Compute selective prediction metrics for a policy.
    
    Returns dict with:
        coverage: fraction of examples not abstained
        selective_accuracy: accuracy on non-abstained examples
        selective_risk: error rate on non-abstained examples (1 - selective_acc)
        abstention_rate: fraction abstained
        avg_exit_depth: average depth used (compute proxy)
        depth_histogram: count of exits at each depth
    """
    N = len(labels)
    
    # Separate abstained vs predicted
    predicted_mask = predictions != -1
    coverage = predicted_mask.mean()
    
    if coverage > 0:
        correct = (predictions[predicted_mask] == labels[predicted_mask])
        selective_accuracy = 100.0 * correct.mean()
        selective_risk = 100.0 - selective_accuracy
    else:
        selective_accuracy = 0.0
        selective_risk = 100.0
    
    # Exit depth statistics (for non-abstained examples)
    if predicted_mask.sum() > 0:
        avg_depth = exit_depths[predicted_mask].mean()
    else:
        avg_depth = num_depths - 1
    
    # Depth histogram (all examples, including abstained)
    depth_hist = {}
    for d in range(num_depths):
        depth_hist[d] = int((exit_depths == d).sum())
    
    return {
        "coverage": round(float(coverage), 4),
        "selective_accuracy": round(float(selective_accuracy), 2),
        "selective_risk": round(float(selective_risk), 2),
        "abstention_rate": round(float(1 - coverage), 4),
        "avg_exit_depth": round(float(avg_depth), 4),
        "depth_histogram": depth_hist,
        "n_total": N,
        "n_predicted": int(predicted_mask.sum()),
        "n_abstained": int((~predicted_mask).sum()),
    }


def compute_risk_coverage_curve(all_logits, labels, policy_fn, thresholds,
                                 **policy_kwargs):
    """
    Sweep a threshold parameter to generate a risk-coverage curve.
    
    Args:
        all_logits: [N, 5, C]
        labels: [N]
        policy_fn: function(all_logits, threshold, **kwargs) -> (preds, depths, confs)
        thresholds: list of threshold values to sweep
        policy_kwargs: additional keyword args passed to policy_fn
    
    Returns:
        list of dicts, one per threshold, each containing metrics
    """
    results = []
    for thresh in thresholds:
        preds, depths, confs = policy_fn(all_logits, thresh, **policy_kwargs)
        metrics = compute_selective_metrics(preds, depths, labels)
        metrics["threshold"] = thresh
        results.append(metrics)
    return results


def compute_aurc(risk_coverage_points):
    """
    Compute Area Under Risk-Coverage curve.
    
    Lower AURC = better selective prediction.
    Uses trapezoidal integration.
    """
    # Sort by coverage
    points = sorted(risk_coverage_points, key=lambda x: x["coverage"])
    
    # Filter out zero-coverage points
    points = [p for p in points if p["coverage"] > 0]
    
    if len(points) < 2:
        return float("nan")
    
    coverages = [p["coverage"] for p in points]
    risks = [p["selective_risk"] for p in points]
    
    # Trapezoidal integration
    aurc = np.trapz(risks, coverages)
    return round(float(aurc), 4)
