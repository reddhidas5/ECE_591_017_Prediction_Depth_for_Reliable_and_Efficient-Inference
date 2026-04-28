"""
prediction_depth.py — Compute prediction depth and stability metrics.

Prediction Depth (PD) for an example x:
    The earliest probe index k such that the predicted class at probe k
    equals the predicted class at ALL subsequent probes (including final).
    
    If the prediction never stabilizes (all 5 points disagree in some way),
    PD = 4 (deepest, meaning the final classifier is the first stable point).
    
    PD values: 0, 1, 2, 3, 4
        0 = stable from probe 1 onward (easiest)
        4 = only stable at the final classifier (hardest)

Stability metrics:
    - num_flips: how many times the predicted class changes across probes
    - is_stable: whether the example ever reaches a stable prediction
    - final_correct: whether the final classifier is correct
"""

import numpy as np
import torch
from tqdm import tqdm


@torch.no_grad()
def collect_all_predictions(probe_net, loader, device):
    """
    Run all data through the probe network and collect predictions.
    
    Returns:
        all_preds: numpy array of shape [N, 5] — predicted class at each depth
        all_logits: numpy array of shape [N, 5, num_classes] — raw logits
        all_labels: numpy array of shape [N] — ground truth labels
        all_confs: numpy array of shape [N, 5] — max softmax probability at each depth
    """
    all_preds = []
    all_logits = []
    all_labels = []
    all_confs = []

    probe_net.eval()

    for images, labels in tqdm(loader, desc="Collecting predictions"):
        images = images.to(device)

        # get_all_predictions returns list of 5 tensors [batch, num_classes]
        logits_list = probe_net.get_all_predictions(images)

        # Stack into [batch, 5, num_classes]
        logits_stacked = torch.stack(logits_list, dim=1)

        # Predictions and confidence
        probs = torch.softmax(logits_stacked, dim=-1)
        confs, preds = probs.max(dim=-1)  # both [batch, 5]

        all_preds.append(preds.cpu().numpy())
        all_logits.append(logits_stacked.cpu().numpy())
        all_labels.append(labels.numpy())
        all_confs.append(confs.cpu().numpy())

    all_preds = np.concatenate(all_preds, axis=0)    # [N, 5]
    all_logits = np.concatenate(all_logits, axis=0)   # [N, 5, C]
    all_labels = np.concatenate(all_labels, axis=0)    # [N]
    all_confs = np.concatenate(all_confs, axis=0)      # [N, 5]

    return all_preds, all_logits, all_labels, all_confs


def compute_prediction_depth(all_preds):
    """
    Compute prediction depth for each example.
    
    PD(x) = earliest index k in {0,1,2,3,4} such that
             pred[k] == pred[k+1] == ... == pred[4]
    
    Args:
        all_preds: numpy array [N, 5] — predicted class at each of 5 depths
        
    Returns:
        pd_values: numpy array [N] — prediction depth for each example (0-4)
    """
    N, D = all_preds.shape  # D = 5
    pd_values = np.full(N, D - 1, dtype=np.int32)  # default = 4 (deepest)

    for i in range(N):
        final_pred = all_preds[i, -1]  # prediction at the final classifier

        # Walk backwards from the second-to-last probe
        # Find the earliest point where prediction matches all subsequent
        pd = D - 1  # start at deepest
        for k in range(D - 1):
            # Check if pred[k] == pred[k+1] == ... == pred[D-1]
            if np.all(all_preds[i, k:] == final_pred):
                pd = k
                break
        pd_values[i] = pd

    return pd_values


def compute_num_flips(all_preds):
    """
    Count prediction flips across depth for each example.
    
    A flip occurs when pred[k] != pred[k+1].
    
    Args:
        all_preds: numpy array [N, 5]
        
    Returns:
        flips: numpy array [N] — number of flips (0-4)
    """
    # Compare adjacent predictions
    changes = all_preds[:, 1:] != all_preds[:, :-1]  # [N, 4]
    flips = changes.sum(axis=1)  # [N]
    return flips


def compute_all_metrics(all_preds, all_labels, all_confs):
    """
    Compute all prediction depth metrics for a dataset.
    
    Returns a dict with:
        pd_values: prediction depth per example [N]
        num_flips: prediction flips per example [N]
        final_correct: whether final prediction is correct [N] (bool)
        final_conf: confidence at final layer [N]
        accuracy_by_pd: dict mapping PD value to accuracy %
        mean_pd: average prediction depth
        mean_flips: average number of flips
    """
    pd_values = compute_prediction_depth(all_preds)
    num_flips = compute_num_flips(all_preds)

    final_preds = all_preds[:, -1]
    final_correct = (final_preds == all_labels)
    final_conf = all_confs[:, -1]

    # Accuracy by PD bin
    accuracy_by_pd = {}
    for pd_val in range(5):
        mask = pd_values == pd_val
        count = mask.sum()
        if count > 0:
            acc = 100.0 * final_correct[mask].mean()
            accuracy_by_pd[pd_val] = {
                "accuracy": round(float(acc), 2),
                "count": int(count),
                "fraction": round(float(count) / len(pd_values), 4),
            }

    return {
        "pd_values": pd_values,
        "num_flips": num_flips,
        "final_correct": final_correct,
        "final_conf": final_conf,
        "accuracy_by_pd": accuracy_by_pd,
        "mean_pd": round(float(pd_values.mean()), 4),
        "mean_flips": round(float(num_flips.mean()), 4),
    }
