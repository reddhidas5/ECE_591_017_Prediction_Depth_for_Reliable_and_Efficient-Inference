import torch
import numpy as np
from sklearn.metrics import roc_auc_score
from hybrid_policy import hybrid_inference

def evaluate_hybrid(model, probe_heads, test_loader, m=2, tau_conf=0.9):
    """Evaluate hybrid policy on a single dataset."""
    all_preds = []
    all_labels = []
    all_depths = []
    all_confs = []
    
    for images, labels in test_loader:
        images, labels = images.cuda(), labels.cuda()
        preds, depths, confs = hybrid_inference(
            model, probe_heads, images, m=m, tau_conf=tau_conf
        )
        all_preds.append(preds.cpu())
        all_labels.append(labels.cpu())
        all_depths.append(depths.cpu())
        all_confs.append(confs.cpu())
    
    preds = torch.cat(all_preds)
    labels = torch.cat(all_labels)
    depths = torch.cat(all_depths)
    confs = torch.cat(all_confs)
    
    # Split into predicted vs abstained
    predicted_mask = preds != -1
    abstained_mask = preds == -1
    
    coverage = predicted_mask.float().mean().item()
    
    if predicted_mask.any():
        selective_acc = (preds[predicted_mask] == labels[predicted_mask]).float().mean().item()
    else:
        selective_acc = 0.0
    
    avg_depth = depths.float().mean().item()
    avg_depth_predicted = depths[predicted_mask].float().mean().item() if predicted_mask.any() else 0.0
    abstention_rate = abstained_mask.float().mean().item()
    
    return {
        'selective_accuracy': selective_acc * 100,
        'coverage': coverage,
        'avg_depth': avg_depth,
        'avg_depth_predicted': avg_depth_predicted,
        'abstention_rate': abstention_rate,
        'total_samples': len(preds),
        'predicted_count': predicted_mask.sum().item(),
        'abstained_count': abstained_mask.sum().item(),
    }


def compute_aurc(labels, preds, confs, predicted_mask):
    """Compute AURC for predicted samples only."""
    if predicted_mask.sum() == 0:
        return float('inf')
    
    p_labels = labels[predicted_mask].numpy()
    p_preds = preds[predicted_mask].numpy()
    p_confs = confs[predicted_mask].numpy()
    
    correct = (p_labels == p_preds).astype(float)
    n = len(correct)
    
    # Sort by confidence descending
    sorted_idx = np.argsort(-p_confs)
    sorted_correct = correct[sorted_idx]
    
    # Compute risk at each coverage level
    cumulative_correct = np.cumsum(sorted_correct)
    coverages = np.arange(1, n + 1) / n
    risks = 1.0 - cumulative_correct / np.arange(1, n + 1)
    
    # AURC = area under risk-coverage curve
    aurc = np.trapz(risks, coverages) * 100
    return aurc


def evaluate_ood_hybrid(model, probe_heads, id_loader, ood_loader, m=2, tau_conf=0.9):
    """Evaluate OOD detection: does the hybrid abstain on OOD data?"""
    
    # Run on ID data
    id_abstain = []
    for images, labels in id_loader:
        images = images.cuda()
        preds, _, _ = hybrid_inference(model, probe_heads, images, m=m, tau_conf=tau_conf)
        id_abstain.append((preds == -1).cpu())
    id_abstain = torch.cat(id_abstain).numpy()
    
    # Run on OOD data
    ood_abstain = []
    for images, labels in ood_loader:
        images = images.cuda()
        preds, _, _ = hybrid_inference(model, probe_heads, images, m=m, tau_conf=tau_conf)
        ood_abstain.append((preds == -1).cpu())
    ood_abstain = torch.cat(ood_abstain).numpy()
    
    id_abstention_rate = id_abstain.mean()
    ood_abstention_rate = ood_abstain.mean()
    
    # AUROC: use abstention as the "score" for OOD detection
    # Label 0 = ID, Label 1 = OOD
    labels = np.concatenate([np.zeros(len(id_abstain)), np.ones(len(ood_abstain))])
    scores = np.concatenate([id_abstain.astype(float), ood_abstain.astype(float)])
    
    auroc = roc_auc_score(labels, scores) * 100
    
    return {
        'auroc': auroc,
        'id_abstention_rate': id_abstention_rate,
        'ood_abstention_rate': ood_abstention_rate,
    }