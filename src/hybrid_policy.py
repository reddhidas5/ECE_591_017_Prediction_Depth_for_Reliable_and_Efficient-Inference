import torch
import torch.nn.functional as F


def hybrid_inference(model, probe_heads, x, m=2, tau_conf=0.9):
    """
    Hybrid inference: stability for early exit + MSP for abstention.
    """
    model.eval()
    batch_size = x.size(0)
    device = x.device

    predictions = torch.full((batch_size,), -1, dtype=torch.long, device=device)
    exit_depths = torch.full((batch_size,), -1, dtype=torch.long, device=device)
    confidences = torch.full((batch_size,), 0.0, device=device)
    decided = torch.zeros(batch_size, dtype=torch.bool, device=device)

    with torch.no_grad():
        # Get all intermediate features + final logits in one pass
        final_logits, features = model.forward_features(x)

        # Compute probe predictions and MSP at each layer
        probe_preds = []
        probe_msps = []
        for i, feat in enumerate(features):
            logits = probe_heads[i](feat.detach())
            probe_preds.append(logits.argmax(dim=1))
            probe_msps.append(F.softmax(logits, dim=1).max(dim=1).values)

        final_preds = final_logits.argmax(dim=1)
        final_msps = F.softmax(final_logits, dim=1).max(dim=1).values

    # Hybrid decision logic
    num_probes = len(probe_preds)  # 4

    for k in range(m - 1, num_probes):
        # Check if probes k-m+1 through k all agree
        agree = torch.ones(batch_size, dtype=torch.bool, device=device)
        for j in range(k - m + 1, k):
            agree = agree & (probe_preds[j] == probe_preds[j + 1])

        stable_here = agree & ~decided

        if stable_here.any():
            exit_conf = probe_msps[k][stable_here]
            exit_pred = probe_preds[k][stable_here]
            confident = exit_conf >= tau_conf

            stable_indices = torch.where(stable_here)[0]
            for idx, sc_idx in enumerate(stable_indices):
                if confident[idx]:
                    predictions[sc_idx] = exit_pred[idx]
                else:
                    predictions[sc_idx] = -1  # abstain
                exit_depths[sc_idx] = k
                confidences[sc_idx] = exit_conf[idx]
                decided[sc_idx] = True

    # Remaining: use final classifier
    remaining = ~decided
    if remaining.any():
        remaining_conf = final_msps[remaining]
        remaining_pred = final_preds[remaining]
        confident_final = remaining_conf >= tau_conf

        remaining_indices = torch.where(remaining)[0]
        for idx, rem_idx in enumerate(remaining_indices):
            if confident_final[idx]:
                predictions[rem_idx] = remaining_pred[idx]
            else:
                predictions[rem_idx] = -1
            exit_depths[rem_idx] = num_probes
            confidences[rem_idx] = remaining_conf[idx]
            decided[rem_idx] = True

    return predictions, exit_depths, confidences