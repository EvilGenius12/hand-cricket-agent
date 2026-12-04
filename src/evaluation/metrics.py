from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence


def log_loss_step(probs: Sequence[float], true_index: int, eps: float = 1e-12) -> float:
    """Negative log-likelihood (nats) for a single categorical prediction."""
    p = max(float(probs[true_index]), eps)
    return -math.log(p)


def brier_score_step(probs: Sequence[float], true_index: int) -> float:
    """Multiclass Brier score in [0, 2] for a single prediction."""
    total = 0.0
    for i, p in enumerate(probs):
        target = 1.0 if i == true_index else 0.0
        diff = float(p) - target
        total += diff * diff
    return total


def accuracy_step(probs: Sequence[float], true_index: int) -> float:
    """Returns 1.0 if deterministic argmax matches true_index, else 0.0."""
    pred_idx = max(range(len(probs)), key=lambda i: probs[i])
    return 1.0 if pred_idx == true_index else 0.0


def rolling_mean(values: Sequence[float], window: int = 25) -> List[float]:
    """Compute trailing rolling average with window size `window`."""
    out: List[float] = []
    running = 0.0
    for i, v in enumerate(values):
        running += v
        if i >= window:
            running -= values[i - window]
            out.append(running / window)
        else:
            out.append(running / (i + 1))
    return out


def reliability_bins(
    all_probs: Sequence[Sequence[float]],
    true_indices: Sequence[int],
    num_bins: int = 10,
) -> Dict[str, List[float]]:
    """
    Compute top-label confidence bins, empirical accuracies, bin counts, and top-label ECE.
    """
    bin_counts = [0] * num_bins
    bin_conf_sum = [0.0] * num_bins
    bin_acc_sum = [0.0] * num_bins

    for probs, y in zip(all_probs, true_indices):
        conf = max(probs)
        pred_idx = max(range(len(probs)), key=lambda i: probs[i])
        correct = 1.0 if pred_idx == y else 0.0
        b = min(int(conf * num_bins), num_bins - 1)
        bin_counts[b] += 1
        bin_conf_sum[b] += conf
        bin_acc_sum[b] += correct

    n = len(true_indices)
    mean_conf: List[float] = []
    mean_acc: List[float] = []
    ece = 0.0

    for b in range(num_bins):
        cnt = bin_counts[b]
        if cnt > 0:
            c_avg = bin_conf_sum[b] / cnt
            a_avg = bin_acc_sum[b] / cnt
            mean_conf.append(c_avg)
            mean_acc.append(a_avg)
            ece += (cnt / n) * abs(a_avg - c_avg)
        else:
            mean_conf.append((b + 0.5) / num_bins)
            mean_acc.append(0.0)

    return {
        "bin_counts": bin_counts,
        "mean_confidence": mean_conf,
        "empirical_accuracy": mean_acc,
        "ece": [ece],
    }


def multiclass_calibration_metrics(
    all_probs: Sequence[Sequence[float]],
    true_indices: Sequence[int],
    num_bins: int = 10,
) -> Dict[str, Any]:
    """
    Class-wise calibration across all K outcomes (one-vs-rest per class, averaged across classes).
    Complements top-label ECE by checking probability calibration across all 10 numbers.
    """
    if not all_probs:
        return {"classwise_ece": 0.0, "per_class_ece": []}

    n = len(true_indices)
    K = len(all_probs[0])
    per_class_ece: List[float] = []

    for k in range(K):
        bin_counts = [0] * num_bins
        bin_prob_sum = [0.0] * num_bins
        bin_pos_sum = [0.0] * num_bins

        for probs, y in zip(all_probs, true_indices):
            pk = float(probs[k])
            target = 1.0 if y == k else 0.0
            b = min(int(pk * num_bins), num_bins - 1)
            bin_counts[b] += 1
            bin_prob_sum[b] += pk
            bin_pos_sum[b] += target

        ece_k = 0.0
        for b in range(num_bins):
            cnt = bin_counts[b]
            if cnt > 0:
                ece_k += (cnt / n) * abs((bin_pos_sum[b] / cnt) - (bin_prob_sum[b] / cnt))
        per_class_ece.append(ece_k)

    return {
        "classwise_ece": sum(per_class_ece) / K,
        "per_class_ece": per_class_ece,
    }