"""Evaluation metrics and statistical analysis utilities for LFSS deep clustering."""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import ttest_ind
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


def clustering_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """.Compute Clustering Accuracy (ACC) via optimal Hungarian label matching.

    Args:
        y_true: Ground-truth integer labels, shape ``(N,)``.
        y_pred: Predicted cluster assignments, shape ``(N,)``.

    Returns:
        Clustering accuracy in ``[0.0, 1.0]``.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    if y_true.shape != y_pred.shape:
        raise ValueError(
            f"Shape mismatch: y_true {y_true.shape} vs y_pred {y_pred.shape}"
        )

    dim = int(max(y_pred.max(), y_true.max()) + 1)
    confusion = np.zeros((dim, dim), dtype=np.int64)
    np.add.at(confusion, (y_pred, y_true), 1)

    row_ind, col_ind = linear_sum_assignment(confusion.max() - confusion)
    matched = confusion[row_ind, col_ind].sum()
    return float(matched) / float(y_true.size)


def align_cluster_labels(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Map predicted cluster IDs to ground-truth class IDs via Hungarian matching.

    Args:
        y_true: Ground-truth integer labels, shape ``(N,)``.
        y_pred: Predicted cluster IDs, shape ``(N,)``.

    Returns:
        Aligned predicted labels with the same shape as ``y_pred``.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    dim = int(max(y_pred.max(), y_true.max()) + 1)
    confusion = np.zeros((dim, dim), dtype=np.int64)
    np.add.at(confusion, (y_pred, y_true), 1)
    row_ind, col_ind = linear_sum_assignment(confusion.max() - confusion)
    mapping = {int(r): int(c) for r, c in zip(row_ind, col_ind)}
    return np.array([mapping[int(p)] for p in y_pred], dtype=np.int64)


def evaluate_clustering(
    features: np.ndarray,
    y_true: np.ndarray,
    num_clusters: int,
    n_trials: int = 10,
    seed: int = 42,
) -> dict[str, float | list[float] | np.ndarray]:
    """Evaluate learned representations using K-means averaged over multiple trials.

    Follows Section 5.2 and Appendix F of the LFSS paper (10 K-means trials
    reporting mean and standard deviation of NMI, ACC, and ARI in percentage).

    Args:
        features: Extracted feature matrix, shape ``(N, D)``.
        y_true: Ground-truth labels, shape ``(N,)``.
        num_clusters: Number of clusters K.
        n_trials: Number of independent K-means initializations (default 10).
        seed: Base random seed; trial i uses ``seed + i``.

    Returns:
        Dictionary containing mean/std of NMI, ACC, ARI (in percent 0-100),
        per-trial lists for t-testing, and cluster labels from the first trial.
    """
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    norm_features = features / np.clip(norms, a_min=1e-12, a_max=None)

    nmi_scores: list[float] = []
    acc_scores: list[float] = []
    ari_scores: list[float] = []
    first_preds: np.ndarray | None = None

    for trial in range(n_trials):
        kmeans = KMeans(
            n_clusters=num_clusters,
            n_init=10,
            random_state=seed + trial,
        )
        preds = kmeans.fit_predict(norm_features)
        if first_preds is None:
            first_preds = preds

        nmi_scores.append(
            100.0 * float(normalized_mutual_info_score(y_true, preds))
        )
        acc_scores.append(100.0 * clustering_accuracy(y_true, preds))
        ari_scores.append(100.0 * float(adjusted_rand_score(y_true, preds)))

    return {
        "NMI_mean": float(np.mean(nmi_scores)),
        "NMI_std": float(np.std(nmi_scores)),
        "ACC_mean": float(np.mean(acc_scores)),
        "ACC_std": float(np.std(acc_scores)),
        "ARI_mean": float(np.mean(ari_scores)),
        "ARI_std": float(np.std(ari_scores)),
        "NMI_trials": nmi_scores,
        "ACC_trials": acc_scores,
        "ARI_trials": ari_scores,
        "predictions": first_preds if first_preds is not None else np.zeros_like(y_true),
    }


def compute_sample_stability(
    z_curr: np.ndarray, z_prev: np.ndarray
) -> np.ndarray:
    """Compute per-sample stability between two consecutive epochs.

    Implements Eq. (1) of the LFSS paper:
        s(f, x, t) = (f^t(x)^T f^{t-1}(x)) / (||f^t(x)|| * ||f^{t-1}(x)||)

    Args:
        z_curr: Representations at epoch t, shape ``(N, D)``.
        z_prev: Representations at epoch t-1, shape ``(N, D)``.

    Returns:
        Cosine similarity vector of shape ``(N,)`` in ``[-1.0, 1.0]``.
    """
    curr_norm = np.linalg.norm(z_curr, axis=1)
    prev_norm = np.linalg.norm(z_prev, axis=1)
    denom = np.clip(curr_norm * prev_norm, a_min=1e-12, a_max=None)
    return np.sum(z_curr * z_prev, axis=1) / denom


def bin_stability_accuracy(
    stability: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_bins: int = 10,
) -> dict[str, list[float]]:
    """Group samples into equal-sized stability bins and compute accuracy per bin.

    Reproduces the evaluation protocol of Observation 1 (Figure 1) and
    Section 5.5 (Figure 4) in the LFSS paper.

    Args:
        stability: Per-sample stability scores, shape ``(N,)``.
        y_true: Ground-truth labels, shape ``(N,)``.
        y_pred: Predicted cluster labels, shape ``(N,)``.
        n_bins: Number of equal-sized bins (default 10, each containing 10%).

    Returns:
        Dictionary with ``bin_ids`` (1..n_bins) and ``bin_accuracies`` in ``[0, 1]``.
    """
    aligned_pred = align_cluster_labels(y_true, y_pred)
    correct = (aligned_pred == y_true).astype(np.float64)
    order = np.argsort(stability)  # ascending: bin 1 = most unstable
    chunks = np.array_split(order, n_bins)

    bin_ids = list(range(1, n_bins + 1))
    bin_accs = [float(correct[chunk].mean()) if len(chunk) > 0 else 0.0 for chunk in chunks]
    return {"bin_ids": bin_ids, "bin_accuracies": bin_accs}


def compute_unstable_recurrence(
    stability_snapshots: list[np.ndarray],
    unstable_ratio: float = 0.1,
) -> dict[int, int]:
    """Count how many times samples appear in the top unstable fraction across epochs.

    Reproduces Observation 2 (Table 1 and Appendix B) of the LFSS paper.

    Args:
        stability_snapshots: List of M stability arrays, each of shape ``(N,)``.
        unstable_ratio: Fraction of most unstable samples tracked per snapshot (0.1).

    Returns:
        Mapping from recurrence count ``c in {1, ..., M}`` to number of samples.
    """
    if not stability_snapshots:
        return {}
    num_samples = len(stability_snapshots[0])
    k_unstable = max(1, int(num_samples * unstable_ratio))
    counts = np.zeros(num_samples, dtype=np.int64)

    for stab in stability_snapshots:
        unstable_idx = np.argsort(stab)[:k_unstable]
        counts[unstable_idx] += 1

    return {
        c: int(np.sum(counts == c)) for c in range(1, len(stability_snapshots) + 1)
    }


def compute_transition_rate(
    baseline_stability: np.ndarray,
    later_stability: np.ndarray,
    unstable_ratio: float = 0.1,
) -> float:
    """Compute percentage of initially unstable samples that become stable later.

    Reproduces Section 5.5 (Table 5) using the 10th-percentile stability at the
    reference epoch (e.g., epoch 200) as the stability threshold.

    Args:
        baseline_stability: Stability scores at the reference epoch, shape ``(N,)``.
        later_stability: Stability scores at a later epoch, shape ``(N,)``.
        unstable_ratio: Fraction defining initially unstable samples (default 0.1).

    Returns:
        Transition percentage in ``[0.0, 100.0]``.
    """
    threshold = float(np.percentile(baseline_stability, unstable_ratio * 100.0))
    unstable_mask = baseline_stability <= threshold
    if not np.any(unstable_mask):
        return 0.0
    transitioned = later_stability[unstable_mask] > threshold
    return 100.0 * float(np.mean(transitioned))


def relative_deviation(ours: float, paper: float) -> float:
    """Compute relative deviation (%) between reproduced and paper-reported metrics.

    Args:
        ours: Metric value obtained by our implementation.
        paper: Metric value reported in the original paper.

    Returns:
        Relative deviation in percent: ``(ours - paper) / paper * 100``.
    """
    if abs(paper) < 1e-12:
        return 0.0
    return 100.0 * (ours - paper) / paper


def paired_ttest(
    scores_a: list[float], scores_b: list[float], alpha: float = 0.05
) -> dict[str, float | bool]:
    """Perform a two-sided t-test at significance level alpha (Appendix F).

    Args:
        scores_a: Trial scores for method A (e.g., LFSS).
        scores_b: Trial scores for method B (e.g., BYOL).
        alpha: Significance threshold (default 0.05).

    Returns:
        Dictionary with ``t_stat``, ``p_value``, and ``significant`` boolean.
    """
    t_stat, p_value = ttest_ind(scores_a, scores_b, equal_var=False)
    p_val = float(p_value) if not np.isnan(p_value) else 1.0
    t_val = float(t_stat) if not np.isnan(t_stat) else 0.0
    return {
        "t_stat": t_val,
        "p_value": p_val,
        "significant": bool(p_val < alpha),
    }
