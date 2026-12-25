"""Official MIND per-impression ranking metrics (AUC, MRR, nDCG@k) plus a paired bootstrap."""
import numpy as np
from sklearn.metrics import roc_auc_score


def dcg_at_k(labels_sorted, k):
    labels_sorted = np.asarray(labels_sorted)[:k]
    gains = 2 ** labels_sorted - 1
    discounts = np.log2(np.arange(2, labels_sorted.size + 2))
    return float(np.sum(gains / discounts))


def ndcg_at_k(labels, scores, k):
    order = np.argsort(-np.asarray(scores), kind="stable")
    best = dcg_at_k(sorted(labels, reverse=True), k)
    return dcg_at_k(np.asarray(labels)[order], k) / best if best > 0 else 0.0


def mrr(labels, scores):
    order = np.argsort(-np.asarray(scores), kind="stable")
    y = np.asarray(labels)[order]
    rr = y / (np.arange(len(y)) + 1)
    return float(np.sum(rr) / np.sum(y))


def impression_metrics(labels, scores):
    """Metrics for one impression. Returns None when the impression has a single class."""
    labels = np.asarray(labels)
    if labels.min() == labels.max():
        return None
    return {
        "AUC": float(roc_auc_score(labels, scores)),
        "MRR": mrr(labels, scores),
        "nDCG@5": ndcg_at_k(labels, scores, 5),
        "nDCG@10": ndcg_at_k(labels, scores, 10),
    }


def evaluate(groups, score_key):
    """groups: list of dicts with 'labels' and score arrays. Returns mean metrics + per-impression table."""
    rows = []
    for g in groups:
        m = impression_metrics(g["labels"], g[score_key])
        if m is not None:
            rows.append(m)
    keys = ["AUC", "MRR", "nDCG@5", "nDCG@10"]
    per = {k: np.array([r[k] for r in rows]) for k in keys}
    return {k: float(per[k].mean()) for k in keys} | {"n_impressions": len(rows)}, per


def paired_bootstrap(a, b, n_boot=2000, seed=0):
    """95% CI for mean(a - b) over impressions (resampling impressions)."""
    rng = np.random.default_rng(seed)
    d = np.asarray(a) - np.asarray(b)
    idx = rng.integers(0, d.size, size=(n_boot, d.size))
    means = d[idx].mean(axis=1)
    return {"diff": float(d.mean()), "ci95": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]}
