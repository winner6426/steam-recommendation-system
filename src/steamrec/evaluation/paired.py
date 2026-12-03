"""Paired significance tests between models evaluated on the same users (project.md, step 5).

Two levels, both on the test stage only and never used to select anything:
  * per user: every model ranks the same full catalog for the same eligible users, so each user gives
    one paired difference d_u = metric_B(u) - metric_A(u). Report the mean, a paired bootstrap CI
    (users resampled), the paired t-test, the Wilcoxon signed-rank test and win/tie/loss counts.
  * per seed: the mean metric of each repetition seed, paired by seed (t-test, exact sign test).

Per-user metrics come from the shared ranking code (`row_topk`, `metrics`): either from the evaluator
itself (`evaluate(..., per_user=True)`) or recomputed from a serving bundle, whose user vectors are
float16 (tiny score differences, see `bundle_per_user`).
"""

import numpy as np
from scipy import stats

from steamrec.evaluation.ranking import metrics, row_topk

METRICS = ("NDCG@10", "Recall@10", "NDCG@20", "Recall@20")


def metric_names(ks):
    return [f"{name}@{k}" for k in ks for name in ("NDCG", "Recall")]


def bundle_per_user(bundle, model, ks, batch=512, rows=None, progress=None):
    """Per-user metrics of one bundle model (or popularity) over every bundle user.

    Same masking and tie-break as the evaluator: reviewed games get -inf, top-k by score then by the
    lower item_idx (candidates are ascending, so the lower column). Returns {"row": ..., metric: ...}.
    """
    if model not in bundle.model_names:
        raise KeyError(model)
    k_max = max(ks)
    rows = np.arange(len(bundle.user_ids)) if rows is None else np.asarray(rows, dtype=np.int64)
    candidates = bundle.candidates
    position = np.full(len(bundle.app_ids), -1, dtype=np.int64)
    position[candidates] = np.arange(len(candidates))
    names = metric_names(ks)
    out = {name: np.empty(len(rows), dtype=np.float64) for name in names}
    popularity = bundle.popularity[candidates].astype(np.float32)
    for first in range(0, len(rows), batch):
        chunk = rows[first:first + batch]
        if model == "popularity":
            scores = np.broadcast_to(popularity, (len(chunk), len(candidates))).copy()
        else:
            users, items = bundle.models[model]
            scores = np.asarray(users[chunk], dtype=np.float32) @ items.T
        for j, row in enumerate(chunk):
            reviewed = position[bundle.items_of("reviewed", int(row))]
            scores[j, reviewed[reviewed >= 0]] = -np.inf
            ranked = candidates[row_topk(scores[j], k_max)]
            targets = bundle.items_of("targets", int(row))
            for k in ks:
                values = metrics(ranked, targets, k)
                out[f"NDCG@{k}"][first + j] = values[f"NDCG@{k}"]
                out[f"Recall@{k}"][first + j] = values[f"Recall@{k}"]
        if progress is not None:
            progress(min(first + batch, len(rows)), len(rows))
    return {"row": rows, **out}


def paired_users(a, b, n_boot=1000, seed=0, confidence=0.95):
    """Compare per-user values b against a (same users, same order): b minus a."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or len(a) < 2:
        raise ValueError("Paired per-user arrays must be 1-D, equally long, with at least two users")
    d = b - a
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    for i in range(n_boot):
        boots[i] = d[rng.integers(0, len(d), len(d))].mean()
    alpha = (1 - confidence) / 2
    nonzero = d[d != 0]
    t = stats.ttest_rel(b, a)
    wilcoxon_p = float(stats.wilcoxon(nonzero).pvalue) if len(nonzero) else 1.0
    return {"users": int(len(d)), "mean_a": float(a.mean()), "mean_b": float(b.mean()),
            "mean_difference": float(d.mean()),
            "relative_difference": float(d.mean() / a.mean()) if a.mean() else None,
            "bootstrap_ci": [float(np.quantile(boots, alpha)), float(np.quantile(boots, 1 - alpha))],
            "bootstrap_samples": n_boot, "bootstrap_seed": seed, "confidence": confidence,
            "t_statistic": float(t.statistic), "t_pvalue": float(t.pvalue),
            "wilcoxon_pvalue": wilcoxon_p,
            "wins_b": int((d > 0).sum()), "ties": int((d == 0).sum()), "wins_a": int((d < 0).sum())}


def paired_seeds(a, b):
    """Compare per-seed means b against a (paired by seed): t-test and exact two-sided sign test."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape or len(a) < 2:
        raise ValueError("Need at least two paired seeds")
    d = b - a
    wins, losses = int((d > 0).sum()), int((d < 0).sum())
    sign_p = float(stats.binomtest(wins, wins + losses, 0.5).pvalue) if wins + losses else 1.0
    t = stats.ttest_rel(b, a)
    return {"seeds": int(len(d)), "differences": d.tolist(), "mean_difference": float(d.mean()),
            "sd_difference": float(d.std(ddof=1)), "t_pvalue": float(t.pvalue),
            "sign_test_pvalue": sign_p, "wins_b": wins, "wins_a": losses}


def holm(pvalues):
    """Holm-Bonferroni adjusted p-values (same order as the input)."""
    p = np.asarray(pvalues, dtype=np.float64)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adjusted[i] = running
    return adjusted.tolist()
