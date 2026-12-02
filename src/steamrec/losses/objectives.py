"""Training objectives shared by MF and Hybrid.

- weighted_bce: pointwise; label 1 for True reviews, 0 for False reviews and sampled unknowns.
  Weights let sampled unknowns (assumed negatives) count less than real False reviews.
- bpr: pairwise; -log sigmoid(s(u,p) - s(u,n)), averaged over each positive's weighted negatives.
- infonce (Phase 3): listwise; q = s / temperature and
  -log( exp(q_p) / (exp(q_p) + sum_n w_n exp(q_n)) ) over the same sampled negatives.
  With one negative and w_n = 1 it equals BPR on scores divided by the temperature.
"""

import torch
import torch.nn.functional as F


def weighted_bce(logits, labels, weights):
    if logits.numel() == 0:
        return logits.sum() * 0
    return (F.binary_cross_entropy_with_logits(logits, labels, reduction="none") * weights).mean()


def bpr(positive, negative, weights):
    """positive [B], negative [B,N], weights [B,N]; rows with no negatives are skipped."""
    valid = weights.sum(1) > 0
    if not valid.any():
        return positive.sum() * 0
    positive, negative, weights = positive[valid], negative[valid], weights[valid]
    # softplus(n - p) == -log(sigmoid(p - n)), numerically stable.
    loss = F.softplus(negative - positive[:, None]) * weights
    return (loss.sum(1) / weights.sum(1)).mean()


def infonce(positive, negative, weights, temperature):
    """positive [B], negative [B,N], weights [B,N] (w_n >= 0; 0 = padding); rows with no negatives are skipped."""
    if not temperature > 0:
        raise ValueError("InfoNCE temperature must be positive")
    valid = weights.sum(1) > 0
    if not valid.any():
        return positive.sum() * 0
    positive, negative, weights = positive[valid], negative[valid], weights[valid]
    q_positive = positive / temperature
    # log(w_n exp(q_n)) = q_n + log w_n; a zero weight gives -inf, i.e. the slot is left out.
    q_negative = negative / temperature + torch.log(weights)
    denominator = torch.logsumexp(torch.cat((q_positive[:, None], q_negative), dim=1), dim=1)
    return (denominator - q_positive).mean()
