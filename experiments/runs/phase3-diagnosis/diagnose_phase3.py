"""Post-hoc diagnosis: why Hybrid+InfoNCE does not beat Hybrid+BPR/BCE (phase3 test checkpoints).

Diagnostic only: reads the locked test checkpoints (trained to T2), never trains, never selects.
Uses the test snapshot's targets, so nothing here may feed back into configuration choices.
Args: code_dir (project code, cwd), protocol yaml, snapshot_dir, out_json, then name=checkpoint pairs.
Runs on CPU; the checkpoint identity is checked against the protocol config it was trained with.
"""
import json
import math
import sys
import time

import numpy as np
import pyarrow.parquet as pq
import torch

code_dir, protocol_path, snapshot_dir, out_path = sys.argv[1:5]
checkpoints = dict(a.split("=", 1) for a in sys.argv[5:])
sys.path[:0] = [f"{code_dir}/src", code_dir]
from steamrec.common import protocol  # noqa: E402
from steamrec.data import negatives  # noqa: E402
from steamrec.data.sampling import EXPLICIT, UNKNOWN  # noqa: E402
from steamrec.data.snapshot import Snapshot  # noqa: E402
from steamrec.evaluation.ranking import metrics, row_topk, scorer  # noqa: E402
from steamrec.training.engine import model_for, training_identity  # noqa: E402
from steamrec.training.suite import trials_from  # noqa: E402

TAU, W_EXPLICIT, W_UNKNOWN = 0.5, 1.0, 0.25  # the locked InfoNCE trial and the main sampler
BUCKETS = [(1, 100), (101, 1000), (1001, 5000), (5001, 10 ** 9)]  # popularity rank among candidates
ACTIVITY = [(1, 1), (2, 3), (4, 10), (11, 50), (51, 10 ** 9)]  # train reviews of the user
started = time.time()
config = protocol(protocol_path)
trials = {t["name"]: t for t in trials_from(["configs/mf.yaml", "configs/hybrid.yaml",
                                             "configs/hybrid-infonce.yaml"])}
snap = Snapshot(snapshot_dir)
cands = snap.candidates
pop = snap.items["popularity"]
order = cands[np.lexsort((cands, -pop[cands]))]
rank = np.full(snap.n_items, -1, dtype=np.int64)
rank[order] = np.arange(1, len(order) + 1)
bucket_of = lambda r: next(b for b, (lo, hi) in enumerate(BUCKETS) if lo <= r <= hi)
item_bucket = np.full(snap.n_items, -1, dtype=np.int64)
item_bucket[cands] = [bucket_of(r) for r in rank[cands]]
logpop = np.log1p(pop.astype(np.float64))
counts = pq.read_table(snap.root / "users.parquet", columns=["review_count"]).column(0).to_numpy()
position = np.full(snap.n_items, -1, dtype=np.int64)
position[cands] = np.arange(len(cands))
users = np.concatenate(list(snap.eligible_users(4096)))
print(f"{len(users)} eligible users, {len(cands)} candidates", flush=True)


def load(name, path):
    trial = trials[name]
    state = torch.load(path, map_location="cpu", weights_only=False)  # files this pipeline wrote
    if state["identity"] != training_identity(snap, trial, config):
        raise SystemExit(f"checkpoint identity mismatch: {name}")
    model = model_for(snap, trial, config)
    model.load_state_dict(state["model"])
    return model.eval()


def ranking_pass(model):
    score = scorer(snap, model, "cpu")
    top = np.full((len(users), 20), -1, dtype=np.int32)  # -1 = fewer than 20 candidates left
    s = {"NDCG@10": 0.0, "Recall@10": 0.0, "Recall@20": 0.0}
    hits = np.zeros((len(BUCKETS), 2))  # target hits @10, @20 per popularity bucket
    targets_in = np.zeros(len(BUCKETS))
    slots = np.zeros(len(BUCKETS))  # where the top-10 slots go
    act = np.zeros((len(ACTIVITY), 2))
    item_sum = np.zeros(len(cands)) if model is not None else None
    item_users = 0
    for first in range(0, len(users), 1024):
        batch = users[first:first + 1024]
        scores = score(batch)
        if item_sum is not None and item_users < 50_000:
            item_sum += scores.sum(0)
            item_users += len(batch)
        for row, user in enumerate(batch):
            user = int(user)
            reviewed = position[snap.row("reviewed", user)]
            scores[row, reviewed[reviewed >= 0]] = -np.inf
            ranked = cands[row_topk(scores[row], 20)]
            top[first + row, :len(ranked)] = ranked
            targets = np.asarray(snap.row("targets", user))
            m10, m20 = metrics(ranked, targets, 10), metrics(ranked, targets, 20)
            s["NDCG@10"] += m10["NDCG@10"]
            s["Recall@10"] += m10["Recall@10"]
            s["Recall@20"] += m20["Recall@20"]
            a = next(i for i, (lo, hi) in enumerate(ACTIVITY) if lo <= counts[user] <= hi)
            act[a] += (m10["NDCG@10"], 1)
            tb = item_bucket[targets]
            in10, in20 = np.isin(targets, ranked[:10]), np.isin(targets, ranked)
            for b in range(len(BUCKETS)):
                sel = tb == b
                targets_in[b] += sel.sum()
                hits[b] += (in10[sel].sum(), in20[sel].sum())
            slots += np.bincount(item_bucket[ranked[:10]], minlength=len(BUCKETS))
    n = len(users)
    out = {"all": {k: v / n for k, v in s.items()},
           "target_recall_by_popularity_rank": {
               f"{lo}-{hi if hi < 10 ** 9 else 'end'}": {
                   "targets": int(targets_in[b]), "share_of_targets": targets_in[b] / targets_in.sum(),
                   "Recall@10": hits[b, 0] / max(1, targets_in[b]), "Recall@20": hits[b, 1] / max(1, targets_in[b]),
                   "share_of_top10_slots": slots[b] / slots.sum()}
               for b, (lo, hi) in enumerate(BUCKETS)},
           "top10_mean_log1p_popularity": float(logpop[top[:, :10][top[:, :10] >= 0]].mean()),
           "NDCG@10_by_user_train_reviews": {
               f"{lo}-{hi if hi < 10 ** 9 else 'end'}": {"users": int(act[i, 1]), "NDCG@10": act[i, 0] / max(1, act[i, 1])}
               for i, (lo, hi) in enumerate(ACTIVITY)}}
    if item_sum is not None:
        mean_score = item_sum / item_users
        out["spearman_item_mean_score_vs_popularity"] = spearman(mean_score, pop[cands])
        with torch.no_grad():
            norms = model.item_vectors(torch.as_tensor(cands)).norm(dim=1).numpy()
        out["spearman_item_vector_norm_vs_popularity"] = spearman(norms, pop[cands])
    return out, top


def only(names):
    if len(names) != 1:
        raise SystemExit(f"expected one InfoNCE checkpoint, got {names}")
    return names[0]


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def negative_pass(model, sample):
    """Scores of train positives vs their cached negatives (test snapshot, epoch 1)."""
    pu, pi, ids, kinds = sample
    out = {}
    with torch.no_grad():
        p_all, n_all = [], []
        for first in range(0, len(pu), 65536):
            u = torch.as_tensor(pu[first:first + 65536])
            p_all.append(model(u, torch.as_tensor(pi[first:first + 65536])).numpy())
            n_all.append(model(u[:, None], torch.as_tensor(ids[first:first + 65536].astype(np.int64))).numpy())
    p, n = np.concatenate(p_all), np.concatenate(n_all)
    for kind, name in ((EXPLICIT, "explicit"), (UNKNOWN, "unknown")):
        live = kinds == kind
        gap = (n - p[:, None])[live]
        out[name] = {"pairs": int(live.sum()), "positive_above_negative": float((gap < 0).mean()),
                     "mean_score": float(n[live].mean()), "mean_negative_minus_positive": float(gap.mean()),
                     # share of the BPR gradient (sigmoid(s_n - s_p) per pair, times the sampler weight)
                     "bpr_gradient_mass": float((1 / (1 + np.exp(-gap))).sum()
                                                * (W_EXPLICIT if kind == EXPLICIT else W_UNKNOWN))}
    w = np.where(kinds == EXPLICIT, W_EXPLICIT, np.where(kinds == UNKNOWN, W_UNKNOWN, 0.0))
    q = np.where(w > 0, n / TAU + np.log(np.where(w > 0, w, 1)), -np.inf)
    qp = p / TAU
    top = np.maximum(qp, q.max(1))
    e_p, e_n = np.exp(qp - top), np.exp(q - top[:, None])
    z = e_p + e_n.sum(1)
    out["mean_positive_score"] = float(p.mean())
    out["infonce_tau0.5_softmax"] = {
        "positive": float((e_p / z).mean()),
        "explicit": float((e_n * (kinds == EXPLICIT)).sum(1).__truediv__(z).mean()),
        "unknown": float((e_n * (kinds == UNKNOWN)).sum(1).__truediv__(z).mean())}
    total = out["explicit"]["bpr_gradient_mass"] + out["unknown"]["bpr_gradient_mass"]
    for name in ("explicit", "unknown"):
        out[name]["bpr_gradient_share"] = out[name]["bpr_gradient_mass"] / total
    return out


# ---- training negatives: one fixed sample of train positives of the test snapshot ----
cache = negatives.load(snap, config, 1)
if cache is None:
    raise SystemExit("no precomputed negatives for the test snapshot")
ids, kinds, _ = cache
pu_all, pi_all = negatives.train_positives(snap)
pick = np.sort(np.random.default_rng(0).choice(len(pu_all), min(2_000_000, len(pu_all)), replace=False))
sample = (pu_all[pick], pi_all[pick], np.asarray(ids[pick]), np.asarray(kinds[pick]))
del ids, kinds, pu_all, pi_all, cache
pu, pi, nid, nk = sample
target_items = np.asarray(snap.csr["targets"][1])
report = {"note": "post-hoc diagnosis on the test checkpoints; never used to choose a configuration",
          "users": int(len(users)), "candidates": int(len(cands)), "buckets": BUCKETS,
          "popularity_of": {
              "train_positives": float(logpop[pi].mean()),
              "explicit_negatives": float(logpop[nid[nk == EXPLICIT]].mean()),
              "unknown_negatives": float(logpop[nid[nk == UNKNOWN]].mean()),
              "test_targets": float(logpop[target_items].mean())},
          "share_in_top_1000_popular": {
              "train_positives": float(((rank[pi] > 0) & (rank[pi] <= 1000)).mean()),
              "explicit_negatives": float(((rank[nid[nk == EXPLICIT]] > 0) & (rank[nid[nk == EXPLICIT]] <= 1000)).mean()),
              "unknown_negatives": float(((rank[nid[nk == UNKNOWN]] > 0) & (rank[nid[nk == UNKNOWN]] <= 1000)).mean()),
              "test_targets": float(((rank[target_items] > 0) & (rank[target_items] <= 1000)).mean())},
          "models": {}}
print("popularity of sources", report["popularity_of"], report["share_in_top_1000_popular"], flush=True)
tops = {}
for name in ["popularity", *checkpoints]:
    t0 = time.time()
    model = None if name == "popularity" else load(name, checkpoints[name])
    result, tops[name] = ranking_pass(model)
    if model is not None:
        result["training_negatives"] = negative_pass(model, sample)
    report["models"][name] = result
    print(name, json.dumps(result["all"]), f"{time.time() - t0:.0f}s", flush=True)
    del model

# ---- how similar are the lists, and what does InfoNCE win/lose ----
inf = only([name for name in checkpoints if name.startswith("hybrid-infonce")])
report["top10_overlap_with_infonce"] = {
    name: float(np.mean([len((set(a) & set(b)) - {-1}) for a, b in zip(tops[inf][:, :10], tops[name][:, :10])]) / 10)
    for name in tops if name != inf}
for other in ("hybrid-bpr", "hybrid-bce"):
    only_inf, only_other = [], []
    for row, user in enumerate(users):
        targets = np.asarray(snap.row("targets", int(user)))
        a, b = np.isin(targets, tops[inf][row, :10]), np.isin(targets, tops[other][row, :10])
        only_inf.extend(targets[a & ~b])
        only_other.extend(targets[b & ~a])
    describe = lambda x: {"hits": len(x), "median_popularity_rank": float(np.median(rank[np.asarray(x)])) if x else None,
                          "share_top_100": float(np.mean(rank[np.asarray(x)] <= 100)) if x else None}
    report[f"hits_only_infonce_vs_{other}"] = describe(only_inf)
    report[f"hits_only_{other}_vs_infonce"] = describe(only_other)
report["seconds"] = time.time() - started
with open(out_path, "x", encoding="utf-8") as handle:
    json.dump(report, handle, indent=2)
print("DIAGNOSIS DONE", f"{report['seconds']:.0f}s", flush=True)
