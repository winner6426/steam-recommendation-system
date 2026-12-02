"""Train loop shared by MF and Hybrid (Phase 1, 2 and 3).

One epoch = one pass over EVERY retained train review of the snapshot, in review_id order,
in batches of `batch_size`. Per batch:
  BCE: score all True/False reviews in the batch + sampled unknown negatives of each positive.
  BPR: pair each True review with its sampled negatives (explicit False + unknown).
  InfoNCE (Phase 3): each True review against ALL its sampled negatives at once (same sampler and
  count as BPR), with temperature and per-source weights w_n from the trial.
  Optional `batch_negatives` (BPR and InfoNCE, Phase 3 ablation by negative source): the other True
  reviews' games of the same batch are added as negatives, minus every game the user has a True train
  review for (no future data, no false negatives among known positives). They follow the popularity of
  train positives, unlike the uniform unknowns; InfoNCE may correct that with `logq` (alpha):
  q = s/tau - alpha * log p_i, p_i = share of train True reviews of game i at the cutoff.
Then backprop, clip, SGD step. After each epoch (validation stage) the full-catalog evaluator
runs on all eligible users so the best epoch can be chosen.

Negatives come from the precomputed cache (data/negatives.py, scripts/prepare_negatives.py)
when one matches the snapshot/sampler/seed/epoch; otherwise the same keyed sampler runs on the
fly. Both give identical negatives; the cache only removes the per-row Python sampling cost.
"""

import math
import time
from pathlib import Path
import uuid

import numpy as np
import pyarrow.parquet as pq
import torch

from steamrec.common import (digest, output_directory, read_json, record, record_or_verify,
                             runtime, training_seed)
from steamrec.data import negatives
from steamrec.data.sampling import NegativeSampler
from steamrec.evaluation.ranking import evaluate
from steamrec.losses.objectives import bpr, infonce, weighted_bce
from steamrec.models.hybrid import Hybrid
from steamrec.models.matrix_factorization import MF

OBJECTIVES = {"bce", "bpr", "infonce"}
NEGATIVE_SOURCES = ("explicit", "unknown")


def setting(trial, config, key):
    """A trial may override an execution hyperparameter (e.g. learning_rate); else protocol value."""
    return trial.get(key, config["execution"][key])


def model_for(snapshot, trial, config):
    dimension = setting(trial, config, "embedding_dimension")
    if trial["architecture"] == "mf":
        model = MF(snapshot, dimension)
    elif trial["architecture"] == "hybrid":
        model = Hybrid(snapshot, dimension, trial.get("id_dropout", 0.0),
                       trial.get("unseen_weight", 1.0))
    else:
        raise ValueError("Unknown model architecture")
    if trial["objective"] not in OBJECTIVES:
        raise ValueError(f"Unknown objective: {trial['objective']}")
    model.objective = trial["objective"]
    return model


OPTIMIZERS = {"sgd", "adagrad"}


def check_trial(trial):
    """Reject a bad trial before any expensive work (shared by the suite and the pilots)."""
    if trial["objective"] not in OBJECTIVES:
        raise ValueError(f"Unknown objective: {trial['objective']}")
    if trial.get("optimizer", "sgd") not in OPTIMIZERS:
        raise ValueError(f"Unknown optimizer: {trial['optimizer']}")
    if trial["objective"] == "infonce":
        temperature = trial.get("temperature")
        if isinstance(temperature, bool) or not isinstance(temperature, (int, float))                 or not 0 < temperature < math.inf:
            raise ValueError("infonce trials need a positive temperature")
        weights = trial.get("infonce_weights", {})
        if not isinstance(weights, dict) or set(weights) - set(NEGATIVE_SOURCES) or any(
                isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v < math.inf
                for v in weights.values()):
            raise ValueError(f"infonce_weights must map {NEGATIVE_SOURCES} to weights >= 0")
    elif "temperature" in trial or "infonce_weights" in trial or "logq" in trial:
        raise ValueError("temperature/infonce_weights/logq only apply to infonce trials")
    if "batch_negatives" in trial:
        if trial["objective"] not in ("bpr", "infonce") or not isinstance(trial["batch_negatives"], bool):
            raise ValueError("batch_negatives must be true/false and needs a bpr or infonce trial")
    for key in ("batch_negative_weight", "logq"):
        if key in trial:
            value = trial[key]
            if not trial.get("batch_negatives"):
                raise ValueError(f"{key} needs batch_negatives: true")
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value < math.inf                     or (key == "batch_negative_weight" and value == 0):
                raise ValueError(f"{key} must be a finite number (>= 0; weight > 0)")
    epochs = trial.get("epochs")
    if epochs is not None and (isinstance(epochs, bool) or not isinstance(epochs, int) or epochs <= 0):
        raise ValueError("Trial epochs must be a positive integer")
    rate = trial.get("projection_learning_rate")
    if rate is not None:
        if trial["architecture"] != "hybrid":
            raise ValueError("projection_learning_rate only applies to hybrid trials")
        if isinstance(rate, bool) or not isinstance(rate, (int, float)) or not 0 < rate < math.inf:
            raise ValueError("projection_learning_rate must be a positive number")


def make_optimizer(model, trial, config):
    """Trial key `optimizer` (default sgd, the original choice). Both accept sparse embedding grads.

    Adagrad scales each row's step by its own gradient history, so rarely seen users (most of the
    sparse matrix) still move while popular games do not explode; it keeps one extra float per weight.

    Hybrid trial key `projection_learning_rate` (default: same lr) is for W alone. W is dense and
    shared by every game, so it is updated in every batch while an embedding row moves only when seen.
    """
    check_trial(trial)
    name = trial.get("optimizer", "sgd")
    lr = setting(trial, config, "learning_rate")
    parameters = model.parameters()
    if trial.get("projection_learning_rate") is not None:
        projection = list(model.projection.parameters())
        own = {id(p) for p in projection}
        parameters = [{"params": [p for p in model.parameters() if id(p) not in own]},
                      {"params": projection, "lr": trial["projection_learning_rate"]}]
    if name == "sgd":
        return torch.optim.SGD(parameters, lr=lr)
    if name == "adagrad":
        return torch.optim.Adagrad(parameters, lr=lr, foreach=False)
    raise ValueError(f"Unknown optimizer: {name}")


@torch.no_grad()
def item_vector_stats(snapshot, model):
    """Size of the ID part V[i] and the content part W c_i over the candidate games.

    Diagnostic only (never used for training or selection): shows whether one branch drowns
    the other. `content_shared_ratio` near 1 means W c_i is almost the same vector for all games.
    """
    items = torch.as_tensor(snapshot.candidates, dtype=torch.long, device=model.item_lookup.device)
    rows = model.item_lookup[items]
    learned = rows != 0
    stats = {"learned_games": int(learned.sum()), "unseen_games": int((~learned).sum())}

    def mean_norm(vectors):
        return float(vectors.norm(dim=1).mean()) if len(vectors) else 0.0

    stats["id_norm_learned"] = mean_norm(model.ids(rows[learned]))
    if hasattr(model, "projection"):
        content = model.projection(model.content[items])
        stats["content_norm_learned"] = mean_norm(content[learned])
        stats["content_norm_unseen_used"] = mean_norm(content[~learned]) * model.unseen_weight
        size = mean_norm(content)
        stats["content_shared_ratio"] = float(content.mean(dim=0).norm()) / size if size else 0.0
    return stats


def training_identity(snapshot, trial, config):
    """Hash of everything that determines a training run: data snapshot, content, trial, protocol."""
    return digest({"snapshot": snapshot.manifest, "content": snapshot.content_manifest,
                   "trial": trial, "protocol": config})


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)


def clip_gradients(parameters, limit):
    # torch.nn.utils.clip_grad_norm_ does not support sparse embedding gradients.
    if limit <= 0:
        return
    gradients = []
    for parameter in parameters:
        if parameter.grad is None:
            continue
        if parameter.grad.is_sparse:
            parameter.grad = parameter.grad.coalesce()
            gradients.append(parameter.grad.values())
        else:
            gradients.append(parameter.grad)
    if not gradients:
        return
    squared = sum(g.detach().float().square().sum() for g in gradients)
    factor = (limit / (squared.sqrt() + 1e-12)).clamp(max=1)
    for gradient in gradients:
        gradient.mul_(factor)


def infonce_weights(weights, trial, sampler):
    """w_n of each negative slot: the trial's weight for its source (explicit False / unknown).

    The sampler marks the source by its own weight (explicit_weight / unknown_weight, 0 = padding).
    Without `infonce_weights` the sampler weights are used as they are.
    """
    chosen = {**{k: sampler[f"{k}_weight"] for k in NEGATIVE_SOURCES}, **trial.get("infonce_weights", {})}
    if sampler["explicit_weight"] == sampler["unknown_weight"]:
        if chosen["explicit"] != chosen["unknown"]:
            raise ValueError("Sampler weights do not tell explicit and unknown negatives apart")
        return torch.where(weights > 0, torch.full_like(weights, chosen["explicit"]), weights * 0)
    out = torch.zeros_like(weights)
    for source in NEGATIVE_SOURCES:
        out = torch.where((weights > 0) & (weights == sampler[f"{source}_weight"]),
                          torch.full_like(weights, chosen[source]), out)
    if bool(((weights > 0) & (weights != sampler["explicit_weight"])
             & (weights != sampler["unknown_weight"])).any()):
        raise ValueError("Negative weight matches neither sampler source")
    return out


class BatchNegatives:
    """Train True reviews of a snapshot, for filtering in-batch negatives and the logQ correction.

    Built from the train reviews of this snapshot only (all before its cutoff).
    """

    def __init__(self, data, n_items, device):
        users, items = data.users[data.labels], data.items[data.labels]
        self.n_items = n_items
        self.keys = torch.as_tensor(np.unique(users * n_items + items), dtype=torch.long, device=device)
        counts = np.bincount(items, minlength=n_items).astype(np.float64)
        share = counts / max(1.0, counts.sum())
        # A game in a batch column always has >= 1 train True review, so its log share is finite.
        self.log_share = torch.as_tensor(np.log(np.maximum(share, 1e-12)), dtype=torch.float32, device=device)

    def is_positive(self, users, items):
        """Broadcast users x items -> bool: the user has a True train review for that game."""
        keys = users * self.n_items + items
        at = torch.searchsorted(self.keys, keys.reshape(-1)).clamp(max=len(self.keys) - 1)
        return (self.keys[at] == keys.reshape(-1)).reshape(keys.shape)


def batch_columns(model, pu, pi, trial, temperature, context):
    """Scores [P, P] of every positive's user against all positive games of the batch and their weights.

    A slot is dropped (weight 0) where the user has a True train review for that game, including its own.
    With logq (InfoNCE) the score is lowered by tau * alpha * log p_i so q = s/tau - alpha log p_i.
    """
    scores = model.score_matrix(pu, pi)
    keep = ~context.is_positive(pu[:, None], pi[None, :])
    weights = keep.float() * trial.get("batch_negative_weight", 1.0)
    if trial.get("logq"):
        scores = scores - temperature * trial["logq"] * context.log_share[pi][None, :]
    return scores, weights


def step_loss(model, batch, negative_ids, negative_weights, trial, config, context=None):
    """negative_ids/weights: [positives in batch, width], aligned with the batch's True rows.

    context: BatchNegatives, required when the trial sets batch_negatives.
    """
    device = config["execution"]["device"]
    s = config["sampler"]
    labels_np = batch["label"]
    all_users_np = batch["user_idx"]
    all_items_np = batch["item_idx"]
    pos_users_np = all_users_np[labels_np]
    pos_items_np = all_items_np[labels_np]
    n = torch.as_tensor(negative_ids, dtype=torch.long, device=device)
    w = torch.as_tensor(negative_weights, dtype=torch.float32, device=device)
    pu = torch.as_tensor(pos_users_np, dtype=torch.long, device=device)
    pi = torch.as_tensor(pos_items_np, dtype=torch.long, device=device)
    if trial["objective"] == "bce":
        users = torch.as_tensor(all_users_np, dtype=torch.long, device=device)
        items = torch.as_tensor(all_items_np, dtype=torch.long, device=device)
        labels = torch.as_tensor(labels_np, dtype=torch.float32, device=device)
        logits = model(users, items)
        # True reviews weight 1; real False reviews weight explicit_weight.
        weights = torch.where(labels > 0, torch.ones_like(labels),
                              torch.full_like(labels, s["explicit_weight"]))
        # False reviews are already in this batch as rows, so only ADD the sampled unknowns.
        unknown = w == s["unknown_weight"]
        touched_users, touched_items = [users], [items]
        if unknown.any():
            unknown_users = pu[:, None].expand_as(n)[unknown]
            unknown_items = n[unknown]
            logits = torch.cat((logits, model(unknown_users, unknown_items)))
            labels = torch.cat((labels, torch.zeros_like(w[unknown])))
            weights = torch.cat((weights, w[unknown]))
            touched_users.append(unknown_users)
            touched_items.append(unknown_items)
        loss = weighted_bce(logits, labels, weights)
        with torch.no_grad():
            pos = model(pu, pi) if len(pu) else None
            neg = model(pu[:, None].expand_as(n), n) if len(pu) else None
    else:
        if len(pu) == 0 or not (w > 0).any():
            return None, {"pairs": 0, "positive_above_negative": 0}
        pos = model(pu, pi)
        neg = model(pu[:, None].expand_as(n), n)
        loss_neg, loss_w = neg, (w if trial["objective"] == "bpr" else infonce_weights(w, trial, s))
        if trial.get("batch_negatives"):
            if context is None:
                raise ValueError("batch_negatives needs the train positives context")
            extra, extra_w = batch_columns(model, pu, pi, trial, trial.get("temperature", 1.0), context)
            loss_neg, loss_w = torch.cat((neg, extra), 1), torch.cat((loss_w, extra_w), 1)
        if trial["objective"] == "bpr":
            loss = bpr(pos, loss_neg, loss_w)
        else:
            loss = infonce(pos, loss_neg, loss_w, trial["temperature"])
        touched_users, touched_items = [pu], [pi, n[w > 0]]
    diagnostics = {"pairs": 0, "positive_above_negative": 0}
    if pos is not None:
        live = w > 0
        diagnostics = {"pairs": int(live.sum()),
                       "positive_above_negative": int(((pos.detach()[:, None] > neg.detach()) & live).sum())}
    l2 = setting(trial, config, "l2")
    loss = loss + l2 * model.regularization(torch.cat(touched_users),
                                            torch.cat([x.reshape(-1) for x in touched_items]))
    return loss, diagnostics


class TrainData:
    """Every retained train review of a snapshot, in review_id order, held in RAM once per fit."""

    def __init__(self, snapshot):
        table = pq.read_table(snapshot.root / "train.parquet",
                              columns=["user_idx", "item_idx", "label", "review_id"])
        if table.num_rows != snapshot.manifest["stats"]["train_rows"]:
            raise ValueError("Train Parquet row count disagrees with snapshot")
        column = lambda name: table.column(name).to_numpy(zero_copy_only=False)
        if np.any(np.diff(column("review_id")) <= 0):
            raise ValueError("Train reviews duplicated or out of order")
        self.users = column("user_idx").astype(np.int64)
        self.items = column("item_idx").astype(np.int64)
        self.labels = column("label").astype(bool)
        self.rows = len(self.labels)


def train_epoch(snapshot, model, optimizer, trial, config, epoch, max_batches=None, log_every=2000,
                data=None):
    model.train()
    data = data if data is not None else TrainData(snapshot)
    s = config["sampler"]
    cached = negatives.load(snapshot, config, epoch)
    if cached is None:
        print(f"  [{trial['name']}] epoch {epoch}: no precomputed negatives, sampling on the fly "
              "(slow; see scripts/prepare_negatives.py)", flush=True)
        sampler = NegativeSampler(snapshot, s, training_seed(config))
        sampler_stats = sampler.stats
    else:
        cached_ids, cached_kinds, _ = cached
        weight_of = np.array([0.0, s["explicit_weight"], s["unknown_weight"]], dtype=np.float32)
        sampler_stats = dict.fromkeys(("positive_rows", "explicit_draws", "unknown_draws",
                                       "no_negative_rows", "short_negative_rows"), 0)
    sums = {"loss_sum": 0.0, "steps": 0, "review_rows": 0, "positive_rows": 0, "false_rows": 0,
            "batches": 0, "pairs": 0, "positive_above_negative": 0, "seconds": 0.0,
            "negatives": "on-the-fly" if cached is None else "precomputed"}
    context = (BatchNegatives(data, snapshot.n_items, config["execution"]["device"])
               if trial.get("batch_negatives") else None)
    started = time.perf_counter()
    size = setting(trial, config, "batch_size")
    positive_at = 0
    for first in range(0, data.rows, size):
        last = min(first + size, data.rows)
        batch = {"user_idx": data.users[first:last], "item_idx": data.items[first:last],
                 "label": data.labels[first:last]}
        positives = int(np.count_nonzero(batch["label"]))
        if cached is None:
            negative_ids, negative_weights = sampler.batch(
                batch["user_idx"][batch["label"]], batch["item_idx"][batch["label"]], epoch)
        else:
            negative_ids = cached_ids[positive_at:positive_at + positives]
            kinds = cached_kinds[positive_at:positive_at + positives]
            negative_weights = weight_of[kinds]
            for key, value in negatives.stats_of(kinds, kinds.shape[1]).items():
                sampler_stats[key] += value
        positive_at += positives
        optimizer.zero_grad(set_to_none=True)
        loss, diagnostics = step_loss(model, batch, negative_ids, negative_weights, trial, config, context)
        if loss is not None:
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            loss.backward()
            clip_gradients(model.parameters(), config["execution"]["max_grad_norm"])
            optimizer.step()
            sums["loss_sum"] += float(loss.detach())
            sums["steps"] += 1
        sums["review_rows"] += last - first
        sums["positive_rows"] += positives
        sums["false_rows"] += last - first - positives
        sums["batches"] += 1
        for key, value in diagnostics.items():
            sums[key] += value
        if log_every and sums["batches"] % log_every == 0:
            elapsed = time.perf_counter() - started
            print(f"  [{trial['name']}] epoch {epoch} batch {sums['batches']} "
                  f"loss {sums['loss_sum'] / max(1, sums['steps']):.4f} {elapsed:.0f}s", flush=True)
        if max_batches is not None and sums["batches"] >= max_batches:
            break
    sums["seconds"] = time.perf_counter() - started
    sums["sampler"] = dict(sampler_stats)
    sums["mean_loss"] = sums["loss_sum"] / max(1, sums["steps"])
    sums["positive_above_negative_rate"] = sums["positive_above_negative"] / max(1, sums["pairs"])
    return sums


def check_full_pass(snapshot, sums):
    stats = snapshot.manifest["stats"]
    if (sums["review_rows"] != stats["train_rows"] or sums["positive_rows"] != stats["train_positive_rows"]
            or sums["false_rows"] != stats["train_false_rows"]):
        raise ValueError("Training did not visit every retained True/False review")


def finished_reports(snapshot, trial, config, report_dir, epochs, smoke=None):
    """Reports of a trial that already completed all `epochs` (same identity/scope), else None."""
    paths = [Path(report_dir) / f"epoch-{epoch:03d}.json" for epoch in range(1, epochs + 1)]
    if not all(path.is_file() for path in paths):
        return None
    reports = [read_json(path) for path in paths]
    identity = training_identity(snapshot, trial, config)
    scope = "smoke" if smoke else snapshot.manifest["scope"]
    if any(r["identity"] != identity or r["scope"] != scope for r in reports):
        raise ValueError(f"Existing reports belong to a different run: {report_dir}")
    return reports


def save_resume_state(path, model, optimizer, reports, identity, epochs, smoke):
    """Replace the epoch-boundary state atomically (needs room for the old and the new file)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    for stale in path.parent.glob(path.name + ".partial-*"):  # left by an interrupted save
        stale.unlink()
    state = {"version": 1, "identity": identity, "epochs": epochs, "smoke": smoke,
             "reports": reports, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
             "cpu_rng": torch.get_rng_state(),
             "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}
    partial = path.with_name(path.name + ".partial-" + uuid.uuid4().hex)
    with partial.open("xb") as handle:
        torch.save(state, handle)
    partial.replace(path)


def load_resume_state(path, model, optimizer, identity, epochs, smoke):
    """Restore weights, optimizer and RNG (ID dropout); return the reports of the finished epochs."""
    state = torch.load(path, map_location="cpu", weights_only=False)  # only files this pipeline wrote
    if (state["identity"], state["epochs"], state["smoke"]) != (identity, epochs, smoke):
        raise ValueError(f"Resume state belongs to a different run: {path}")
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["cpu_rng"])
    if state["cuda_rng"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    return state["reports"]


def fit(snapshot, trial, config, report_dir, epochs, validate=True, checkpoint=None, smoke=None,
        resume=None):
    """Train `epochs` full passes; write one small JSON report per epoch.

    smoke = {"batches": N, "users": M} limits work for a quick check; such reports are
    marked scope "smoke" and must never be presented as main results.
    resume = path of an epoch-boundary state: written after every epoch and, if it already exists,
    training continues after its last finished epoch. The caller deletes it once results are saved.
    Returns (model, reports).
    """
    if not isinstance(epochs, int) or isinstance(epochs, bool) or epochs <= 0:
        raise ValueError("epochs must be a positive integer")
    if resume is None:
        report_dir = output_directory(report_dir)
    else:
        report_dir = Path(report_dir)
        report_dir.mkdir(parents=True, exist_ok=True)
        if not Path(resume).is_file() and any(report_dir.glob("epoch-*.json")):
            raise ValueError(f"Reports exist but the resume state is missing: {report_dir}")
    set_seed(training_seed(config))
    device = config["execution"]["device"]
    model = model_for(snapshot, trial, config).to(device)
    optimizer = make_optimizer(model, trial, config)
    identity = training_identity(snapshot, trial, config)
    reports = []
    if resume is not None and Path(resume).is_file():
        reports = load_resume_state(resume, model, optimizer, identity, epochs, smoke)
        for done in reports:  # the state is saved before its report file, so fill in a missing one
            record_or_verify(report_dir / f"epoch-{done['epoch']:03d}.json", done)
        print(f"[{trial['name']}] resumed after epoch {len(reports)}/{epochs}", flush=True)
    data = TrainData(snapshot) if len(reports) < epochs else None
    for epoch in range(len(reports) + 1, epochs + 1):
        sums = train_epoch(snapshot, model, optimizer, trial, config, epoch,
                           max_batches=smoke["batches"] if smoke else None, data=data)
        if smoke is None:
            check_full_pass(snapshot, sums)
        evaluation = (evaluate(snapshot, model, config, max_users=smoke["users"] if smoke else None)
                      if validate else None)
        report = {"epoch": epoch, "trial": trial, "identity": identity, "seed": training_seed(config),
                  "scope": "smoke" if smoke else snapshot.manifest["scope"],
                  "stage": snapshot.manifest["stage"], "snapshot_hash": digest(snapshot.manifest),
                  "training": sums, "item_vectors": item_vector_stats(snapshot, model),
                  "evaluation": evaluation, "runtime": runtime()}
        reports.append(report)
        if resume is not None:
            save_resume_state(resume, model, optimizer, reports, identity, epochs, smoke)
        record(report_dir / f"epoch-{epoch:03d}.json", report)
        metric = config["evaluation"]["selection_metric"]
        shown = f" {metric} {evaluation['groups']['all'][metric]:.5f}" if evaluation else ""
        print(f"[{trial['name']}] epoch {epoch}/{epochs} loss {sums['mean_loss']:.4f} "
              f"pos>neg {sums['positive_above_negative_rate']:.3f}{shown}", flush=True)
    # On resume the checkpoint may already be there: same identity, written after the final state.
    if checkpoint is not None and not (resume is not None and Path(checkpoint).is_file()):
        save_model(checkpoint, model, identity, trial, epochs)
    return model, reports


def save_model(path, model, identity, trial, epochs):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {"version": 1, "identity": identity, "trial": trial, "epochs": epochs,
             "model": model.state_dict()}
    partial = path.with_name(path.name + ".partial-" + uuid.uuid4().hex)
    with partial.open("xb") as handle:
        torch.save(state, handle)
    partial.rename(path)


def load_model(snapshot, trial, config, path):
    """Only load checkpoints this pipeline wrote (torch.load unpickles)."""
    model = model_for(snapshot, trial, config).to(config["execution"]["device"])
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state["identity"] != training_identity(snapshot, trial, config):
        raise ValueError("Checkpoint identity mismatch")
    model.load_state_dict(state["model"])
    model.eval()
    return model


def estimate(snapshot, trial, config):
    """Static lower bound on memory; measure real time/RSS with scripts/estimate_resources.py."""
    dimension = setting(trial, config, "embedding_dimension")
    parameters = (snapshot.n_users + snapshot.n_learned_items + 1) * dimension
    content_bytes = 0
    if trial["architecture"] == "hybrid":
        if snapshot.content is None:
            raise ValueError("Build content before estimating Hybrid")
        parameters += dimension * snapshot.content.shape[1]
        content_bytes = snapshot.content.nbytes
    batches = math.ceil(snapshot.manifest["stats"]["train_rows"] / setting(trial, config, "batch_size"))
    optimizer = trial.get("optimizer", "sgd")
    return {"parameters": parameters, "weight_bytes": parameters * 4,
            "optimizer_state_bytes": parameters * 4 if optimizer == "adagrad" else 0,
            "frozen_content_bytes": content_bytes, "batches_per_epoch": batches,
            "checkpoint_bytes_lower_bound": parameters * 4,
            "optimizer": optimizer + "; touched-row L2"}
