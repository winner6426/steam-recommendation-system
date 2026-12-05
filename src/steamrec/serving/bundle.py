"""Serving bundle (project.md §7): a versioned export of trained models, separate from checkpoints.

A bundle holds, for one snapshot (normally the test snapshot, trained to T2):
  manifest.json            cutoff, snapshot/config identity, models and their checkpoint identity
  items.parquet            item_idx -> app_id, candidate flag, popularity (train positives to cutoff)
  user_ids.npy             original user_id of every bundle row, ascending (= snapshot user_idx order)
  user_idx.npy             snapshot user_idx of every bundle row
  reviewed_*.npy           CSR per row: games reviewed up to the cutoff (filtered out of the ranking)
  targets_*.npy            CSR per row: positive reviews after the cutoff (the evaluation targets)
  models/<label>/users.npy float16 user vectors per row
  models/<label>/items.npy float32 item vectors for every item_idx, already divided by sqrt(d)

Scores equal the models' own s(u,i) = U[u] . g_i / sqrt(d) (up to float16 rounding of U).
Only users in the bundle get model scores; anyone else gets the popularity ranking.
"""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from steamrec.common import digest, read_json, save_array, training_seed
from steamrec.data.snapshot import Snapshot
from steamrec.training.engine import model_for, training_identity

VERSION = 1
POPULARITY = "popularity"


def file_sha256(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(chunk):
            h.update(block)
    return h.hexdigest()


def load_on_cpu(snapshot, trial, config, path):
    """Like engine.load_model but always on CPU: the trial's config may name a GPU device,
    and the config cannot change without changing the checkpoint's training identity."""
    state = torch.load(path, map_location="cpu", weights_only=False)  # files this pipeline wrote
    if state["identity"] != training_identity(snapshot, trial, config):
        raise ValueError(f"Checkpoint identity mismatch: {path}")
    model = model_for(snapshot, trial, config)
    model.load_state_dict(state["model"])
    return model.eval()


def write_csr(prefix, snapshot, name, users):
    offsets_in, items_in = snapshot.csr[name]
    lengths = np.asarray(offsets_in[users + 1] - offsets_in[users], dtype=np.int64)
    offsets = np.zeros(len(users) + 1, dtype=np.int64)
    np.cumsum(lengths, out=offsets[1:])
    items = np.empty(int(offsets[-1]), dtype=np.int32)
    for first in range(0, len(users), 65536):
        for row, user in enumerate(users[first:first + 65536], start=first):
            items[offsets[row]:offsets[row + 1]] = items_in[offsets_in[user]:offsets_in[user + 1]]
    save_array(f"{prefix}_offsets.npy", offsets)
    save_array(f"{prefix}_items.npy", items)


def export_bundle(snapshot_dir, config, trials, checkpoints, out_dir, users=None, note=None):
    """checkpoints: {label: (trial_name, path)}; users: snapshot user_idx (default: eligible users).

    Every checkpoint must carry the training identity of (this snapshot, its trial, config).
    """
    trials = {t["name"]: t for t in trials}
    snapshot = Snapshot(snapshot_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    if users is None:
        users = np.concatenate(list(snapshot.eligible_users(1 << 16)))
    users = np.unique(np.asarray(users, dtype=np.int64))
    if len(users) == 0 or users[0] < 0 or users[-1] >= snapshot.n_users:
        raise ValueError("Bundle users must be snapshot user_idx values")
    user_ids = pq.read_table(snapshot.root / "users.parquet", columns=["user_id"]).column(0).to_numpy()
    save_array(out / "user_ids.npy", np.asarray(user_ids[users], dtype=np.int64))
    save_array(out / "user_idx.npy", users)
    write_csr(out / "reviewed", snapshot, "reviewed", users)
    write_csr(out / "targets", snapshot, "targets", users)
    items = snapshot.items
    pq.write_table(pa.table({
        "item_idx": np.arange(snapshot.n_items, dtype=np.int64),
        "app_id": np.asarray(items["app_id"], dtype=np.int64),
        "candidate": np.asarray(items["candidate"], dtype=bool),
        "learned": np.asarray(items["embedding_idx"], dtype=np.int64) > 0,
        "popularity": np.asarray(items["popularity"], dtype=np.int64)}), out / "items.parquet")
    models = {}
    for label, (name, path) in checkpoints.items():
        if label == POPULARITY or "/" in label or "\\" in label:
            raise ValueError(f"Invalid model label: {label}")
        trial = trials[name]
        model = load_on_cpu(snapshot, trial, config, path)  # raises on identity mismatch
        directory = out / "models" / label
        directory.mkdir(parents=True)
        with torch.no_grad():
            scale = math.sqrt(model.dimension)
            vectors = model.item_vectors(torch.arange(snapshot.n_items)).numpy() / scale
            save_array(directory / "items.npy", vectors.astype(np.float32))
            rows = np.lib.format.open_memmap(directory / "users.npy", mode="w+", dtype=np.float16,
                                             shape=(len(users), model.dimension))
            for first in range(0, len(users), 1 << 16):
                batch = torch.as_tensor(users[first:first + (1 << 16)])
                rows[first:first + len(batch)] = model.user_vectors(batch).numpy().astype(np.float16)
            rows.flush()
            del rows
        models[label] = {"trial": trial, "checkpoint": Path(path).name,
                         "checkpoint_sha256": file_sha256(path),
                         "training_identity": training_identity(snapshot, trial, config),
                         "dimension": model.dimension}
        del model
    manifest = {"version": VERSION, "stage": snapshot.manifest.get("stage"),
                "cutoff": snapshot.manifest.get("cutoff"), "T1": config["T1"], "T2": config["T2"],
                "snapshot_identity": digest(snapshot.manifest), "config_hash": digest(config),
                "seed": training_seed(config),
                "users": int(len(users)), "items": int(snapshot.n_items),
                "candidates": int(len(snapshot.candidates)), "user_scope": note or "eligible users",
                "models": models}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    snapshot.close()
    return manifest


class Bundle:
    """Read-only view of a bundle; vectors stay memory-mapped on disk."""

    def __init__(self, root):
        self.root = Path(root)
        self.manifest = read_json(self.root / "manifest.json")
        if self.manifest["version"] != VERSION:
            raise ValueError("Unsupported bundle version")
        items = pq.read_table(self.root / "items.parquet").to_pydict()
        self.app_ids = np.asarray(items["app_id"], dtype=np.int64)
        self.popularity = np.asarray(items["popularity"], dtype=np.float64)
        self.candidates = np.flatnonzero(np.asarray(items["candidate"], dtype=bool))
        self.learned = np.asarray(items["learned"], dtype=bool)
        self.item_of_app = {int(a): i for i, a in enumerate(self.app_ids)}
        self.user_ids = np.load(self.root / "user_ids.npy", mmap_mode="r")
        self.csr = {name: (np.load(self.root / f"{name}_offsets.npy", mmap_mode="r"),
                           np.load(self.root / f"{name}_items.npy", mmap_mode="r"))
                    for name in ("reviewed", "targets")}
        self.models = {}
        self._unit_items = {}  # model -> normalised candidate item vectors (onboarding)
        for label in self.manifest["models"]:
            directory = self.root / "models" / label
            self.models[label] = (np.load(directory / "users.npy", mmap_mode="r"),
                                  np.load(directory / "items.npy")[self.candidates])

    @property
    def model_names(self):
        return [*self.manifest["models"], POPULARITY]

    def row(self, user_id):
        """Bundle row of an original user_id, or None."""
        position = int(np.searchsorted(self.user_ids, user_id))
        if position < len(self.user_ids) and int(self.user_ids[position]) == int(user_id):
            return position
        return None

    def items_of(self, name, row):
        offsets, items = self.csr[name]
        return np.asarray(items[offsets[row]:offsets[row + 1]], dtype=np.int64)

    def unit_items(self, model):
        """Candidate item vectors of `model`, L2-normalised (zero rows stay zero), cached."""
        cache = self._unit_items
        if model not in cache:
            items = np.asarray(self.models[model][1], dtype=np.float32)
            norms = np.linalg.norm(items, axis=1, keepdims=True)
            cache[model] = np.divide(items, norms, out=np.zeros_like(items), where=norms > 0)
        return cache[model]

    def similar(self, model, app_ids=(), groups=(), k=20):
        """New-user onboarding: rank candidates by cosine to the games and groups a person picked.

        Item-to-item similarity in the item space of `model` (ID embedding + content for Hybrid);
        the picks are never turned into a trained user vector. `app_ids`: picked games; `groups`:
        lists of app_ids (e.g. the games of one tag), each summarised by its popularity-weighted
        (log1p) mean direction over games with a learned ID. Picked games are never returned.
        Returns (rows, used, ignored): used is `popularity` when no pick has a usable vector;
        ignored lists picked app_ids without one (not a candidate, or neither ID nor content).
        """
        if model not in self.models:
            raise KeyError(model)
        unit = self.unit_items(model)
        position = np.full(len(self.app_ids), -1, dtype=np.int64)
        position[self.candidates] = np.arange(len(self.candidates))
        picked, ignored, queries = [], [], []
        for app in app_ids:
            item = self.item_of_app.get(int(app))
            row = -1 if item is None else int(position[item])
            if row >= 0:
                picked.append(row)
            if row < 0 or not unit[row].any():
                ignored.append(int(app))
            else:
                queries.append(unit[row])
        learned = self.learned[self.candidates]
        for group in groups:
            rows = position[[self.item_of_app[int(a)] for a in group if int(a) in self.item_of_app]]
            rows = rows[(rows >= 0)]
            rows = rows[learned[rows] & unit[rows].any(axis=1)]
            if len(rows):
                direction = (unit[rows] * np.log1p(self.popularity[self.candidates[rows]])[:, None]).sum(axis=0)
                if np.linalg.norm(direction) > 0:
                    queries.append(direction / np.linalg.norm(direction))
        query = np.mean(queries, axis=0) if queries else np.zeros(unit.shape[1], dtype=np.float32)
        if np.linalg.norm(query) > 0:
            scores, used = (unit @ (query / np.linalg.norm(query))).astype(np.float64), model
        else:  # nothing usable picked (or picks that cancel out): the default ranking
            scores, used = self.popularity[self.candidates].astype(np.float64), POPULARITY
        scores[np.asarray(picked, dtype=np.int64)] = -np.inf
        k = min(k, int(np.isfinite(scores).sum()))
        top = np.argpartition(-scores, k - 1)[:k] if k else np.empty(0, dtype=np.int64)
        top = top[np.lexsort((self.candidates[top], -scores[top]))]
        return ([{"item_idx": int(self.candidates[i]), "app_id": int(self.app_ids[self.candidates[i]]),
                  "score": float(scores[i])} for i in top], used, ignored)

    def recommend(self, user_id, model, k, exclude_apps=()):
        """Top-k candidate games for a user, never a game reviewed up to the cutoff.

        Returns (rows, used_model): rows are dicts with item_idx, app_id, score; used_model is
        `popularity` when the user has no vectors in the bundle. `exclude_apps` (app_ids) adds
        games to drop, e.g. reviews up to the cutoff for a user outside the bundle.
        """
        if model not in self.model_names:
            raise KeyError(model)
        row = self.row(user_id)
        used = model if row is not None else POPULARITY
        if used == POPULARITY:
            scores = self.popularity[self.candidates].copy()
        else:
            users, items = self.models[used]
            scores = items @ np.asarray(users[row], dtype=np.float32)
        position = np.full(len(self.app_ids), -1, dtype=np.int64)
        position[self.candidates] = np.arange(len(self.candidates))
        drop = [self.item_of_app[int(a)] for a in exclude_apps if int(a) in self.item_of_app]
        if row is not None:
            drop.extend(self.items_of("reviewed", row).tolist())
        drop = position[np.asarray(drop, dtype=np.int64)] if drop else np.empty(0, dtype=np.int64)
        scores = np.asarray(scores, dtype=np.float64)
        scores[drop[drop >= 0]] = -np.inf
        k = min(k, int(np.isfinite(scores).sum()))
        top = np.argpartition(-scores, k - 1)[:k] if k else np.empty(0, dtype=np.int64)
        top = top[np.lexsort((self.candidates[top], -scores[top]))]  # score desc, then item_idx
        return [{"item_idx": int(self.candidates[i]), "app_id": int(self.app_ids[self.candidates[i]]),
                 "score": float(scores[i])} for i in top], used
