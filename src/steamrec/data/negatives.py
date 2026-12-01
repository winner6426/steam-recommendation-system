"""Precomputed negatives: the main sampler's draws, materialized once per (snapshot, epoch).

The keyed sampler gives every positive the same negatives regardless of model or batch order,
so its draws can be computed once (in parallel, on CPU) and reused by every trial and rerun.
This is only a cache of `NegativeSampler.draw`: same sampler version, same ids, same weights.
Training falls back to on-the-fly sampling when no matching cache exists.

Layout: <snapshot>/negatives/<key>/epoch-NNN-ids.npy (int32 [positives, width]),
epoch-NNN-kinds.npy (int8, PAD/EXPLICIT/UNKNOWN) and epoch-NNN.json (identity, stats, sha256).
"""

import multiprocessing
import os
import shutil
import time
import uuid
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from steamrec.common import digest, read_json, record, training_seed
from steamrec.data.manifest import fingerprint
from steamrec.data.sampling import EXPLICIT, PAD, UNKNOWN, NegativeSampler
from steamrec.data.snapshot import Snapshot

CHUNK = 100_000


def identity(snapshot, config, epoch):
    """Everything that determines the draws; content matters only to the semantic sampler."""
    sampler = config["sampler"]
    return {"version": 1, "snapshot_hash": digest(snapshot.manifest),
            "content": snapshot.content_manifest if sampler["mode"] == "semantic" else None,
            "sampler": sampler, "seed": training_seed(config), "epoch": int(epoch)}


def location(snapshot, config, epoch):
    key = digest(identity(snapshot, config, epoch))[:16]
    return Path(snapshot.root) / "negatives" / key, f"epoch-{int(epoch):03d}"


def train_positives(snapshot):
    """(user_idx, item_idx) of every True train review, in review_id order (the train order)."""
    table = pq.read_table(snapshot.root / "train.parquet", columns=["user_idx", "item_idx", "label"])
    labels = table.column("label").to_numpy(zero_copy_only=False).astype(bool)
    users = table.column("user_idx").to_numpy(zero_copy_only=False)[labels]
    items = table.column("item_idx").to_numpy(zero_copy_only=False)[labels]
    if len(users) != snapshot.manifest["stats"]["train_positive_rows"]:
        raise ValueError("Train positives disagree with snapshot")
    return users.astype(np.int64), items.astype(np.int64)


def stats_of(kinds, width):
    live = (kinds != PAD).sum(axis=1)
    return {"positive_rows": int(len(kinds)),
            "explicit_draws": int((kinds == EXPLICIT).sum()),
            "unknown_draws": int((kinds == UNKNOWN).sum()),
            "no_negative_rows": int((live == 0).sum()),
            "short_negative_rows": int((live < width).sum())}


_worker = {}


def _init(snapshot_dir, config, epoch, directory):
    snapshot = Snapshot(snapshot_dir)
    _worker.update(
        sampler=NegativeSampler(snapshot, config["sampler"], training_seed(config)), epoch=epoch,
        users=np.load(directory / "positive-users.npy", mmap_mode="r"),
        items=np.load(directory / "positive-items.npy", mmap_mode="r"),
        ids=np.load(directory / "ids.npy", mmap_mode="r+"),
        kinds=np.load(directory / "kinds.npy", mmap_mode="r+"))


def _fill(span):
    first, last = span
    w = _worker
    for j in range(first, last):
        ids, kinds = w["sampler"].draw(int(w["users"][j]), int(w["items"][j]), w["epoch"])
        w["ids"][j], w["kinds"][j] = ids, kinds
    w["ids"].flush()
    w["kinds"].flush()
    return last - first


def generate(snapshot, config, epoch, workers=None, log=print):
    """Materialize one epoch's draws; returns the cache directory. Never overwrites."""
    directory, stem = location(snapshot, config, epoch)
    meta_path = directory / f"{stem}.json"
    if meta_path.exists():
        raise FileExistsError(meta_path)
    directory.mkdir(parents=True, exist_ok=True)
    work = directory / f".partial-{stem}-{uuid.uuid4().hex[:8]}"
    work.mkdir()
    try:
        users, items = train_positives(snapshot)
        np.save(work / "positive-users.npy", users)
        np.save(work / "positive-items.npy", items)
        width = NegativeSampler(snapshot, config["sampler"], training_seed(config)).width
        ids = np.lib.format.open_memmap(work / "ids.npy", mode="w+", dtype=np.int32,
                                        shape=(len(users), width))
        kinds = np.lib.format.open_memmap(work / "kinds.npy", mode="w+", dtype=np.int8,
                                          shape=(len(users), width))
        del ids, kinds
        spans = [(a, min(a + CHUNK, len(users))) for a in range(0, len(users), CHUNK)]
        workers = max(1, workers or os.cpu_count() or 1)
        started, done = time.perf_counter(), 0
        args = (str(snapshot.root), config, int(epoch), work)
        if workers == 1:
            _init(*args)
            results = map(_fill, spans)
        else:
            pool = multiprocessing.get_context("spawn").Pool(workers, _init, args)
            results = pool.imap_unordered(_fill, spans)
        try:
            for count in results:
                done += count
                if log and (done == len(users) or done // CHUNK % 20 == 0):
                    elapsed = time.perf_counter() - started
                    log(f"  epoch {epoch}: {done}/{len(users)} positives, {elapsed:.0f}s")
        finally:
            if workers > 1:
                pool.close()
                pool.join()
            _worker.clear()
        kinds = np.load(work / "kinds.npy")
        ids_path, kinds_path = directory / f"{stem}-ids.npy", directory / f"{stem}-kinds.npy"
        for path in (ids_path, kinds_path):
            if path.exists():
                raise FileExistsError(path)
        os.replace(work / "ids.npy", ids_path)
        os.replace(work / "kinds.npy", kinds_path)
        meta = {"identity": identity(snapshot, config, epoch), "width": width,
                "stats": stats_of(kinds, width), "seconds": time.perf_counter() - started,
                "workers": workers, "files": {p.name: fingerprint(p) for p in (ids_path, kinds_path)}}
        record(meta_path, meta)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return directory


def load(snapshot, config, epoch):
    """Return (ids int32, kinds int8, meta) for this epoch, or None if not precomputed."""
    directory, stem = location(snapshot, config, epoch)
    meta_path = directory / f"{stem}.json"
    if not meta_path.is_file():
        return None
    meta = read_json(meta_path)
    if meta["identity"] != identity(snapshot, config, epoch):
        raise ValueError(f"Negative cache identity mismatch: {meta_path}")
    arrays = []
    for suffix in ("ids", "kinds"):
        path = directory / f"{stem}-{suffix}.npy"
        expected = meta["files"][path.name]
        actual = fingerprint(path)
        if (actual["sha256"], actual["bytes"]) != (expected["sha256"], expected["bytes"]):
            raise ValueError(f"Negative cache changed: {path}")
        arrays.append(np.load(path))
    ids, kinds = arrays
    if ids.shape != kinds.shape or len(ids) != snapshot.manifest["stats"]["train_positive_rows"]:
        raise ValueError("Negative cache shape disagrees with snapshot")
    return ids, kinds, meta
