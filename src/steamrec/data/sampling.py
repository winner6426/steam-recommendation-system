"""Keyed, reproducible negative sampler shared by every phase (explicit False + random unknown).

Each draw is seeded from (seed, sampler version, cutoff, epoch, user, positive app_id), so
every model sees exactly the same negatives regardless of batch order or model type.
"""

from collections import OrderedDict

import numpy as np

from steamrec.common import keyed_seed

PAD, EXPLICIT, UNKNOWN = 0, 1, 2


def contains(sorted_values, value):
    at = np.searchsorted(sorted_values, value)
    return at < len(sorted_values) and sorted_values[at] == value


class NegativeSampler:
    def __init__(self, snapshot, config, seed):
        self.snapshot, self.config, self.seed = snapshot, config, seed
        self.candidates = snapshot.candidates[~snapshot.items["cold"][snapshot.candidates]]
        self.cache = OrderedDict()
        self.stats = {"positive_rows": 0, "explicit_draws": 0, "unknown_draws": 0,
                      "no_negative_rows": 0, "short_negative_rows": 0}
        if config["mode"] not in {"mixed", "semantic", "explicit"}:
            raise ValueError("Unknown sampler mode")
        if config["mode"] == "semantic" and snapshot.content is None:
            raise ValueError("Semantic sampler needs frozen content vectors")

    @property
    def width(self):
        return self.config["explicit_count"] + (
            0 if self.config["mode"] == "explicit" else self.config["unknown_count"])

    def semantic_pool(self, positive):
        if positive in self.cache:
            self.cache.move_to_end(positive)
            return self.cache[positive]
        content = self.snapshot.content
        query = np.asarray(content[positive])
        if not np.any(query):
            return np.empty(0, dtype=np.int64)
        # Content vectors are L2-normalized. This is content-only, never future review data.
        similarities = np.asarray(content[self.candidates]) @ query
        order = np.lexsort((self.candidates, -similarities))
        low = int(len(order) * self.config["semantic_low"])
        high = int(len(order) * self.config["semantic_high"])
        pool = self.candidates[order[low:high]]
        self.cache[positive] = pool
        if len(self.cache) > 128:
            self.cache.popitem(last=False)
        return pool

    def sample(self, user, positive, epoch):
        """Fixed-width negatives and loss weights (weight 0 = padding)."""
        ids, kinds = self.draw(user, positive, epoch)
        weights = np.array([0.0, self.config["explicit_weight"], self.config["unknown_weight"]],
                           dtype=np.float32)[kinds]
        return ids, weights

    def draw(self, user, positive, epoch):
        """Fixed-width negatives and their kinds: PAD, EXPLICIT or UNKNOWN (see module constants)."""
        cfg, snap = self.config, self.snapshot
        rng = np.random.default_rng(keyed_seed(
            self.seed, cfg["version"], snap.manifest["cutoff"], epoch,
            int(user), int(snap.items["app_id"][positive])))
        reviewed = snap.row("reviewed", user)
        explicit = snap.row("explicit", user)
        explicit = explicit[snap.items["candidate"][explicit] & ~snap.items["cold"][explicit]]
        explicit_n = min(cfg["explicit_count"], len(explicit))
        negatives = list(rng.choice(explicit, explicit_n, replace=False)) if explicit_n else []
        unknowns = []
        wanted = 0 if cfg["mode"] == "explicit" else cfg["unknown_count"]
        if wanted and cfg["mode"] == "semantic":
            pool = self.semantic_pool(positive)
            pool = pool[~np.isin(pool, reviewed)]
            number = min(int(round(wanted * cfg["semantic_fraction"])), len(pool))
            if number:
                unknowns.extend(rng.choice(pool, number, replace=False).tolist())
        # Rejection sampling: draw from the catalog, skip anything the user already reviewed.
        attempts = 0
        while len(unknowns) < wanted and len(self.candidates) and attempts < 64 * max(1, wanted):
            item = int(self.candidates[rng.integers(len(self.candidates))])
            attempts += 1
            if not contains(reviewed, item) and item not in unknowns:
                unknowns.append(item)
        if len(unknowns) < wanted:
            # User reviewed almost the whole catalog: fall back to the explicit complement.
            pool = self.candidates[~np.isin(self.candidates, reviewed)]
            pool = pool[~np.isin(pool, unknowns)]
            number = min(wanted - len(unknowns), len(pool))
            if number:
                unknowns.extend(rng.choice(pool, number, replace=False).tolist())
        negatives.extend(unknowns)
        self.stats["positive_rows"] += 1
        self.stats["explicit_draws"] += explicit_n
        self.stats["unknown_draws"] += len(unknowns)
        self.stats["no_negative_rows"] += int(not negatives)
        self.stats["short_negative_rows"] += int(len(negatives) < self.width)
        # Pad to a fixed width; a PAD slot has weight 0 and never affects the loss.
        ids = np.zeros(self.width, dtype=np.int64)
        kinds = np.zeros(self.width, dtype=np.int8)
        ids[:len(negatives)] = negatives
        kinds[:explicit_n] = EXPLICIT
        kinds[explicit_n:len(negatives)] = UNKNOWN
        return ids, kinds

    def batch(self, users, positives, epoch):
        ids = np.zeros((len(users), self.width), dtype=np.int64)
        weights = np.zeros_like(ids, dtype=np.float32)
        for j, (user, positive) in enumerate(zip(users, positives)):
            ids[j], weights[j] = self.sample(int(user), int(positive), epoch)
        return ids, weights
