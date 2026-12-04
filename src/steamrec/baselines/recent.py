"""Time-aware popularity baselines (project.md section 8: strong baselines before claiming gains).

Every score uses only the snapshot's own train reviews (all dated <= its cutoff): the True rows of
train.parquet, dated through their review_id in the preprocess database. No later review is read.

  window W days : score_i = #train True reviews of i dated in (cutoff - W, cutoff]
  decay  H days : score_i = sum over train True reviews of i of 0.5 ** (age_days / H)
Ties (e.g. no review in the window) are broken by all-time train popularity, then by item_idx in the
evaluator. Settings are chosen on validation only (scripts/run_baselines.py).
"""

from datetime import date

import duckdb
import numpy as np
import pyarrow.parquet as pq


def check_setting(setting):
    kind, days = setting.get("kind"), setting.get("days")
    if kind not in ("window", "decay") or isinstance(days, bool) or not isinstance(days, (int, float)) or days <= 0:
        raise ValueError(f"Invalid recent-popularity setting: {setting}")
    return kind, float(days)


def dated_positives(snapshot, database):
    """(item_idx, age_days) of every train True review of the snapshot."""
    cutoff = date.fromisoformat(snapshot.manifest["cutoff"])
    train = pq.read_table(snapshot.root / "train.parquet", columns=["item_idx", "label", "review_id"])
    labels = train.column("label").to_numpy(zero_copy_only=False).astype(bool)
    items = train.column("item_idx").to_numpy()[labels].astype(np.int64)
    reviews = train.column("review_id").to_numpy()[labels].astype(np.int64)
    with duckdb.connect(str(database), read_only=True) as con:
        rows = con.execute("""SELECT review_id, datediff('day', date, CAST(? AS DATE)) AS age
                              FROM interactions WHERE is_recommended AND date <= CAST(? AS DATE)""",
                           [cutoff.isoformat(), cutoff.isoformat()]).fetchnumpy()
    order = np.argsort(rows["review_id"])
    known, ages = np.asarray(rows["review_id"], dtype=np.int64)[order], np.asarray(rows["age"], dtype=np.int64)[order]
    at = np.searchsorted(known, reviews).clip(max=len(known) - 1)
    if len(reviews) and not np.array_equal(known[at], reviews):
        raise ValueError("Some train True reviews are missing from the database (or dated after the cutoff)")
    age = ages[at]
    if len(age) and age.min() < 0:
        raise ValueError("A train review is dated after the cutoff")
    return items, age


def recent_scores(snapshot, setting, positives):
    """Per-item_idx scores for one setting; all-time popularity breaks ties."""
    kind, days = check_setting(setting)
    items, age = positives
    if kind == "window":
        weight = (age < days).astype(np.float64)
    else:
        weight = np.power(0.5, age / days)
    recent = np.bincount(items, weights=weight, minlength=snapshot.n_items)
    popularity = snapshot.items["popularity"].astype(np.float64)
    if kind == "window":  # integer counts: all-time popularity only orders equal counts
        return recent + popularity / (popularity.max() + 1.0)
    return recent + 1e-9 * popularity / (popularity.max() + 1.0)


def setting_name(setting):
    kind, days = check_setting(setting)
    return f"recent-{kind}-{days:g}d"
