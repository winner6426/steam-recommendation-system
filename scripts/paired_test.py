"""Paired significance tests on the test stage (report only; never selects a configuration).

Per user, from a serving bundle (models of the locked seed-42 test runs; float16 user vectors):
  python scripts/paired_test.py --protocol configs/protocol.yaml \
      --bundle artifacts/bundles/main-test-v1 \
      --pairs hybrid+bpr:hybrid+infonce mf+bce:hybrid+infonce hybrid+bce:hybrid+infonce \
      --official experiments/runs/phase12/test.csv experiments/runs/phase3/test.csv \
      --seed-runs phase3 phase3-seed43 phase3-seed44 \
      --out experiments/runs/paired-main-test-v1.json
Per user, from evaluator files written by a test run (<checkpoints>/<run>/test/<family>.per_user.npz):
  ... --per-user-dir artifacts/checkpoints/<run>/test --pairs ... --out ...

The first pair is the pre-declared primary comparison (A:B reports B minus A); every other pair is
secondary and gets Holm-adjusted p-values per metric. Per-user arrays computed from a bundle are cached
under artifacts/per_user/<bundle name>/ (Git-ignored).
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from steamrec.common import protocol
from steamrec.evaluation.paired import (METRICS, bundle_per_user, holm, paired_seeds, paired_users)
from steamrec.serving.bundle import Bundle


def load_npz(path):
    with np.load(path) as data:
        key = "user_idx" if "user_idx" in data else "row"
        return {"id": data[key].astype(np.int64), **{m: data[m].astype(np.float64) for m in METRICS}}


def from_bundle(bundle_dir, models, ks):
    bundle = Bundle(bundle_dir)
    cache = Path("artifacts/per_user") / Path(bundle_dir).name
    cache.mkdir(parents=True, exist_ok=True)
    out = {}
    for model in models:
        path = cache / f"{model.replace('+', '-')}.npz"
        if not path.is_file():
            started = time.perf_counter()

            def progress(done, total):
                if done % 100_000 < 512 or done == total:
                    print(f"  [{model}] {done}/{total} users, {time.perf_counter() - started:.0f}s", flush=True)
            values = bundle_per_user(bundle, model, ks, progress=progress)
            tmp = path.with_suffix(".tmp.npz")
            np.savez(tmp, row=values["row"].astype(np.int32),
                     **{m: values[m].astype(np.float32) for m in METRICS})
            tmp.replace(path)
        out[model] = load_npz(path)
        if len(out[model]["id"]) != len(bundle.user_ids):
            raise ValueError(f"Cached per-user file does not cover the bundle: {path}")
    return out, bundle.manifest


def official_means(paths):
    rows = {}
    for path in paths:
        with open(path, encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                rows[row["model"]] = {m: float(row[m]) for m in METRICS}
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--bundle")
    source.add_argument("--per-user-dir")
    parser.add_argument("--pairs", required=True, nargs="+", help="A:B, reports B minus A; first is primary")
    parser.add_argument("--official", nargs="*", default=[], help="test.csv files to check the means against")
    parser.add_argument("--seed-runs", nargs="*", default=[], help="runs with test.csv, one per seed")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    config = protocol(args.protocol)
    pairs = [tuple(p.split(":")) for p in args.pairs]
    if any(len(p) != 2 for p in pairs) or len(set(pairs)) != len(pairs):
        parser.error("--pairs must be distinct A:B entries")
    models = sorted({m for p in pairs for m in p})
    out_path = Path(args.out)
    if out_path.exists():
        parser.error(f"{out_path} exists; reports are never overwritten")

    if args.bundle:
        per_user, manifest = from_bundle(args.bundle, models, config["evaluation"]["ks"])
        source = {"bundle": args.bundle, "cutoff": manifest["cutoff"], "snapshot_identity": manifest["snapshot_identity"],
                  "models": {m: manifest["models"][m]["trial"]["name"] for m in models if m in manifest["models"]},
                  "note": "per-user metrics recomputed from the bundle (float16 user vectors)"}
    else:
        per_user = {m: load_npz(Path(args.per_user_dir) / f"{m.replace('+', '-')}.per_user.npz") for m in models}
        source = {"per_user_dir": args.per_user_dir, "note": "per-user metrics written by the evaluator"}
    reference = per_user[models[0]]["id"]
    for m in models:
        if not np.array_equal(per_user[m]["id"], reference):
            raise ValueError(f"{m} was evaluated on other users than {models[0]}")

    report = {"version": 1, "stage": "test", "source": source, "users": int(len(reference)),
              "primary": f"{pairs[0][1]} minus {pairs[0][0]}", "primary_metric": config["evaluation"]["selection_metric"],
              "means": {m: {k: float(per_user[m][k].mean()) for k in METRICS} for m in models}}
    if args.official:
        official = official_means(args.official)
        report["official_check"] = {m: {k: report["means"][m][k] - official[m][k] for k in METRICS}
                                    for m in models if m in official}
    comparisons = {}
    for a, b in pairs:
        comparisons[f"{b} minus {a}"] = {k: paired_users(per_user[a][k], per_user[b][k], args.bootstrap)
                                        for k in METRICS}
    secondary = list(comparisons)[1:]
    for k in METRICS:
        adjusted = holm([comparisons[name][k]["wilcoxon_pvalue"] for name in secondary]) if secondary else []
        for name, p in zip(secondary, adjusted):
            comparisons[name][k]["wilcoxon_pvalue_holm"] = p
    report["per_user"] = comparisons

    if args.seed_runs:
        reports_dir = Path(config["paths"]["reports"])
        seeds = [official_means([reports_dir / run / "test.csv"]) for run in args.seed_runs]
        report["per_seed"] = {"runs": args.seed_runs, "comparisons": {
            f"{b} minus {a}": {k: paired_seeds([s[a][k] for s in seeds], [s[b][k] for s in seeds]) for k in METRICS}
            for a, b in pairs if all(a in s and b in s for s in seeds)}}

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)
    for name, values in comparisons.items():
        print(name)
        for k, v in values.items():
            print(f"  {k}: diff {v['mean_difference']:+.5f} CI [{v['bootstrap_ci'][0]:+.5f}, {v['bootstrap_ci'][1]:+.5f}] "
                  f"wilcoxon p={v['wilcoxon_pvalue']:.2e} t p={v['t_pvalue']:.2e} "
                  f"wins {v['wins_b']}/{v['wins_a']} ties {v['ties']}")


if __name__ == "__main__":
    main()
