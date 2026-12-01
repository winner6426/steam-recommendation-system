"""Pilot: train trial variants for a few FULL epochs on the validation snapshot and compare.

Used to pick optimizer/learning rate before the locked validation run. Every epoch is a full
pass and every report evaluates all eligible users (no smoke limits), but a pilot is still only
a tuning step on validation: report it as such, never as a main or test result.
Run: python scripts/pilot_trials.py --protocol configs/protocol.yaml \
         --snapshot data/splits/main/validation --trials configs/pilot-lr.yaml --run pilot-lr
"""

import argparse
import json
from pathlib import Path

from steamrec.common import identifier, output_directory, protocol, read_yaml, record
from steamrec.data.snapshot import Snapshot
from steamrec.evaluation.ranking import evaluate
from steamrec.training.engine import check_trial, fit
from steamrec.training.suite import check_snapshot


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--snapshot", required=True)
    parser.add_argument("--trials", required=True, nargs="+")
    parser.add_argument("--run", required=True)
    parser.add_argument("--epochs", type=int, default=1)
    args = parser.parse_args()
    config = protocol(args.protocol)
    trials = []
    for path in args.trials:
        cfg = read_yaml(path)
        trials += [{"architecture": cfg["architecture"], **entry} for entry in cfg["trials"]]
    # Fail on any bad trial now, not after minutes of evaluation or training.
    for trial in trials:
        identifier(trial["name"])
        check_trial(trial)
    if len({t["name"] for t in trials}) != len(trials):
        raise ValueError("Trial names must be unique")
    snapshot = Snapshot(args.snapshot)
    check_snapshot(snapshot, "validation", config, trials)
    reports = output_directory(Path(config["paths"]["reports"]) / identifier(args.run))
    metric = config["evaluation"]["selection_metric"]
    popularity = evaluate(snapshot, None, config)
    record(reports / "popularity.json", {"model": "popularity", "evaluation": popularity})
    rows = [{"trial": "popularity", "epoch": 0, metric: popularity["groups"]["all"][metric]}]
    print(f"[popularity] {metric} {rows[0][metric]:.5f}", flush=True)
    for trial in trials:
        _, entries = fit(snapshot, trial, config, reports / trial["name"], args.epochs, validate=True)
        for entry in entries:
            rows.append({"trial": trial["name"], "epoch": entry["epoch"],
                         metric: entry["evaluation"]["groups"]["all"][metric],
                         "mean_loss": entry["training"]["mean_loss"],
                         "positive_above_negative_rate": entry["training"]["positive_above_negative_rate"],
                         "item_vectors": entry["item_vectors"],
                         "train_seconds": entry["training"]["seconds"],
                         "evaluation_seconds": entry["evaluation"]["seconds"]})
    record(reports / "summary.json", {"stage": "validation pilot (tuning only)", "rows": rows})
    print("\nPILOT SUMMARY (validation tuning only)")
    for row in sorted(rows, key=lambda r: -r[metric]):
        print(json.dumps(row))
    snapshot.close()


if __name__ == "__main__":
    main()
