"""Time-aware popularity baselines: validation chooses the setting, test reports it once.

  python scripts/run_baselines.py validation --protocol configs/protocol.yaml \
      --settings configs/baselines-recent.yaml --run baseline-recent --snapshot data/splits/main/validation
  python scripts/run_baselines.py test --protocol configs/protocol.yaml \
      --settings configs/baselines-recent.yaml --run baseline-recent --snapshot data/splits/main/test \
      --validation-snapshot data/splits/main/validation
Smoke (never a main result): add --smoke-users 2000 and use a run name containing 'smoke'.
Test also evaluates all-time popularity and writes per-user metrics of both
(<checkpoints>/<run>/test/<name>.per_user.npz) for scripts/paired_test.py.
"""

import argparse
from pathlib import Path

from steamrec.baselines.recent import check_setting, dated_positives, recent_scores, setting_name
from steamrec.common import digest, identifier, protocol, read_json, read_yaml, record
from steamrec.data.snapshot import Snapshot
from steamrec.evaluation.ranking import evaluate
from steamrec.training.suite import save_per_user, write_table


def row_for(name, setting, evaluation):
    return {"model": name, "trial": {"name": name, **setting} if setting else None, "epoch": 0,
            "evaluation": evaluation}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["validation", "test"])
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--settings", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--snapshot", required=True)
    parser.add_argument("--validation-snapshot")
    parser.add_argument("--smoke-users", type=int)
    args = parser.parse_args()
    config = protocol(args.protocol)
    run = identifier(args.run)
    if args.smoke_users and "smoke" not in run:
        parser.error("a smoke run needs a run name containing 'smoke'")
    settings = read_yaml(args.settings)["settings"]
    for setting in settings:
        check_setting(setting)
    names = [setting_name(s) for s in settings]
    if len(set(names)) != len(names):
        parser.error("settings must be distinct")
    reports = Path(config["paths"]["reports"]) / run
    metric = config["evaluation"]["selection_metric"]
    snapshot = Snapshot(args.snapshot)
    if snapshot.manifest["stage"] != args.stage:
        parser.error(f"expected a {args.stage} snapshot")
    identity = {"config_hash": digest(config), "settings_hash": digest(settings),
                "smoke_users": args.smoke_users}
    positives = dated_positives(snapshot, config["paths"]["database"])

    if args.stage == "validation":
        if (reports / "locked.json").exists():
            raise FileExistsError("Validation already locked for this run")
        rows = []
        for name, setting in zip(names, settings):
            saved = reports / "validation" / f"{name}.json"
            if saved.is_file():
                row = read_json(saved)
                if row["identity"] != {**identity, "snapshot_hash": digest(snapshot.manifest)}:
                    raise ValueError(f"Existing report belongs to another run: {saved}")
            else:
                saved.parent.mkdir(parents=True, exist_ok=True)
                evaluation = evaluate(snapshot, recent_scores(snapshot, setting, positives), config,
                                      max_users=args.smoke_users)
                row = {**row_for(name, setting, evaluation),
                       "identity": {**identity, "snapshot_hash": digest(snapshot.manifest)}}
                record(saved, row)
            print(f"[{name}] {metric} {row['evaluation']['groups']['all'][metric]:.5f}", flush=True)
            rows.append(row)
        best = max(rows, key=lambda r: r["evaluation"]["groups"]["all"][metric])
        write_table(reports / "validation.csv", rows)
        record(reports / "locked.json", {
            "version": 1, "run": run, "selection_metric": metric, "identity": identity,
            "validation_snapshot_hash": digest(snapshot.manifest), "settings": settings,
            "selected": best["trial"], "validation_metric": best["evaluation"]["groups"]["all"][metric],
            "scope": "smoke" if args.smoke_users else snapshot.manifest["scope"]})
        print("locked:", best["model"])
    else:
        if not args.validation_snapshot:
            parser.error("test needs --validation-snapshot")
        locked = read_json(reports / "locked.json")
        validation = Snapshot(args.validation_snapshot)
        if locked["identity"] != identity:
            raise ValueError("Config/settings changed after validation selection")
        if locked["validation_snapshot_hash"] != digest(validation.manifest):
            raise ValueError("Validation snapshot changed after selection")
        if snapshot.manifest["preprocess_identity"] != validation.manifest["preprocess_identity"]:
            raise ValueError("Validation/test snapshots come from different sources")
        if (reports / "test.csv").exists():
            raise FileExistsError("Test already reported for this run; never repeat or reselect")
        setting = {k: v for k, v in locked["selected"].items() if k != "name"}
        (reports / "test").mkdir(parents=True, exist_ok=True)
        rows = []
        for name, scores in ((locked["selected"]["name"], recent_scores(snapshot, setting, positives)),
                             ("popularity", None)):
            users = {}
            evaluation = evaluate(snapshot, scores, config, max_users=args.smoke_users, per_user=users)
            save_per_user(Path(config["paths"]["checkpoints"]) / run / "test" / f"{name}.per_user.npz", users)
            row = row_for(name, setting if scores is not None else None, evaluation)
            record(reports / "test" / f"{name}.json", {**row, "locked_identity": digest(locked)})
            rows.append(row)
            print(f"[{name}] test {metric} {evaluation['groups']['all'][metric]:.5f}", flush=True)
        write_table(reports / "test.csv", rows)


if __name__ == "__main__":
    main()
