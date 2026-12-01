"""Orchestrate Phase 1-2: validation (choose) -> lock -> test (report only).

Validation (snapshot at T1): evaluate Popularity, train every trial, evaluate after each epoch,
keep the best (trial, epoch) per model family by `selection_metric`, write locked.json.
Test (snapshot at T2): refuse if config/trials/validation snapshot changed since locking,
retrain each locked family from scratch for its locked epoch count, evaluate once, write
test.csv + comparison.json (Hybrid minus MF differences). Test never re-selects anything.
"""

import csv
import io
from pathlib import Path

from steamrec.common import (base_protocol, digest, identifier, output_directory, read_json,
                             read_yaml, record, record_or_verify)
from steamrec.data.snapshot import Snapshot
from steamrec.evaluation.ranking import evaluate
from steamrec.training.engine import check_trial, finished_reports, fit

REQUIRED_FAMILIES = {"mf+bce", "mf+bpr", "hybrid+bce", "hybrid+bpr"}
CONTRASTS = (("mf+bce", "hybrid+bce"), ("mf+bpr", "hybrid+bpr"))


def family(trial):
    return trial["architecture"] + "+" + trial["objective"]


def trials_from(paths):
    trials = []
    for path in paths:
        cfg = read_yaml(path)
        for entry in cfg["trials"]:
            trial = {"architecture": cfg["architecture"], **entry}
            identifier(trial["name"])
            check_trial(trial)
            trials.append(trial)
    if len({t["name"] for t in trials}) != len(trials):
        raise ValueError("Trial names must be unique")
    missing = REQUIRED_FAMILIES - {family(t) for t in trials}
    if missing:
        raise ValueError(f"Suite is missing required families (Hybrid+BPR is mandatory): {sorted(missing)}")
    return trials


def write_table(path, rows):
    metric_names = sorted({k for r in rows for k in r["evaluation"]["groups"]["all"] if "@" in k})
    columns = (["model", "trial", "epoch", "scope", "users", "targets"] + metric_names
               + ["sparse_user_NDCG@10", "sparse_item_Recall@10", "natural_unseen_item_Recall@10",
                  "simulated_cold_item_Recall@10", "simulated_cold_item_users",
                  "simulated_cold_item_targets", "evaluation_seconds"])
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=columns)
    writer.writeheader()
    for row in rows:
        ev, groups = row["evaluation"], row["evaluation"]["groups"]
        values = {"model": row["model"], "trial": row["trial"]["name"] if row["trial"] else "popularity",
                  "epoch": row["epoch"], "scope": ev["scope"], **groups["all"],
                  "sparse_user_NDCG@10": groups.get("sparse_user", {}).get("NDCG@10", ""),
                  "sparse_item_Recall@10": groups.get("sparse_item", {}).get("Recall@10", ""),
                  "natural_unseen_item_Recall@10": groups.get("natural_unseen_item", {}).get("Recall@10", ""),
                  # Empty unless the snapshot hides games (prepare_snapshots.py --scenario cold).
                  **{f"simulated_cold_item_{key}": groups.get("simulated_cold_item", {}).get(key, "")
                     for key in ("Recall@10", "users", "targets")},
                  "evaluation_seconds": round(ev["seconds"], 2)}
        writer.writerow({key: values.get(key, "") for key in columns})
    path = Path(path)
    if path.is_file():  # a resumed run may find its own table; never replace a different one
        with path.open(encoding="utf-8", newline="") as handle:
            if handle.read() == buffer.getvalue():
                return
    with path.open("x", encoding="utf-8", newline="") as handle:
        handle.write(buffer.getvalue())


def stage_directory(path, name, identity, resume):
    """Create a run directory, or reopen it only when resuming exactly the same run."""
    path = Path(path)
    marker = path / name
    if resume and path.is_dir():
        if not marker.is_file() and any(path.iterdir()):
            raise ValueError(f"Cannot resume: {marker} is missing")
    else:
        output_directory(path)
    record_or_verify(marker, identity)
    return path


def resume_path(config, run, stage, name, resume):
    """Epoch-boundary state of one trial (about 8 bytes per parameter with Adagrad)."""
    return Path(config["paths"]["checkpoints"]) / run / stage / f"{name}.resume.pt" if resume else None


def check_snapshot(snapshot, stage, config, trials):
    if snapshot.manifest["stage"] != stage:
        raise ValueError(f"Expected a {stage} snapshot")
    if snapshot.manifest["protocol_hash"] != digest(base_protocol(config)):
        raise ValueError("Snapshot was built with a different protocol config")
    if any(t["architecture"] == "hybrid" for t in trials) and snapshot.content is None:
        raise ValueError("Hybrid trials need content: run scripts/build_content.py first")


def run_validation(snapshot_dir, config, trials, run, smoke=None, resume=False):
    snapshot = Snapshot(snapshot_dir)
    check_snapshot(snapshot, "validation", config, trials)
    reports = Path(config["paths"]["reports"]) / run
    if (reports / "locked.json").exists():
        raise FileExistsError("Validation already locked for this run")
    stage_directory(reports, "validation-run.json", {
        "version": 1, "config_hash": digest(config), "trials_hash": digest(trials), "smoke": smoke,
        "snapshot_hash": digest(snapshot.manifest), "content": snapshot.content_manifest}, resume)
    metric = config["evaluation"]["selection_metric"]
    max_users = smoke["users"] if smoke else None
    saved = reports / "popularity-validation.json"
    if saved.is_file():
        popularity = read_json(saved)
    else:
        popularity = {"model": "popularity", "trial": None, "epoch": 0,
                      "evaluation": evaluate(snapshot, None, config, max_users=max_users)}
        record(saved, popularity)
    print(f"[popularity] {metric} {popularity['evaluation']['groups']['all'][metric]:.5f}", flush=True)
    selections = {"popularity": popularity}
    for trial in trials:
        trial_dir, epochs = reports / "validation" / trial["name"], config["execution"]["epochs"]
        state = resume_path(config, run, "validation", trial["name"], resume)
        entries = finished_reports(snapshot, trial, config, trial_dir, epochs, smoke) if resume else None
        if entries is None:
            _, entries = fit(snapshot, trial, config, trial_dir, epochs, validate=True, smoke=smoke,
                             resume=state)
        else:
            print(f"[{trial['name']}] already finished, reusing its reports", flush=True)
        if state is not None:
            state.unlink(missing_ok=True)  # every epoch report is saved
        for entry in entries:
            row = {"model": family(trial), "trial": trial, "epoch": entry["epoch"],
                   "evaluation": entry["evaluation"]}
            best = selections.get(row["model"])
            if best is None or row["evaluation"]["groups"]["all"][metric] > best["evaluation"]["groups"]["all"][metric]:
                selections[row["model"]] = row
    rows = list(selections.values())
    write_table(reports / "validation.csv", rows)
    winner = max(rows, key=lambda r: r["evaluation"]["groups"]["all"][metric])["model"]
    locked = {"version": 1, "run": run, "scope": "smoke" if smoke else snapshot.manifest["scope"],
              "smoke": smoke, "config": config, "config_hash": digest(config),
              "trials": trials, "trials_hash": digest(trials), "selection_metric": metric,
              "winner": winner,
              "selected": {name: {"trial": r["trial"], "epoch": r["epoch"],
                                  "validation_metric": r["evaluation"]["groups"]["all"][metric]}
                           for name, r in selections.items()},
              "validation_snapshot_hash": digest(snapshot.manifest),
              "validation_content": snapshot.content_manifest}
    record(reports / "locked.json", locked)
    snapshot.close()
    return locked


def run_test(snapshot_dir, validation_dir, config, trials, run, save_checkpoints=False, resume=False):
    reports = Path(config["paths"]["reports"]) / run
    locked = read_json(reports / "locked.json")
    validation = Snapshot(validation_dir)
    snapshot = Snapshot(snapshot_dir)
    if locked["config_hash"] != digest(config) or locked["trials_hash"] != digest(trials):
        raise ValueError("Config/trials changed after validation selection")
    if locked["validation_snapshot_hash"] != digest(validation.manifest):
        raise ValueError("Validation snapshot changed after selection")
    if locked["validation_content"] != validation.content_manifest:
        raise ValueError("Validation content changed after selection")
    check_snapshot(snapshot, "test", config, trials)
    if (snapshot.manifest["preprocess_identity"] != validation.manifest["preprocess_identity"]
            or snapshot.manifest["cold_app_ids"] != validation.manifest["cold_app_ids"]):
        raise ValueError("Validation/test snapshots come from different sources or cold sets")
    validation.close()
    if (reports / "comparison.json").exists():
        raise FileExistsError("Test already reported for this run; never repeat or reselect")
    test_dir = stage_directory(reports / "test", "test-run.json", {
        "version": 1, "locked_identity": digest(locked), "snapshot_hash": digest(snapshot.manifest),
        "content": snapshot.content_manifest, "save_checkpoints": save_checkpoints}, resume)
    smoke = locked["smoke"]
    max_users = smoke["users"] if smoke else None
    rows = []
    for name, selected in locked["selected"].items():
        trial, epochs = selected["trial"], selected["epoch"]
        saved = test_dir / f"{name.replace('+', '-')}.json"
        state = resume_path(config, run, "test", trial["name"], resume) if trial else None
        if saved.is_file():  # resumed run: a reported model is never evaluated a second time
            row = read_json(saved)
            if (row["model"], row["trial"], row["epoch"]) != (name, trial, epochs):
                raise ValueError(f"Existing test result differs from the locked selection: {saved}")
            print(f"[{name}] test result already saved, reusing it", flush=True)
            rows.append(row)
            if state is not None:
                state.unlink(missing_ok=True)
            continue
        if trial is None:
            model = None
        else:
            checkpoint = (Path(config["paths"]["checkpoints"]) / run / "test" / f"{trial['name']}.pt"
                          if save_checkpoints else None)
            # Retrain from scratch on history <= T2 with the locked config and epoch count.
            model, _ = fit(snapshot, trial, config, test_dir / trial["name"], epochs,
                           validate=False, checkpoint=checkpoint, smoke=smoke, resume=state)
        row = {"model": name, "trial": trial, "epoch": epochs,
               "evaluation": evaluate(snapshot, model, config, max_users=max_users)}
        record(saved, row)
        if state is not None:
            state.unlink(missing_ok=True)
        rows.append(row)
        del model
    write_table(reports / "test.csv", rows)
    metrics = {row["model"]: row["evaluation"]["groups"]["all"] for row in rows}
    differences = {f"{after} minus {before}": {k: metrics[after][k] - metrics[before][k]
                                               for k in metrics[before] if "@" in k}
                   for before, after in CONTRASTS}
    comparison = {"version": 1, "run": run, "scope": locked["scope"],
                  "locked_identity": digest(locked), "test_snapshot_hash": digest(snapshot.manifest),
                  "rows": rows, "differences": differences,
                  "winner_from_validation": locked["winner"],
                  "notes": "Test only reports locked configurations; it never selects a winner."}
    record(reports / "comparison.json", comparison)
    snapshot.close()
    return comparison
