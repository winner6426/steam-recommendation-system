"""Time-aware blend: locked models mixed with locked recent popularity (configs/blend-recent.yaml).

  python scripts/run_blend.py validation --protocol configs/protocol.yaml --blend configs/blend-recent.yaml \
      --run blend-recent --snapshot data/splits/main/validation
  python scripts/run_blend.py test --protocol configs/protocol.yaml --blend configs/blend-recent.yaml \
      --run blend-recent --snapshot data/splits/main/test --validation-snapshot data/splits/main/validation
Smoke (never a main result): add --smoke-batches 20 --smoke-users 2000 and a run name containing 'smoke'.

Nothing already chosen is chosen again: the trial and epoch of each family come from `locked_run`'s
locked.json and the recent-popularity setting from `baseline_run`'s locked.json, both chosen on
validation. Validation retrains each model on history <= T1 and picks alpha per family by the selection
metric; test retrains it on history <= T2 and reports alpha 0 and the locked alpha once, with per-user
metrics (<checkpoints>/<run>/test/<name>.per_user.npz) for scripts/paired_test.py.
"""

import argparse
from pathlib import Path

import numpy as np

from steamrec.baselines.recent import dated_positives, recent_scores
from steamrec.common import digest, identifier, protocol, read_json, read_yaml, record
from steamrec.data.snapshot import Snapshot
from steamrec.evaluation.ranking import Blend, evaluate
from steamrec.training.engine import fit
from steamrec.training.suite import check_snapshot, save_per_user, write_table

PRIORS = {"log1p": np.log1p}


def blend_name(family, alpha):
    return f"{family.replace('+', '-')}-a{round(alpha * 100):03d}"


def check_blend(blend):
    alphas = blend["alphas"]
    if (blend["prior"] not in PRIORS or not blend["families"] or len(set(blend["families"])) != len(blend["families"])
            or not alphas or len(set(alphas)) != len(alphas) or 0.0 not in alphas
            or any(isinstance(a, bool) or not isinstance(a, (int, float)) or not 0 <= a < 1 for a in alphas)):
        raise ValueError("blend needs a known prior, distinct families and distinct alphas in [0, 1) including 0")


def locked_inputs(config, blend, validation):
    """The two validation choices this run builds on, checked against the config and snapshot."""
    reports = Path(config["paths"]["reports"])
    models = read_json(reports / identifier(blend["locked_run"]) / "locked.json")
    baseline = read_json(reports / identifier(blend["baseline_run"]) / "locked.json")
    if models["config_hash"] != digest(config) or baseline["identity"]["config_hash"] != digest(config):
        raise ValueError("The locked runs used another protocol config")
    if models["smoke"] or baseline["identity"]["smoke_users"]:
        raise ValueError("A smoke run cannot provide locked choices")
    for locked in (models, baseline):
        if locked["validation_snapshot_hash"] != digest(validation.manifest):
            raise ValueError("The locked runs chose on another validation snapshot")
    if models["validation_content"] != validation.content_manifest:
        raise ValueError("Validation content changed after the model selection")
    missing = [f for f in blend["families"] if not (models["selected"].get(f) or {}).get("trial")]
    if missing:
        raise ValueError(f"No locked trained model for {missing} in {blend['locked_run']}")
    setting = {k: v for k, v in baseline["selected"].items() if k != "name"}
    return models, baseline, setting


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["validation", "test"])
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--blend", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--snapshot", required=True)
    parser.add_argument("--validation-snapshot")
    parser.add_argument("--smoke-batches", type=int)
    parser.add_argument("--smoke-users", type=int)
    args = parser.parse_args()
    config = protocol(args.protocol)
    run = identifier(args.run)
    if bool(args.smoke_batches) != bool(args.smoke_users):
        parser.error("smoke needs both --smoke-batches and --smoke-users")
    smoke = {"batches": args.smoke_batches, "users": args.smoke_users} if args.smoke_batches else None
    if smoke and "smoke" not in run:
        parser.error("a smoke run needs a run name containing 'smoke'")
    blend = read_yaml(args.blend)
    check_blend(blend)
    snapshot = Snapshot(args.snapshot)
    if args.stage == "test" and not args.validation_snapshot:
        parser.error("test needs --validation-snapshot")
    validation = snapshot if args.stage == "validation" else Snapshot(args.validation_snapshot)
    models, baseline, setting = locked_inputs(config, blend, validation)
    trials = [models["selected"][f]["trial"] for f in blend["families"]]
    check_snapshot(snapshot, args.stage, config, trials)
    reports = Path(config["paths"]["reports"]) / run
    metric = config["evaluation"]["selection_metric"]
    identity = {"config_hash": digest(config), "blend_hash": digest(blend), "models_locked": digest(models),
                "baseline_locked": digest(baseline), "smoke": smoke}
    prior = PRIORS[blend["prior"]](recent_scores(snapshot, setting, dated_positives(snapshot, config["paths"]["database"])))
    max_users = smoke["users"] if smoke else None

    if args.stage == "validation":
        if (reports / "locked.json").exists():
            raise FileExistsError("Validation already locked for this run")
        rows, selected = [], {}
        for family in blend["families"]:
            trial, epochs = models["selected"][family]["trial"], models["selected"][family]["epoch"]
            # Retrain from scratch on history <= T1 with the locked trial and epoch count.
            model, _ = fit(snapshot, trial, config, reports / "validation" / trial["name"], epochs,
                           validate=False, smoke=smoke)
            family_rows = []
            for alpha in blend["alphas"]:
                name = blend_name(family, alpha)
                evaluation = evaluate(snapshot, Blend(model, prior, alpha), config, max_users=max_users)
                row = {"model": name, "trial": {**trial, "blend_alpha": alpha, "recent": setting}, "epoch": epochs,
                       "evaluation": evaluation}
                record(reports / "validation" / f"{name}.json",
                       {**row, "family": family, "identity": {**identity, "snapshot_hash": digest(snapshot.manifest)}})
                print(f"[{name}] {metric} {evaluation['groups']['all'][metric]:.5f}", flush=True)
                family_rows.append((alpha, row))
            alpha, best = max(family_rows, key=lambda r: r[1]["evaluation"]["groups"]["all"][metric])
            selected[family] = {"trial": trial, "epoch": epochs, "alpha": alpha,
                                "validation_metric": best["evaluation"]["groups"]["all"][metric],
                                "alpha0_metric": family_rows[0][1]["evaluation"]["groups"]["all"][metric]
                                if family_rows[0][0] == 0.0 else None,
                                "locked_run_metric": models["selected"][family]["validation_metric"]}
            rows.extend(r for _, r in family_rows)
            del model
        write_table(reports / "validation.csv", rows)
        record(reports / "locked.json", {
            "version": 1, "run": run, "selection_metric": metric, "identity": identity, "blend": blend,
            "recent": setting, "validation_snapshot_hash": digest(snapshot.manifest), "selected": selected,
            "scope": "smoke" if smoke else snapshot.manifest["scope"]})
        print("locked:", {f: s["alpha"] for f, s in selected.items()})
    else:
        locked = read_json(reports / "locked.json")
        if locked["identity"] != identity:
            raise ValueError("Config, blend or locked inputs changed after validation selection")
        if locked["validation_snapshot_hash"] != digest(validation.manifest):
            raise ValueError("Validation snapshot changed after selection")
        if snapshot.manifest["preprocess_identity"] != validation.manifest["preprocess_identity"]:
            raise ValueError("Validation/test snapshots come from different sources")
        if (reports / "test.csv").exists():
            raise FileExistsError("Test already reported for this run; never repeat or reselect")
        (reports / "test").mkdir(parents=True, exist_ok=True)
        rows = []
        for family, chosen in locked["selected"].items():
            trial, epochs = chosen["trial"], chosen["epoch"]
            # Retrain from scratch on history <= T2 with the locked trial and epoch count.
            model, _ = fit(snapshot, trial, config, reports / "test" / trial["name"], epochs,
                           validate=False, smoke=smoke)
            for alpha in sorted({0.0, chosen["alpha"]}):
                name = blend_name(family, alpha)
                users = {}
                evaluation = evaluate(snapshot, Blend(model, prior, alpha), config, max_users=max_users,
                                      per_user=users)
                save_per_user(Path(config["paths"]["checkpoints"]) / run / "test" / f"{name}.per_user.npz", users)
                row = {"model": name, "trial": {**trial, "blend_alpha": alpha, "recent": setting}, "epoch": epochs,
                       "evaluation": evaluation}
                record(reports / "test" / f"{name}.json", {**row, "family": family, "locked_identity": digest(locked)})
                rows.append(row)
                print(f"[{name}] test {metric} {evaluation['groups']['all'][metric]:.5f}", flush=True)
            del model
        write_table(reports / "test.csv", rows)


if __name__ == "__main__":
    main()
