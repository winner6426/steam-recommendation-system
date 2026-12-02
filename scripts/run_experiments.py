"""Step 4: run Phase 1 + 2 (Popularity, MF+BCE, MF+BPR, Hybrid+BCE, Hybrid+BPR).

Validation (choose configs/epochs, then lock):
  python scripts/run_experiments.py validation --protocol configs/protocol.yaml \
      --trials configs/mf.yaml configs/hybrid.yaml --run phase12 \
      --snapshot data/splits/main/validation
Test (retrain locked configs to T2, report only; run once):
  python scripts/run_experiments.py test --protocol configs/protocol.yaml \
      --trials configs/mf.yaml configs/hybrid.yaml --run phase12 \
      --snapshot data/splits/main/test --validation-snapshot data/splits/main/validation

Repetition seed (retrain the locked choice of run phase12 with seed 43, report under its own run):
  python scripts/run_experiments.py test ... --run phase12-seed43 --locked-run phase12 --seed 43

Keep only some retrained models (e.g. for scripts/export_bundle.py): --save-checkpoints mf+bce hybrid+bpr
(no family names keeps all of them).

Smoke (quick end-to-end check, never a main result): add --smoke-batches 50 --smoke-users 2000
to the validation command and use a run name such as phase12-smoke.
"""

import argparse

from steamrec.common import identifier, protocol
from steamrec.training.suite import run_test, run_validation, trials_from


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["validation", "test"])
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--trials", required=True, nargs="+")
    parser.add_argument("--run", required=True)
    parser.add_argument("--snapshot", required=True)
    parser.add_argument("--validation-snapshot")
    parser.add_argument("--smoke-batches", type=int)
    parser.add_argument("--smoke-users", type=int)
    parser.add_argument("--save-checkpoints", nargs="*", metavar="FAMILY",
                        help="test stage: keep the retrained models (several GB each); "
                             "with family names (e.g. hybrid+infonce+batch) keep only those")
    parser.add_argument("--resume", action="store_true",
                        help="save a state after every epoch and continue this run if it was interrupted "
                             "(needs disk for two states, roughly 7 GB each on the full data)")
    parser.add_argument("--seed", type=int, help="training/sampler seed (default: the protocol seed)")
    parser.add_argument("--locked-run", help="test stage: report the locked choice of this other run")
    parser.add_argument("--reuse-validation-from", help="validation: reuse finished reports of identical trials "
                        "(same training identity) from this other run instead of training them again")
    args = parser.parse_args()
    config = protocol(args.protocol)
    if args.seed is not None and args.seed != config["seed"]:
        if args.seed not in config["repetition"]["seeds"]:
            parser.error(f"--seed must be one of repetition.seeds {config['repetition']['seeds']}")
        config["run_seed"] = args.seed
    if args.stage == "validation" and args.locked_run:
        parser.error("--locked-run is only for the test stage")
    if args.stage == "test" and args.reuse_validation_from:
        parser.error("--reuse-validation-from is only for the validation stage")
    if "run_seed" in config and not args.locked_run:
        parser.error("another seed needs --locked-run: test the choice locked with the protocol seed")
    trials = trials_from(args.trials)
    run = identifier(args.run)
    if args.stage == "validation":
        smoke = None
        if args.smoke_batches or args.smoke_users:
            if not (args.smoke_batches and args.smoke_users) or "smoke" not in run:
                parser.error("smoke needs both --smoke-batches and --smoke-users and a run name containing 'smoke'")
            smoke = {"batches": args.smoke_batches, "users": args.smoke_users}
        if args.reuse_validation_from and identifier(args.reuse_validation_from) == run:
            parser.error("--reuse-validation-from must name another run")
        locked = run_validation(args.snapshot, config, trials, run, smoke, resume=args.resume,
                                reuse_run=args.reuse_validation_from)
        print("validation winner:", locked["winner"])
        for name, selected in locked["selected"].items():
            print(f"  {name}: epoch {selected['epoch']} {locked['selection_metric']}={selected['validation_metric']:.5f}")
    else:
        if not args.validation_snapshot:
            parser.error("test needs --validation-snapshot")
        keep = args.save_checkpoints  # absent: none; flag alone: all; family names: only those
        keep = False if keep is None else (keep or True)
        comparison = run_test(args.snapshot, args.validation_snapshot, config, trials, run,
                              save_checkpoints=keep, resume=args.resume,
                              locked_run=args.locked_run)
        for name, values in comparison["differences"].items():
            print(name, {k: round(v, 5) for k, v in values.items() if k.startswith(("Recall", "NDCG"))})


if __name__ == "__main__":
    main()
