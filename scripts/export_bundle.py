"""Export a serving bundle (src/steamrec/serving/bundle.py) from locked test checkpoints.

Example (test snapshot, trained to T2; the labels are what the demo shows):
  python scripts/export_bundle.py --protocol configs/protocol-kaggle.yaml \
      --snapshot data/splits/main/test --out artifacts/bundles/main-test-v1 \
      --trials configs/mf.yaml configs/hybrid.yaml configs/hybrid-infonce.yaml \
      --checkpoint mf+bce=mf-bce:artifacts/checkpoints/phase12/test/mf-bce.pt \
      --checkpoint hybrid+infonce=hybrid-infonce-t0p5:artifacts/checkpoints/phase3/test/hybrid-infonce-t0p5.pt
Never trains or selects; each checkpoint's training identity is checked before export.
Checkpoints of a repetition-seed run (run_experiments.py test --seed N) need the same --seed N.
"""

import argparse

from steamrec.common import protocol
from steamrec.serving.bundle import export_bundle
from steamrec.training.suite import trials_from


def checkpoint(text):
    label, _, rest = text.partition("=")
    name, _, path = rest.partition(":")
    if not (label and name and path):
        raise argparse.ArgumentTypeError("use label=trial_name:path")
    return label, (name, path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--snapshot", required=True)
    parser.add_argument("--trials", nargs="+", required=True)
    parser.add_argument("--checkpoint", type=checkpoint, action="append", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, help="training seed of the checkpoints (default: the protocol seed)")
    args = parser.parse_args(argv)
    config = protocol(args.protocol)
    if args.seed is not None and args.seed != config["seed"]:
        if args.seed not in config["repetition"]["seeds"]:
            parser.error(f"--seed must be one of repetition.seeds {config['repetition']['seeds']}")
        config["run_seed"] = args.seed
    labels = [label for label, _ in args.checkpoint]
    if len(set(labels)) != len(labels):
        parser.error("duplicate model label")
    manifest = export_bundle(args.snapshot, config, trials_from(args.trials),
                             dict(args.checkpoint), args.out)
    print(f"bundle {args.out}: {manifest['users']} users, {manifest['candidates']} candidates, "
          f"models {list(manifest['models'])}", flush=True)


if __name__ == "__main__":
    main()
