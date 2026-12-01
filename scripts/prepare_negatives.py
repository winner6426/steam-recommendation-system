"""Step 2b (optional, recommended for full runs): precompute the main sampler's negatives.

Run: python scripts/prepare_negatives.py --protocol configs/protocol.yaml \
         --snapshot data/splits/main/validation data/splits/main/test --workers 4
Writes <snapshot>/negatives/<key>/epoch-NNN-*.npy for epochs 1..execution.epochs (or --epochs).
Training finds the cache by its key and gets exactly the draws it would sample on the fly.
Extra seeds (repetition runs) need their own cache: pass --seeds 43 44.
"""

import argparse
import json

from steamrec.common import protocol
from steamrec.data.negatives import generate, load
from steamrec.data.snapshot import Snapshot


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--snapshot", required=True, nargs="+")
    parser.add_argument("--epochs", type=int, help="default: execution.epochs from the protocol")
    parser.add_argument("--seeds", type=int, nargs="+", help="default: the protocol seed")
    parser.add_argument("--workers", type=int, help="default: all CPU cores")
    args = parser.parse_args()
    base = protocol(args.protocol)
    epochs = args.epochs or base["execution"]["epochs"]
    seeds = args.seeds or [base["seed"]]
    for directory in args.snapshot:
        snapshot = Snapshot(directory)
        for seed in seeds:
            config = base if seed == base["seed"] else {**base, "run_seed": seed}
            for epoch in range(1, epochs + 1):
                if load(snapshot, config, epoch) is not None:
                    print(f"{directory} seed {seed} epoch {epoch}: already cached", flush=True)
                    continue
                print(f"{directory} seed {seed} epoch {epoch}: generating", flush=True)
                generate(snapshot, config, epoch, workers=args.workers)
                _, _, meta = load(snapshot, config, epoch)
                print(json.dumps({"seconds": round(meta["seconds"]), **meta["stats"]}), flush=True)
        snapshot.close()


if __name__ == "__main__":
    main()
