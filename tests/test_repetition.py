"""Trial `epochs` budget and repetition seeds (test of another run's locked choice)."""

import gc
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from steam_fixtures import make_config, make_database
from test_phase12 import GAMES, TEXTS, synthetic_reviews
from steamrec.common import read_json
from steamrec.data.snapshot import build_snapshot
from steamrec.features.content import build_content
from steamrec.serving.bundle import export_bundle
from steamrec.training.engine import check_trial
from steamrec.training.suite import run_test, run_validation, trials_from

FILES = ["configs/mf.yaml", "configs/hybrid.yaml"]


class RepetitionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = cls.tmp.name
        database, pre = make_database(root, synthetic_reviews(), GAMES, TEXTS)
        cls.config, cls.protocol_path = make_config(root, database, pre, epochs=2, batch_size=32,
                                                    learning_rate=1.0, embedding_dimension=8)
        cls.val = build_snapshot(cls.config, "fx", "validation")
        cls.test = build_snapshot(cls.config, "fx", "test")
        build_content(cls.val, cls.config)
        build_content(cls.test, cls.config)

    @classmethod
    def tearDownClass(cls):
        gc.collect()
        cls.tmp.cleanup()

    def test_trial_epochs_check(self):
        base = {"name": "x", "architecture": "mf", "objective": "bpr"}
        check_trial({**base, "epochs": 4})
        for bad in (0, -1, 2.5, True, "3"):
            with self.assertRaises(ValueError, msg=bad):
                check_trial({**base, "epochs": bad})

    def test_trial_epochs_set_the_validation_budget(self):
        trials = trials_from(FILES)
        trials = [{**t, "epochs": 3} if t["name"] == "hybrid-bpr" else t for t in trials]
        run_validation(self.val, self.config, trials, "budget")
        reports = Path(self.config["paths"]["reports"]) / "budget" / "validation"
        self.assertEqual(len(list((reports / "hybrid-bpr").glob("epoch-*.json"))), 3)
        self.assertEqual(len(list((reports / "mf-bpr").glob("epoch-*.json"))), 2)  # protocol epochs

    def test_seed_run_retrains_the_locked_choice(self):
        trials = trials_from(FILES)
        locked = run_validation(self.val, self.config, trials, "base")
        base = run_test(self.test, self.val, self.config, trials, "base")
        seeded = {**self.config, "run_seed": 43}
        with self.assertRaises(ValueError):  # a seed run cannot reuse its own directory as the lock
            run_test(self.test, self.val, seeded, trials, "base", locked_run="base")
        with self.assertRaises(FileNotFoundError):  # no lock of its own: needs locked_run
            run_test(self.test, self.val, seeded, trials, "base-seed43")
        other = run_test(self.test, self.val, seeded, trials, "base-seed43", locked_run="base")
        self.assertEqual((base["seed"], other["seed"], other["locked_run"]), (42, 43, "base"))
        chosen = {r["model"]: (r["trial"], r["epoch"]) for r in other["rows"]}
        self.assertEqual(chosen, {name: (s["trial"], s["epoch"]) for name, s in locked["selected"].items()})
        mf = lambda c: next(r for r in c["rows"] if r["model"] == "mf+bpr")
        self.assertNotEqual(mf(base)["evaluation"]["groups"]["all"], mf(other)["evaluation"]["groups"]["all"])
        report = read_json(Path(self.config["paths"]["reports"]) / "base-seed43" / "test" / "mf-bpr" / "epoch-001.json")
        self.assertEqual(report["seed"], 43)
        changed = {**seeded, "execution": {**seeded["execution"], "learning_rate": 0.5}}
        with self.assertRaises(ValueError):  # anything but the seed changed: refuse
            run_test(self.test, self.val, changed, trials, "base-changed", locked_run="base")

    def test_seed_run_keeps_only_named_checkpoints_and_exports_with_its_seed(self):
        trials = trials_from(FILES)
        run_validation(self.val, self.config, trials, "keep")
        seeded = {**self.config, "run_seed": 44}
        for bad in (["popularity"], ["no-such-family"], []):  # popularity is never trained
            with self.assertRaises(ValueError, msg=bad):
                run_test(self.test, self.val, seeded, trials, f"keep-bad-{len(bad)}", locked_run="keep",
                         save_checkpoints=bad)
        run_test(self.test, self.val, seeded, trials, "keep-seed44", locked_run="keep",
                 save_checkpoints=["hybrid+bpr"])
        folder = Path(self.config["paths"]["checkpoints"]) / "keep-seed44" / "test"
        self.assertEqual(sorted(p.name for p in folder.glob("*.pt")), ["hybrid-bpr.pt"])
        checkpoints = {"hybrid+bpr": ("hybrid-bpr", folder / "hybrid-bpr.pt")}
        out = Path(self.tmp.name) / "bundles"
        with self.assertRaises(ValueError):  # protocol seed: identity differs from the seed-44 model
            export_bundle(self.test, self.config, trials, checkpoints, out / "wrong-seed")
        manifest = export_bundle(self.test, seeded, trials, checkpoints, out / "seed44")
        self.assertEqual((manifest["seed"], list(manifest["models"])), (44, ["hybrid+bpr"]))

    def test_cli_seed_rules(self):
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(["src", "."])}
        cmd = [sys.executable, "scripts/run_experiments.py", "--protocol", str(self.protocol_path),
               "--trials", *FILES, "--snapshot", str(self.val)]
        for extra in (["validation", "--run", "a", "--seed", "43"],
                      ["validation", "--run", "a", "--locked-run", "b"],
                      ["test", "--run", "a", "--seed", "7", "--locked-run", "b", "--validation-snapshot", str(self.val)]):
            out = subprocess.run(cmd[:2] + extra + cmd[2:], env=env, capture_output=True, text=True)
            self.assertEqual(out.returncode, 2, (extra, out.stderr[-500:]))


if __name__ == "__main__":
    unittest.main()
