"""Time-aware blend: the evaluator's Blend scorer and the validation-then-test script."""

import gc
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import yaml

from steam_fixtures import make_config, make_database
from test_phase12 import GAMES, TEXTS, synthetic_reviews
from steamrec.baselines.recent import dated_positives, recent_scores
from steamrec.common import read_json
from steamrec.data.snapshot import Snapshot, build_snapshot
from steamrec.evaluation.ranking import Blend, evaluate
from steamrec.features.content import build_content
from steamrec.training.engine import fit
from steamrec.training.suite import run_validation, trials_from

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_baselines  # noqa: E402
import run_blend  # noqa: E402


class BlendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.database, pre = make_database(root, synthetic_reviews(), GAMES, TEXTS)
        cls.config, cls.protocol_path = make_config(root, cls.database, pre, epochs=2, batch_size=32,
                                                    learning_rate=1.0, embedding_dimension=8)
        cls.val_dir = build_snapshot(cls.config, "fx", "validation")
        cls.test_dir = build_snapshot(cls.config, "fx", "test")
        build_content(cls.val_dir, cls.config)
        build_content(cls.test_dir, cls.config)
        cls.val = Snapshot(cls.val_dir)
        settings = root / "settings.yaml"
        settings.write_text(yaml.safe_dump({"settings": [{"kind": "window", "days": 30},
                                                         {"kind": "window", "days": 120}]}))
        argv = ["run_baselines.py", "validation", "--protocol", str(cls.protocol_path), "--settings", str(settings),
                "--run", "recent", "--snapshot", str(cls.val_dir)]
        with mock.patch.object(sys, "argv", argv):
            run_baselines.main()
        run_validation(cls.val_dir, cls.config, trials_from(["configs/mf.yaml", "configs/hybrid.yaml"]), "models")
        cls.blend = root / "blend.yaml"
        cls.blend.write_text(yaml.safe_dump({"locked_run": "models", "baseline_run": "recent",
                                             "families": ["mf+bce", "hybrid+bpr"], "prior": "log1p",
                                             "alphas": [0.0, 0.5, 0.9]}))

    @classmethod
    def tearDownClass(cls):
        cls.val.close()
        del cls.val
        gc.collect()
        cls.tmp.cleanup()

    def test_blend_ends_match_the_model_and_the_prior(self):
        trial = {"name": "mf-bce-blend", "architecture": "mf", "objective": "bce"}
        model, _ = fit(self.val, trial, self.config, Path(self.tmp.name) / "blend-model", 2, validate=False)
        prior = np.log1p(recent_scores(self.val, {"kind": "window", "days": 30},
                                       dated_positives(self.val, self.database)))
        alone = evaluate(self.val, model, self.config)["groups"]
        self.assertEqual(evaluate(self.val, Blend(model, prior, 0.0), self.config)["groups"], alone)
        self.assertEqual(evaluate(self.val, Blend(model, prior, 1.0), self.config)["groups"],
                         evaluate(self.val, prior, self.config)["groups"])
        for alpha in (-0.1, 1.5, True):
            with self.assertRaises(ValueError):
                Blend(model, prior, alpha)
        with self.assertRaises(ValueError):
            Blend(None, prior, 0.5)
        with self.assertRaises(ValueError):
            evaluate(self.val, Blend(model, prior[:3], 0.5), self.config)

    def run_script(self, *args):
        argv = ["run_blend.py", *args, "--protocol", str(self.protocol_path), "--blend", str(self.blend)]
        with mock.patch.object(sys, "argv", argv):
            run_blend.main()

    def test_validation_chooses_alpha_and_test_runs_once(self):
        self.run_script("validation", "--run", "blend", "--snapshot", str(self.val_dir))
        runs = Path(self.config["paths"]["reports"])
        locked = read_json(runs / "blend" / "locked.json")
        models = read_json(runs / "models" / "locked.json")
        self.assertEqual(locked["recent"], {k: v for k, v in read_json(runs / "recent" / "locked.json")["selected"].items()
                                            if k != "name"})
        for family, chosen in locked["selected"].items():
            self.assertIn(chosen["alpha"], (0.0, 0.5, 0.9))
            self.assertEqual((chosen["trial"], chosen["epoch"]),
                             (models["selected"][family]["trial"], models["selected"][family]["epoch"]))
        self.assertEqual(len(list((runs / "blend" / "validation").glob("*.json"))), 6)
        with self.assertRaises(FileExistsError):
            self.run_script("validation", "--run", "blend", "--snapshot", str(self.val_dir))
        self.run_script("test", "--run", "blend", "--snapshot", str(self.test_dir),
                        "--validation-snapshot", str(self.val_dir))
        names = [line.split(",")[0] for line in (runs / "blend" / "test.csv").read_text().splitlines()[1:]]
        expected = [run_blend.blend_name(f, a) for f, c in locked["selected"].items() for a in sorted({0.0, c["alpha"]})]
        self.assertEqual(names, expected)
        per_user = Path(self.config["paths"]["checkpoints"]) / "blend" / "test"
        for name in names:
            with np.load(per_user / f"{name}.per_user.npz") as users:
                self.assertEqual(len(users["user_idx"]), 40)
        with self.assertRaises(FileExistsError):
            self.run_script("test", "--run", "blend", "--snapshot", str(self.test_dir),
                            "--validation-snapshot", str(self.val_dir))

    def test_smoke_needs_a_smoke_name_and_locked_inputs_must_match(self):
        with self.assertRaises(SystemExit):
            self.run_script("validation", "--run", "blend-x", "--snapshot", str(self.val_dir),
                            "--smoke-batches", "2", "--smoke-users", "5")
        with self.assertRaises(ValueError):  # the test snapshot is not the one the locked runs chose on
            self.run_script("validation", "--run", "blend-wrong", "--snapshot", str(self.test_dir))


if __name__ == "__main__":
    unittest.main()
