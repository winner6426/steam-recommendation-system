"""Recent-popularity baselines: only train reviews up to the cutoff, validation chooses, test runs once."""

import gc
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest import mock

import duckdb
import numpy as np
import yaml

from steam_fixtures import make_config, make_database
from test_phase12 import GAMES, TEXTS, synthetic_reviews
from steamrec.baselines.recent import check_setting, dated_positives, recent_scores
from steamrec.common import read_json
from steamrec.data.snapshot import Snapshot, build_snapshot
from steamrec.evaluation.ranking import evaluate

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_baselines  # noqa: E402


class RecentBaselineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.database, pre = make_database(root, synthetic_reviews(), GAMES, TEXTS)
        cls.config, cls.protocol_path = make_config(root, cls.database, pre)
        cls.val_dir = build_snapshot(cls.config, "fx", "validation")
        cls.test_dir = build_snapshot(cls.config, "fx", "test")
        cls.val = Snapshot(cls.val_dir)
        cls.settings = root / "settings.yaml"
        cls.settings.write_text(yaml.safe_dump({"settings": [
            {"kind": "window", "days": 30}, {"kind": "window", "days": 120}, {"kind": "decay", "days": 30}]}))

    @classmethod
    def tearDownClass(cls):
        cls.val.close()
        del cls.val
        gc.collect()
        cls.tmp.cleanup()

    def test_scores_count_train_positives_in_the_window_only(self):
        items, age = dated_positives(self.val, self.database)
        self.assertGreaterEqual(age.min(), 0)
        cutoff = self.val.manifest["cutoff"]
        with duckdb.connect(str(self.database), read_only=True) as con:
            expected = dict(con.execute("""SELECT app_id, count(*) FROM interactions WHERE is_recommended
                AND date <= CAST(? AS DATE) AND date > CAST(? AS DATE) - INTERVAL 120 DAY GROUP BY app_id""",
                                        [cutoff, cutoff]).fetchall())
        scores = recent_scores(self.val, {"kind": "window", "days": 120}, (items, age))
        counts = np.floor(scores).astype(int)
        for idx, app in enumerate(self.val.items["app_id"]):
            self.assertEqual(counts[idx], expected.get(int(app), 0), app)
        # within equal recent counts, all-time popularity orders the items
        fraction = scores - counts
        popularity = self.val.items["popularity"]
        self.assertTrue(np.all((fraction[:, None] > fraction[None, :]) <= (popularity[:, None] > popularity[None, :])))
        decay = recent_scores(self.val, {"kind": "decay", "days": 30}, (items, age))
        self.assertTrue(np.all(decay >= 0) and np.all(decay <= self.val.items["popularity"] + 1e-6))

    def test_evaluator_accepts_item_scores_and_keeps_popularity(self):
        base = evaluate(self.val, None, self.config)
        same = evaluate(self.val, self.val.items["popularity"].astype(np.float64), self.config)
        self.assertEqual(base["groups"], same["groups"])
        with self.assertRaises(ValueError):
            evaluate(self.val, np.zeros(3), self.config)
        with self.assertRaises(ValueError):
            check_setting({"kind": "window", "days": 0})

    def run_script(self, *args):
        argv = ["run_baselines.py", *args, "--protocol", str(self.protocol_path), "--settings", str(self.settings)]
        with mock.patch.object(sys, "argv", argv):
            run_baselines.main()

    def test_validation_chooses_and_test_runs_once(self):
        self.run_script("validation", "--run", "recent", "--snapshot", str(self.val_dir))
        runs = Path(self.config["paths"]["reports"]) / "recent"
        locked = read_json(runs / "locked.json")
        self.assertEqual(len(list((runs / "validation").glob("*.json"))), 3)
        with self.assertRaises(FileExistsError):
            self.run_script("validation", "--run", "recent", "--snapshot", str(self.val_dir))
        self.run_script("test", "--run", "recent", "--snapshot", str(self.test_dir),
                        "--validation-snapshot", str(self.val_dir))
        rows = (runs / "test.csv").read_text().splitlines()
        self.assertEqual([r.split(",")[0] for r in rows[1:]], [locked["selected"]["name"], "popularity"])
        per_user = Path(self.config["paths"]["checkpoints"]) / "recent" / "test"
        with np.load(per_user / "popularity.per_user.npz") as users:
            self.assertEqual(len(users["user_idx"]), 40)
        with self.assertRaises(FileExistsError):
            self.run_script("test", "--run", "recent", "--snapshot", str(self.test_dir),
                            "--validation-snapshot", str(self.val_dir))


if __name__ == "__main__":
    unittest.main()
