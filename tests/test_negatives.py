"""Precomputed negatives must be an exact cache of the on-the-fly sampler."""

import gc
import json
import runpy
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
import yaml

import test_phase12 as fixture  # module import only: keeps its TestCase out of this namespace
from steam_fixtures import make_config, make_database
from steamrec.common import training_seed
from steamrec.data import negatives
from steamrec.data.sampling import NegativeSampler
from steamrec.data.snapshot import Snapshot, build_snapshot
from steamrec.features.content import build_content
from steamrec.training.engine import (TrainData, check_trial, fit, item_vector_stats,
                                      make_optimizer, model_for)


class PrecomputedNegativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = cls.tmp.name
        database, pre = make_database(root, fixture.synthetic_reviews(), fixture.GAMES, fixture.TEXTS)
        cls.config, _ = make_config(root, database, pre, epochs=2, batch_size=16,
                                    learning_rate=1.0, embedding_dimension=8)
        cls.snapshot_dir = build_snapshot(cls.config, "neg", "validation")
        build_content(cls.snapshot_dir, cls.config)
        cls.snapshot = Snapshot(cls.snapshot_dir)

    @classmethod
    def tearDownClass(cls):
        cls.snapshot.close()
        del cls.snapshot
        gc.collect()
        cls.tmp.cleanup()

    def expected(self, config, epoch):
        sampler = NegativeSampler(self.snapshot, config["sampler"], training_seed(config))
        users, items = negatives.train_positives(self.snapshot)
        draws = [sampler.draw(int(u), int(i), epoch) for u, i in zip(users, items)]
        return np.stack([d[0] for d in draws]), np.stack([d[1] for d in draws])

    def test_cache_matches_sampler_serial_and_parallel(self):
        for workers, seed in ((1, None), (2, 43)):
            config = self.config if seed is None else {**self.config, "run_seed": seed}
            negatives.generate(self.snapshot, config, epoch=1, workers=workers, log=None)
            ids, kinds, meta = negatives.load(self.snapshot, config, 1)
            want_ids, want_kinds = self.expected(config, 1)
            np.testing.assert_array_equal(ids, want_ids)
            np.testing.assert_array_equal(kinds, want_kinds)
            self.assertEqual(meta["stats"]["positive_rows"],
                             self.snapshot.manifest["stats"]["train_positive_rows"])
        # different seeds land in different caches with different draws
        a = negatives.load(self.snapshot, self.config, 1)[0]
        b = negatives.load(self.snapshot, {**self.config, "run_seed": 43}, 1)[0]
        self.assertFalse(np.array_equal(a, b))

    def test_never_overwrites_and_detects_tampering(self):
        config = {**self.config, "run_seed": 7}
        directory = negatives.generate(self.snapshot, config, epoch=1, workers=1, log=None)
        with self.assertRaises(FileExistsError):
            negatives.generate(self.snapshot, config, epoch=1, workers=1, log=None)
        path = directory / "epoch-001-ids.npy"
        data = np.load(path)
        data[0, 0] += 1
        np.save(path, data)
        with self.assertRaises(ValueError):
            negatives.load(self.snapshot, config, 1)

    def test_training_identical_with_and_without_cache(self):
        trial = {"name": "mf-bce-cache", "architecture": "mf", "objective": "bce"}
        on_fly = {**self.config, "run_seed": 11}
        cached = {**self.config, "run_seed": 11}
        root = Path(self.tmp.name)
        model_a, reports_a = fit(self.snapshot, trial, on_fly, root / "fly", 1, validate=False)
        for epoch in (1,):
            negatives.generate(self.snapshot, cached, epoch, workers=1, log=None)
        model_b, reports_b = fit(self.snapshot, trial, cached, root / "cached", 1, validate=False)
        a, b = reports_a[0]["training"], reports_b[0]["training"]
        self.assertEqual((a["negatives"], b["negatives"]), ("on-the-fly", "precomputed"))
        for key in ("loss_sum", "pairs", "positive_above_negative", "review_rows", "sampler"):
            self.assertEqual(a[key], b[key], key)
        for (name, x), (_, y) in zip(model_a.state_dict().items(), model_b.state_dict().items()):
            self.assertTrue(torch.equal(x, y), name)

    def test_adagrad_option_learns(self):
        trial = {"name": "mf-bpr-adagrad", "architecture": "mf", "objective": "bpr",
                 "optimizer": "adagrad", "learning_rate": 0.1}
        _, reports = fit(self.snapshot, trial, self.config, Path(self.tmp.name) / "adagrad", 4,
                         validate=False)
        first, last = reports[0]["training"], reports[-1]["training"]
        self.assertLess(last["mean_loss"], first["mean_loss"])
        with self.assertRaises(ValueError):
            fit(self.snapshot, {**trial, "name": "bad", "optimizer": "adam"}, self.config,
                Path(self.tmp.name) / "bad", 1, validate=False)

    def test_pilot_script_runs_the_real_trial_files(self):
        repo = Path(__file__).resolve().parents[1]
        protocol_file = Path(self.tmp.name) / "pilot-protocol.yaml"
        protocol_file.write_text(yaml.safe_dump(self.config), encoding="utf-8")
        argv = ["pilot_trials.py", "--protocol", str(protocol_file), "--snapshot", str(self.snapshot_dir),
                "--trials", *map(str, sorted((repo / "configs").glob("pilot*.yaml"))), "--run", "pilot-test"]
        with mock.patch("sys.argv", argv):
            runpy.run_path(str(repo / "scripts/pilot_trials.py"), run_name="__main__")
        summary = Path(self.config["paths"]["reports"]) / "pilot-test" / "summary.json"
        rows = json.loads(summary.read_text(encoding="utf-8"))["rows"]
        self.assertEqual(len(rows), 1 + 8 + 8 + 4 + 6 + 4)  # popularity + every variant of rounds 1-5

    def test_projection_learning_rate_is_separate(self):
        base = {"name": "hy", "architecture": "hybrid", "objective": "bpr",
                "optimizer": "adagrad", "learning_rate": 0.03}
        model = model_for(self.snapshot, base, self.config)
        self.assertEqual(len(make_optimizer(model, base, self.config).param_groups), 1)
        for name in ("adagrad", "sgd"):
            trial = {**base, "optimizer": name, "projection_learning_rate": 0.001}
            groups = make_optimizer(model, trial, self.config).param_groups
            self.assertEqual([g["lr"] for g in groups], [0.03, 0.001])
            self.assertEqual([id(p) for p in groups[1]["params"]], [id(model.projection.weight)])
            self.assertEqual({id(p) for g in groups for p in g["params"]},
                             {id(p) for p in model.parameters()})
        # Adagrad's first step is ~lr per coordinate, so each group must move by its own lr.
        optimizer = make_optimizer(model, {**base, "projection_learning_rate": 0.001}, self.config)
        before = model.projection.weight.detach().clone()
        users_before = model.users.weight.detach().clone()
        model(torch.tensor([0, 1]), torch.tensor([0, 1])).sum().backward()
        optimizer.step()
        self.assertLessEqual(float((model.projection.weight.detach() - before).abs().max()), 0.001 + 1e-6)
        self.assertGreater(float((model.users.weight.detach() - users_before).abs().max()), 0.02)
        for bad in ({**base, "projection_learning_rate": 0}, {**base, "projection_learning_rate": True},
                    {**base, "architecture": "mf", "projection_learning_rate": 0.001}):
            with self.assertRaises(ValueError):
                check_trial(bad)

    def test_item_vector_stats_measure_each_branch(self):
        trial = {"name": "hy", "architecture": "hybrid", "objective": "bce", "unseen_weight": 0.3}
        model = model_for(self.snapshot, trial, self.config)
        stats = item_vector_stats(self.snapshot, model)
        self.assertEqual(stats["learned_games"] + stats["unseen_games"], len(self.snapshot.candidates))
        self.assertGreater(stats["unseen_games"], 0)
        candidates = torch.as_tensor(self.snapshot.candidates)
        content = model.projection(model.content[candidates]).detach()
        unseen = model.item_lookup[candidates] == 0
        self.assertAlmostEqual(stats["content_norm_learned"],
                               float(content[~unseen].norm(dim=1).mean()), places=5)
        # What is reported for unseen games is exactly what the scorer uses.
        used = model.eval().item_vectors(candidates[unseen]).detach()
        self.assertAlmostEqual(stats["content_norm_unseen_used"],
                               float(used.norm(dim=1).mean()), places=5)
        mf = model_for(self.snapshot, {**trial, "architecture": "mf"}, self.config)
        self.assertNotIn("content_norm_learned", item_vector_stats(self.snapshot, mf))

    def test_train_data_keeps_review_order(self):
        data = TrainData(self.snapshot)
        self.assertEqual(data.rows, self.snapshot.manifest["stats"]["train_rows"])
        self.assertEqual(int(data.labels.sum()), self.snapshot.manifest["stats"]["train_positive_rows"])


if __name__ == "__main__":
    unittest.main()
