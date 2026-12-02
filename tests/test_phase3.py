"""Phase 3 (Hybrid + InfoNCE) on the synthetic two-taste world of test_phase12."""

import gc
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from steam_fixtures import make_config, make_database
from test_phase12 import GAMES, TEXTS, synthetic_reviews
from steamrec.data.snapshot import Snapshot, build_snapshot
from steamrec.features.content import build_content
from steamrec.losses.objectives import bpr, infonce
from steamrec.training import engine
from steamrec.training.engine import check_trial, fit
from steamrec.training.suite import family, run_test, run_validation, trials_from

SAMPLER = {"explicit_weight": 1.0, "unknown_weight": 0.25}


def infonce_trial(**extra):
    return {"name": "hybrid-infonce-x", "architecture": "hybrid", "objective": "infonce",
            "temperature": 0.5, **extra}


class InfoNCELossTests(unittest.TestCase):
    def test_matches_formula(self):
        p, n, w, t = torch.tensor([2.0]), torch.tensor([[0.5, 9.0, 1.0]]), torch.tensor([[1.0, 0.0, 0.25]]), 0.5
        expected = -math.log(math.exp(2 / t) / (math.exp(2 / t) + 1.0 * math.exp(0.5 / t) + 0.25 * math.exp(1 / t)))
        self.assertAlmostEqual(infonce(p, n, w, t).item(), expected, places=5)

    def test_one_negative_weight_one_is_bpr_on_scaled_scores(self):
        torch.manual_seed(0)
        p, n, t = torch.randn(7), torch.randn(7, 1), 0.3
        self.assertAlmostEqual(infonce(p, n, torch.ones(7, 1), t).item(),
                               bpr(p / t, n / t, torch.ones(7, 1)).item(), places=5)

    def test_rows_without_negatives_are_skipped_and_gradients_finite(self):
        p = torch.tensor([1.0, 3.0], requires_grad=True)
        n = torch.tensor([[0.0, 2.0], [5.0, 5.0]], requires_grad=True)
        w = torch.tensor([[1.0, 0.0], [0.0, 0.0]])
        loss = infonce(p, n, w, 1.0)
        self.assertAlmostEqual(loss.item(), math.log(1 + math.exp(-1)), places=5)
        loss.backward()
        self.assertTrue(torch.isfinite(p.grad).all() and torch.isfinite(n.grad).all())
        self.assertEqual(n.grad[0, 1].item(), 0)  # padding slot gets no gradient
        self.assertEqual(infonce(p, n, torch.zeros(2, 2), 1.0).item(), 0)
        with self.assertRaises(ValueError):
            infonce(p, n, w, 0.0)

    def test_source_weights(self):
        w = torch.tensor([[1.0, 0.25, 0.0, 0.25]])
        same = engine.infonce_weights(w, infonce_trial(), SAMPLER)
        self.assertTrue(torch.equal(same, w))
        chosen = engine.infonce_weights(w, infonce_trial(infonce_weights={"unknown": 1.0, "explicit": 2.0}), SAMPLER)
        self.assertTrue(torch.equal(chosen, torch.tensor([[2.0, 1.0, 0.0, 1.0]])))
        with self.assertRaises(ValueError):  # a weight that is neither source
            engine.infonce_weights(torch.tensor([[0.5]]), infonce_trial(), SAMPLER)
        with self.assertRaises(ValueError):  # sources cannot be told apart
            engine.infonce_weights(w, infonce_trial(infonce_weights={"unknown": 2.0}),
                                   {"explicit_weight": 1.0, "unknown_weight": 1.0})

    def test_trial_checks(self):
        check_trial(infonce_trial(infonce_weights={"unknown": 1.0}))
        for bad in ({"temperature": None}, {"temperature": 0}, {"temperature": True},
                    {"infonce_weights": {"semantic": 1.0}}, {"infonce_weights": {"unknown": -1.0}}):
            with self.assertRaises(ValueError, msg=bad):
                check_trial(infonce_trial(**bad))
        with self.assertRaises(ValueError):  # temperature means nothing for BPR/BCE
            check_trial({"name": "x", "architecture": "hybrid", "objective": "bpr", "temperature": 0.5})

    def test_phase3_config_reuses_locked_hybrid(self):
        trials = trials_from(["configs/mf.yaml", "configs/hybrid.yaml", "configs/hybrid-infonce.yaml"])
        hybrid = {t["objective"]: t for t in trials if t["name"] in ("hybrid-bce", "hybrid-bpr")}
        infonce_trials = [t for t in trials if t["objective"] == "infonce"]
        self.assertGreaterEqual(len(infonce_trials), 2)
        shared = ("architecture", "id_dropout", "unseen_weight", "optimizer", "learning_rate",
                  "projection_learning_rate")
        for trial in infonce_trials:  # only the loss (and its own knobs) differ from Hybrid+BPR
            self.assertEqual({k: trial.get(k) for k in shared}, {k: hybrid["bpr"].get(k) for k in shared})
            self.assertEqual(set(trial) - set(hybrid["bpr"]) - {"temperature", "infonce_weights"}, set())


class FakeData:
    def __init__(self, users, items, labels):
        self.users, self.items = np.array(users), np.array(items)
        self.labels = np.array(labels, dtype=bool)


class FakeModel:
    """score_matrix = user index * 10 + item index, to read slots back easily."""

    def score_matrix(self, users, items):
        return (users[:, None] * 10 + items[None, :]).float()


class BatchNegativeTests(unittest.TestCase):
    # user 0 likes games 1, 2; user 1 likes game 2 and disliked game 3 (False review).
    data = FakeData([0, 0, 1, 1], [1, 2, 2, 3], [True, True, True, False])

    def test_lookup_uses_true_train_reviews_only(self):
        context = engine.BatchNegatives(self.data, 5, "cpu")
        users, items = torch.tensor([[0], [1]]), torch.tensor([[1, 2, 3, 4]])
        expected = torch.tensor([[True, True, False, False], [False, True, False, False]])
        self.assertTrue(torch.equal(context.is_positive(users, items), expected))
        share = torch.exp(context.log_share)
        self.assertAlmostEqual(share[2].item(), 2 / 3, places=5)
        self.assertAlmostEqual(share[1].item(), 1 / 3, places=5)

    def test_columns_drop_known_positives_and_apply_logq(self):
        context = engine.BatchNegatives(self.data, 5, "cpu")
        pu, pi = torch.tensor([0, 1]), torch.tensor([1, 2])
        trial = infonce_trial(batch_negatives=True)
        scores, weights = engine.batch_columns(FakeModel(), pu, pi, trial, 0.5, context)
        # user 0: games 1 and 2 are its own positives; user 1: game 1 is a valid negative, 2 its own.
        self.assertTrue(torch.equal(weights, torch.tensor([[0.0, 0.0], [1.0, 0.0]])))
        self.assertTrue(torch.equal(scores, torch.tensor([[1.0, 2.0], [11.0, 12.0]])))
        trial = infonce_trial(batch_negatives=True, logq=1.0, batch_negative_weight=0.5)
        scores, weights = engine.batch_columns(FakeModel(), pu, pi, trial, 0.5, context)
        self.assertAlmostEqual(scores[1, 0].item(), 11 - 0.5 * math.log(1 / 3), places=4)
        self.assertEqual(weights[1, 0].item(), 0.5)

    def test_trial_checks_and_family(self):
        check_trial(infonce_trial(batch_negatives=True, logq=1.0))
        check_trial({"name": "x", "architecture": "hybrid", "objective": "bpr", "batch_negatives": True})
        for bad in ({"logq": 1.0}, {"batch_negative_weight": 1.0}, {"batch_negatives": 1},
                    {"batch_negatives": True, "logq": -1}, {"batch_negatives": True, "batch_negative_weight": 0}):
            with self.assertRaises(ValueError, msg=bad):
                check_trial(infonce_trial(**bad))
        for bad in ({"objective": "bce", "batch_negatives": True},
                    {"objective": "bpr", "batch_negatives": True, "logq": 1.0}):
            with self.assertRaises(ValueError, msg=bad):
                check_trial({"name": "x", "architecture": "hybrid", **bad})
        self.assertEqual(family(infonce_trial(batch_negatives=True)), "hybrid+infonce+batch")
        self.assertEqual(family(infonce_trial(batch_negatives=False)), "hybrid+infonce")

    def test_batchneg_config_matches_controls(self):
        trials = trials_from(["configs/mf-e6.yaml", "configs/hybrid-e6.yaml", "configs/hybrid-batchneg.yaml"])
        batch = [t for t in trials if t.get("batch_negatives")]
        self.assertEqual({family(t) for t in batch}, {"hybrid+bpr+batch", "hybrid+infonce+batch"})
        control = next(t for t in trials if t["name"] == "hybrid-bpr-e6")
        shared = ("architecture", "id_dropout", "unseen_weight", "optimizer", "learning_rate",
                  "projection_learning_rate", "epochs")
        for trial in batch:  # only the loss and the negative source differ from Hybrid+BPR
            self.assertEqual({k: trial.get(k) for k in shared}, {k: control.get(k) for k in shared})


class InfoNCETrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = cls.tmp.name
        database, pre = make_database(root, synthetic_reviews(), GAMES, TEXTS)
        cls.config, _ = make_config(root, database, pre, epochs=2, batch_size=32,
                                    learning_rate=1.0, embedding_dimension=8)
        cls.val_dir = build_snapshot(cls.config, "fx", "validation")
        cls.test_dir = build_snapshot(cls.config, "fx", "test")
        build_content(cls.val_dir, cls.config)
        build_content(cls.test_dir, cls.config)
        cls.val = Snapshot(cls.val_dir)

    @classmethod
    def tearDownClass(cls):
        cls.val.close()
        del cls.val
        gc.collect()
        cls.tmp.cleanup()

    def test_training_learns_taste_groups(self):
        config = {**self.config, "execution": {**self.config["execution"], "epochs": 6}}
        _, reports = fit(self.val, infonce_trial(), config, Path(self.tmp.name) / "learn", 6)
        first, last = reports[0]["training"], reports[-1]["training"]
        self.assertLess(last["mean_loss"], first["mean_loss"])
        self.assertGreater(last["positive_above_negative_rate"], first["positive_above_negative_rate"])
        self.assertEqual(reports[-1]["evaluation"]["evaluation_coverage"]["evaluated_users"], 40)

    def test_batch_negatives_train(self):
        config = {**self.config, "execution": {**self.config["execution"], "epochs": 4}}
        for trial in (infonce_trial(name="hybrid-infonce-batch", batch_negatives=True, logq=0.5),
                      {"name": "hybrid-bpr-batch", "architecture": "hybrid", "objective": "bpr",
                       "batch_negatives": True}):
            _, reports = fit(self.val, trial, config, Path(self.tmp.name) / trial["name"], 4)
            first, last = reports[0]["training"], reports[-1]["training"]
            self.assertLess(last["mean_loss"], first["mean_loss"], trial["name"])
            self.assertEqual(reports[-1]["evaluation"]["evaluation_coverage"]["evaluated_users"], 40)

    def test_suite_selects_infonce_and_reports_contrasts(self):
        trials = trials_from(["configs/mf.yaml", "configs/hybrid.yaml", "configs/hybrid-infonce.yaml"])
        locked = run_validation(self.val_dir, self.config, trials, "phase3-suite")
        self.assertIn(locked["selected"]["hybrid+infonce"]["trial"]["name"],
                      {t["name"] for t in trials if t["objective"] == "infonce"})
        comparison = run_test(self.test_dir, self.val_dir, self.config, trials, "phase3-suite")
        self.assertEqual(set(comparison["differences"]),
                         {"hybrid+bce minus mf+bce", "hybrid+bpr minus mf+bpr",
                          "hybrid+infonce minus hybrid+bpr", "hybrid+infonce minus hybrid+bce"})
        for row in comparison["rows"]:
            self.assertEqual(row["evaluation"]["evaluation_coverage"]["evaluated_users"], 40)


if __name__ == "__main__":
    unittest.main()
