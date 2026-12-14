"""Serving bundle and local demo on the synthetic two-taste world of test_phase12."""

import gc
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
import torch

from steam_fixtures import make_config, make_database
from test_phase12 import GAMES, TEXTS, synthetic_reviews
from steamrec.data.snapshot import Snapshot, build_snapshot
from steamrec.features.content import build_content
from steamrec.evaluation.paired import bundle_per_user
from steamrec.evaluation.ranking import evaluate
from steamrec.serving.bundle import POPULARITY, Bundle, export_bundle
from steamrec.serving.demo import Demo, handler_for, plain
from steamrec.training.engine import fit, load_model

TRIALS = [{"name": "mf-bpr-s", "architecture": "mf", "objective": "bpr"},
          {"name": "hybrid-bce-s", "architecture": "hybrid", "objective": "bce"}]


class ServingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.database, pre = make_database(root, synthetic_reviews(), GAMES, TEXTS)
        cls.config, _ = make_config(root, cls.database, pre, epochs=2, batch_size=32,
                                    learning_rate=1.0, embedding_dimension=8)
        cls.test_dir = build_snapshot(cls.config, "fx", "test")
        build_content(cls.test_dir, cls.config)
        snapshot = Snapshot(cls.test_dir)
        cls.checkpoints = {}
        for trial in TRIALS:
            path = root / "ckpt" / f"{trial['name']}.pt"
            fit(snapshot, trial, cls.config, root / "reports" / trial["name"], 2, validate=False, checkpoint=path)
            cls.checkpoints[trial["name"]] = path
        snapshot.close()
        cls.out = root / "bundle"
        cls.manifest = export_bundle(cls.test_dir, cls.config, TRIALS, {
            "mf+bpr": ("mf-bpr-s", cls.checkpoints["mf-bpr-s"]),
            "hybrid+bce": ("hybrid-bce-s", cls.checkpoints["hybrid-bce-s"])}, cls.out)
        cls.bundle = Bundle(cls.out)
        cls.snapshot = Snapshot(cls.test_dir)

    @classmethod
    def tearDownClass(cls):
        cls.snapshot.close()
        del cls.bundle, cls.snapshot
        gc.collect()
        cls.tmp.cleanup()

    def test_manifest_and_users(self):
        m = self.manifest
        self.assertEqual(m["cutoff"], self.config["T2"])
        self.assertEqual(set(m["models"]), {"mf+bpr", "hybrid+bce"})
        self.assertEqual(m["users"], 40)  # every synthetic user has a positive review after T2
        ids = np.asarray(self.bundle.user_ids)
        self.assertTrue(np.all(np.diff(ids) > 0))
        self.assertEqual(self.bundle.model_names, ["mf+bpr", "hybrid+bce", POPULARITY])
        self.assertIsNone(self.bundle.row(10 ** 9))

    def test_scores_match_model_and_reviewed_games_are_never_ranked(self):
        for label, name in (("mf+bpr", "mf-bpr-s"), ("hybrid+bce", "hybrid-bce-s")):
            trial = next(t for t in TRIALS if t["name"] == name)
            model = load_model(self.snapshot, trial, self.config, self.checkpoints[name])
            for user_id in (1, 2, 17):
                row = self.bundle.row(user_id)
                user_idx = int(np.load(self.out / "user_idx.npy")[row])
                ranked, used = self.bundle.recommend(user_id, label, 50)
                self.assertEqual(used, label)
                items = [r["item_idx"] for r in ranked]
                reviewed = set(np.asarray(self.snapshot.row("reviewed", user_idx)).tolist())
                self.assertFalse(reviewed & set(items))
                self.assertTrue(set(items) <= set(self.snapshot.candidates.tolist()))
                self.assertEqual(len(items), len(self.snapshot.candidates) - len(reviewed))
                with torch.no_grad():
                    expected = model(torch.full((len(items),), user_idx), torch.as_tensor(items)).numpy()
                np.testing.assert_allclose([r["score"] for r in ranked], expected, rtol=2e-2, atol=2e-3)
                scores = [r["score"] for r in ranked]
                self.assertEqual(scores, sorted(scores, reverse=True))

    def test_unknown_user_gets_popularity_minus_excluded(self):
        ranked, used = self.bundle.recommend(10 ** 9, "mf+bpr", 5, exclude_apps=[1, 2])
        self.assertEqual(used, POPULARITY)
        apps = [r["app_id"] for r in ranked]
        self.assertFalse({1, 2} & set(apps))
        pops = [r["score"] for r in ranked]
        self.assertEqual(pops, sorted(pops, reverse=True))
        with self.assertRaises(KeyError):
            self.bundle.recommend(1, "no-such-model", 5)

    def test_export_checks_identity_and_never_overwrites(self):
        with self.assertRaises(ValueError):  # an MF checkpoint under another trial's identity
            export_bundle(self.test_dir, self.config, [{**TRIALS[0], "learning_rate": 0.5}],
                          {"x": ("mf-bpr-s", self.checkpoints["mf-bpr-s"])}, Path(self.tmp.name) / "bad")
        with self.assertRaises(FileExistsError):
            export_bundle(self.test_dir, self.config, TRIALS, {}, self.out)

    def test_per_user_metrics_match_evaluator_and_bundle(self):
        ks = self.config["evaluation"]["ks"]
        user_idx = np.load(self.out / "user_idx.npy")
        for label, name in (("mf+bpr", "mf-bpr-s"), (POPULARITY, None)):
            model = None
            if name:
                trial = next(t for t in TRIALS if t["name"] == name)
                model = load_model(self.snapshot, trial, self.config, self.checkpoints[name])
            users = {}
            report = evaluate(self.snapshot, model, self.config, per_user=users)
            self.assertEqual(len(users["user_idx"]), report["groups"]["all"]["users"])
            from_bundle = bundle_per_user(self.bundle, label, ks, batch=7)
            np.testing.assert_array_equal(user_idx[from_bundle["row"]], users["user_idx"])
            for k in ks:
                for metric in (f"NDCG@{k}", f"Recall@{k}"):
                    self.assertAlmostEqual(users[metric].mean(), report["groups"]["all"][metric], places=12)
                    tolerance = 0 if name is None else 0.05  # float16 user vectors may swap near ties
                    np.testing.assert_allclose(from_bundle[metric].mean(), users[metric].mean(), atol=tolerance)
            if name is None:
                for metric in users:
                    if metric != "user_idx":
                        np.testing.assert_array_equal(from_bundle[metric], users[metric])

    def test_onboarding_similarity(self):
        space, farm = set(range(1, 11)), set(range(11, 21))
        for label in ("hybrid+bce", "mf+bpr"):
            ranked, used, ignored = self.bundle.similar(label, [2, 3], k=5)
            apps = [r["app_id"] for r in ranked]
            self.assertEqual((used, ignored), (label, []))
            self.assertFalse({2, 3} & set(apps))  # picked games are never returned
            if label == "hybrid+bce":  # content separates the two tastes; the tiny MF fixture does not
                self.assertGreaterEqual(len(space & set(apps)), 4, (label, apps))
            scores = [r["score"] for r in ranked]
            self.assertEqual(scores, sorted(scores, reverse=True))
            self.assertLessEqual(max(scores), 1 + 1e-6)  # cosine
            ranked, used, _ = self.bundle.similar(label, groups=[sorted(farm)], k=5)
            self.assertEqual(used, label)
            if label == "hybrid+bce":
                self.assertGreaterEqual(len(farm & {r["app_id"] for r in ranked}), 4, label)
        ranked, used, ignored = self.bundle.similar("hybrid+bce", [], k=5)  # nothing picked
        popular, _ = self.bundle.recommend(10 ** 9, "hybrid+bce", 5)
        self.assertEqual((used, [r["app_id"] for r in ranked]), (POPULARITY, [r["app_id"] for r in popular]))
        ranked, used, ignored = self.bundle.similar("hybrid+bce", [10 ** 6], k=5)  # not a game of the bundle
        self.assertEqual((used, ignored), (POPULARITY, [10 ** 6]))
        with self.assertRaises(KeyError):
            self.bundle.similar(POPULARITY, [2])

    def test_demo_api(self):
        config = {"bundle": str(self.out), "database": str(self.database), "default_model": "mf+bpr",
                  "top_k": 5, "max_k": 20}
        demo = Demo(config)
        user = demo.user(3)
        self.assertTrue(user["in_bundle"])
        self.assertEqual(user["before_cutoff"] + user["after_cutoff"], len(user["reviews"]))
        self.assertGreaterEqual(user["after_cutoff"], 1)
        recs = demo.recommend(3, "hybrid+bce", 20)
        before = {r["app_id"] for r in user["reviews"] if not r["after_cutoff"]}
        self.assertFalse(before & {i["app_id"] for i in recs["items"]})
        self.assertEqual(recs["hits"], sum(i["hit"] for i in recs["items"]))
        self.assertIsNone(demo.user(10 ** 9))

        server = ThreadingHTTPServer(("127.0.0.1", 0), handler_for(demo))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_address[1]}"

        def get(path):
            try:
                with urllib.request.urlopen(base + path) as res:
                    return res.status, res.read()
            except urllib.error.HTTPError as err:
                return err.code, err.read()

        try:
            status, body = get("/api/info")
            self.assertEqual(status, 200)
            self.assertEqual(json.loads(body)["cutoff"], self.config["T2"])
            status, body = get("/api/recommend?id=3&model=mf%2Bbpr&k=5")
            self.assertEqual((status, len(json.loads(body)["items"])), (200, 5))
            self.assertEqual(get("/api/recommend?id=3&model=nope")[0], 400)
            self.assertEqual(get("/api/recommend?id=3&k=999")[0], 400)
            self.assertEqual(get("/api/user?id=abc")[0], 400)
            self.assertEqual(get("/api/user?id=999999999")[0], 404)
            status, body = get("/api/onboard?k=4")  # nothing picked: popularity
            body = json.loads(body)
            self.assertEqual((status, body["mode"], len(body["items"])), (200, "popularity", 4))
            status, body = get("/api/onboard?game=2&game=3&game=2&k=4")
            body = json.loads(body)
            self.assertEqual((status, body["mode"], body["model"]), (200, "similar", "mf+bpr"))
            self.assertEqual([g["app_id"] for g in body["picked"]["games"]], [2, 3])
            self.assertFalse({2, 3} & {i["app_id"] for i in body["items"]})
            self.assertEqual(get("/api/onboard?game=abc")[0], 400)
            self.assertEqual(get("/api/onboard?tag=no-such-tag")[0], 400)
            self.assertEqual(get("/api/onboard?" + "&".join(f"game={g}" for g in range(1, 8)))[0], 400)
            status, body = get("/api/search?q=&n=3")
            self.assertEqual((status, len(json.loads(body)["games"])), (200, 3))
            self.assertEqual(json.loads(get("/api/tags")[1]), {"tags": []})  # fixture has no store tags
            # list pages: every user / every game, with counts of the dataset's reviews
            status, body = get("/api/users?size=2&page=1&sort=id")
            body = json.loads(body)
            total_users = demo.query("SELECT count(*) FROM users")[0][0]
            self.assertEqual((status, body["total"], len(body["users"])), (200, total_users, 2))
            ids = [u["user_id"] for u in body["users"]]
            self.assertEqual(ids, sorted(ids))
            for u in body["users"]:
                n = demo.query("SELECT count(*) FROM interactions WHERE user_id = ?", [u["user_id"]])[0][0]
                self.assertEqual((u["reviews"], u["before_cutoff"] + u["after_cutoff"]), (n, n))
                self.assertEqual(u["in_bundle"], demo.bundle.row(u["user_id"]) is not None)
            body = json.loads(get("/api/users?bundle=1&size=200")[1])
            self.assertEqual(body["total"], len(demo.bundle.user_ids))
            self.assertTrue(all(u["in_bundle"] for u in body["users"]))
            body = json.loads(get("/api/users?q=3&size=200")[1])
            self.assertTrue(body["users"] and all("3" in str(u["user_id"]) for u in body["users"]))
            self.assertEqual(get("/api/users?q=abc")[0], 400)
            self.assertEqual(get("/api/users?sort=nope")[0], 400)
            status, body = get("/api/games?size=3&page=2")
            body = json.loads(body)
            self.assertEqual((status, body["total"], len(body["games"])), (200, len(demo.catalog.games), 3))
            body = json.loads(get("/api/games?size=200")[1])
            counts = [g["reviews"] for g in body["games"]]
            self.assertEqual(counts, sorted(counts, reverse=True))
            self.assertEqual(sum(counts), demo.query("SELECT count(*) FROM interactions")[0][0])
            first = body["games"][0]
            body = json.loads(get(f"/api/games?q={first['app_id']}")[1])
            self.assertIn(first["app_id"], [g["app_id"] for g in body["games"]])
            body = json.loads(get("/api/games?scope=learned&size=200")[1])
            self.assertTrue(all(g["learned"] and g["candidate"] for g in body["games"]))
            self.assertEqual(get("/api/games?scope=nope")[0], 400)
            self.assertEqual(json.loads(get(f"/api/game?id={first['app_id']}")[1])["reviews"], first["reviews"])
            self.assertEqual(get("/api/catalog_tags")[0], 200)
            self.assertEqual(plain(" The Witcher®  3:	Wild Hunt™ "), "the witcher 3: wild hunt")
            self.assertEqual(get("/")[0], 200)
            self.assertEqual(get("/app.js")[0], 200)
            self.assertEqual(get("/../demo.py")[0], 404)
            self.assertEqual(get("/%2e%2e/demo.py")[0], 404)
        finally:
            server.shutdown()
            server.server_close()
            demo.con.close()


if __name__ == "__main__":
    unittest.main()
