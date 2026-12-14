"""Online interleaving study: team-draft, credit, sign test, log, analysis and the HTTP flow."""

import gc
import json
import random
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

from steam_fixtures import make_config, make_database
from test_phase12 import GAMES, TEXTS, synthetic_reviews
from steamrec.data.snapshot import Snapshot, build_snapshot
from steamrec.features.content import build_content
from steamrec.online.analysis import analyse, sign_test
from steamrec.online.interleave import credit, team_draft
from steamrec.online.server import Study, handler_for
from steamrec.online.store import StudyLog
from steamrec.serving.bundle import export_bundle
from steamrec.training.engine import fit
from http.server import ThreadingHTTPServer

A, B = "treat", "control"


class TeamDraftTests(unittest.TestCase):
    def test_no_duplicates_balanced_and_each_team_keeps_its_order(self):
        rng = random.Random(0)
        for _ in range(300):
            items = list(range(40))
            a, b = rng.sample(items, 15), rng.sample(items, 15)
            shown = team_draft({A: a, B: b}, 10, rng)
            apps = [i for i, _ in shown]
            self.assertEqual(len(apps), 10)
            self.assertEqual(len(set(apps)), 10)
            teams = Counter(t for _, t in shown)
            self.assertLessEqual(abs(teams[A] - teams[B]), 1)
            for arm, ranking in ((A, a), (B, b)):
                mine = [i for i, t in shown if t == arm]
                self.assertEqual(mine, sorted(mine, key=ranking.index))  # drafted in the arm's own order
                # a team always drafts its best item not yet shown
                for position, (item, team) in enumerate(shown):
                    if team == arm:
                        before = {i for i, _ in shown[:position]}
                        self.assertEqual(item, next(x for x in ranking if x not in before))

    def test_identical_lists_and_coin_fairness(self):
        firsts = Counter()
        rng = random.Random(1)
        for _ in range(4000):
            shown = team_draft({A: [1, 2, 3, 4], B: [1, 2, 3, 4]}, 4, rng)
            self.assertEqual([i for i, _ in shown], [1, 2, 3, 4])  # same lists -> same shown order
            firsts[shown[0][1]] += 1
        self.assertLess(abs(firsts[A] - 2000), 200)  # coin ~ 50/50

    def test_short_lists_and_errors(self):
        shown = team_draft({A: [1], B: [2, 3, 4, 5]}, 4, random.Random(0))
        self.assertEqual(sorted(i for i, _ in shown), [1, 2, 3, 4])
        self.assertEqual(team_draft({A: [], B: []}, 5, random.Random(0)), [])
        with self.assertRaises(ValueError):
            team_draft({A: [1]}, 3, random.Random(0))

    def test_credit(self):
        shown = [(1, A), (2, B), (3, A), (4, B)]
        self.assertEqual(credit(shown, {1, 3, 4}), {A: 2, B: 1})
        self.assertEqual(credit(shown, set()), {A: 0, B: 0})


class AnalysisTests(unittest.TestCase):
    def test_sign_test_exact_values(self):
        self.assertAlmostEqual(sign_test(21, 9), 0.04277, places=4)
        self.assertAlmostEqual(sign_test(20, 10), 0.09874, places=4)
        self.assertEqual(sign_test(0, 0), 1.0)
        self.assertEqual(sign_test(5, 5), 1.0)
        self.assertAlmostEqual(sign_test(10, 0), 2 / 1024)

    def rows(self, people, like_a, like_b, seed=0):
        """Synthetic rated rounds: arm A games liked with prob like_a, arm B with like_b."""
        rng = random.Random(seed)
        out = []
        for p in range(people):
            for r in (1, 2, 3):
                shown = team_draft({A: list(range(100, 130)), B: list(range(200, 230))}, 10, rng)
                for position, (app, team) in enumerate(shown, start=1):
                    good = rng.random() < (like_a if team == A else like_b)
                    rating = "like" if good else rng.choice(("played", "dislike"))
                    out.append((f"p{p}", "it" if p % 2 else None, r, position, app, team,
                                app if team == A else None, app if team == B else None, rating))
        return out

    def test_planted_effect_is_found_and_aa_is_not(self):
        strong = analyse(self.rows(40, 0.6, 0.2), (A, B))
        self.assertEqual((strong["participants"], strong["rated_rounds"], strong["shown"]), (40, 120, 1200))
        self.assertGreater(strong["primary"]["wins"][A], strong["primary"]["wins"][B])
        self.assertLess(strong["primary"]["p_value"], 0.001)
        self.assertGreater(strong["primary"]["delta"], 0.5)
        self.assertGreater(strong["primary"]["likes_difference_per_round"]["ci95"][0], 0)
        self.assertGreater(strong["per_arm"][A]["like_rate"], strong["per_arm"][B]["like_rate"])
        self.assertEqual(set(strong["segments"]), {"it", "không trả lời"})
        same = analyse(self.rows(40, 0.4, 0.4, seed=3), (A, B))
        self.assertGreater(same["primary"]["p_value"], 0.05)
        shares = same["balance"]["share_of_shown"]
        self.assertAlmostEqual(shares[A], 0.5, delta=0.01)
        self.assertEqual(sum(r["shown"] for r in same["by_position"]), 1200)

    def test_empty_log(self):
        result = analyse([], (A, B))
        self.assertEqual((result["participants"], result["primary"]["p_value"]), (0, 1.0))
        self.assertIsNone(result["primary"]["delta"])


class StudyLogTests(unittest.TestCase):
    def test_round_trip_rate_once_and_design_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "s" / "log.sqlite"
            log = StudyLog(path, meta={"arms": [A, B], "k": 2})
            log.add_participant("p1", "it")
            rid = log.add_round("p1", 1, [5], ["RPG"], 7, [(11, A, 1, None), (12, B, None, 1)])
            self.assertEqual(log.round_apps(rid), [11, 12])
            self.assertEqual(log.rows(), [])  # nothing rated yet
            log.rate(rid, {11: "like", 12: "dislike"})
            with self.assertRaises(ValueError):
                log.rate(rid, {11: "like", 12: "like"})
            self.assertEqual(log.rows(), [("p1", "it", 1, 1, 11, A, 1, None, "like"),
                                          ("p1", "it", 1, 2, 12, B, None, 1, "dislike")])
            self.assertEqual(log.counts(), {"participants": 1, "rounds": 1, "rated_rounds": 1})
            self.assertEqual(log.shown_apps("p1"), {11, 12})
            log.close()
            StudyLog(path, meta={"arms": [A, B], "k": 2}).close()  # same design: reopens
            with self.assertRaises(ValueError):
                StudyLog(path, meta={"arms": [A, B], "k": 3})


class StudyServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.database, pre = make_database(root, synthetic_reviews(), GAMES, TEXTS)
        config, _ = make_config(root, cls.database, pre, epochs=2, batch_size=32,
                                learning_rate=1.0, embedding_dimension=8)
        test_dir = build_snapshot(config, "fx", "test")
        build_content(test_dir, config)
        trials = [{"name": "mf-bpr-s", "architecture": "mf", "objective": "bpr"},
                  {"name": "hybrid-bce-s", "architecture": "hybrid", "objective": "bce"}]
        snapshot = Snapshot(test_dir)
        checkpoints = {}
        for trial in trials:
            path = root / "ckpt" / f"{trial['name']}.pt"
            fit(snapshot, trial, config, root / "reports" / trial["name"], 2, validate=False, checkpoint=path)
            checkpoints[trial["name"]] = path
        snapshot.close()
        cls.bundle = root / "bundle"
        export_bundle(test_dir, config, trials, {"mf+bpr": ("mf-bpr-s", checkpoints["mf-bpr-s"]),
                                                 "hybrid+bce": ("hybrid-bce-s", checkpoints["hybrid-bce-s"])},
                      cls.bundle)
        cls.config = {"bundle": str(cls.bundle), "database": str(cls.database), "study": "t",
                      "log_dir": str(root / "online"), "arms": ["hybrid+bce", "mf+bpr"], "k": 4, "pool": 8,
                      "rounds": 2, "min_picks": 1, "max_picks": 3, "min_tag_games": 1}

    @classmethod
    def tearDownClass(cls):
        gc.collect()
        cls.tmp.cleanup()

    def test_http_flow(self):
        study = Study(self.config)
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler_for(study))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{server.server_address[1]}"

        def call(path, body=None):
            data = None if body is None else json.dumps(body).encode()
            request = urllib.request.Request(base + "/api/online/" + path, data=data,
                                             headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(request) as res:
                    return res.status, json.loads(res.read())
            except urllib.error.HTTPError as err:
                return err.code, json.loads(err.read())

        try:
            status, info = call("info")
            self.assertEqual((status, info["rounds"], info["k"]), (200, 2, 4))
            self.assertNotIn("arms", info)  # the page never learns the arms
            self.assertFalse(info["allow_tags"])  # default: games only
            self.assertEqual(call("start", {"gamer_level": "bad"})[0], 400)
            _, start = call("start", {"gamer_level": "it"})
            me = start["participant"]
            self.assertEqual(call("round", {"participant": "nobody", "games": [2]})[0], 404)
            self.assertEqual(call("round", {"participant": me, "games": []})[0], 400)  # too few picks
            self.assertEqual(call("round", {"participant": me, "games": [1, 2, 3, 4]})[0], 400)  # too many
            self.assertEqual(call("round", {"participant": me, "games": [2], "tags": ["nope"]})[0], 400)
            status, first = call("round", {"participant": me, "games": [2, 3]})
            self.assertEqual((status, first["round_no"], len(first["items"])), (200, 1, 4))
            apps = [i["app_id"] for i in first["items"]]
            self.assertFalse({2, 3} & set(apps))  # picked games are never shown
            self.assertTrue(all("team" not in i and "arm" not in i for i in first["items"]))
            _, again = call("round", {"participant": me, "games": [15]})  # pending round comes back
            self.assertEqual((again["round_id"], [i["app_id"] for i in again["items"]]), (first["round_id"], apps))
            _, where = call("resume", {"participant": me})
            self.assertEqual(where["pending"]["round_id"], first["round_id"])
            partial = {str(a): "like" for a in apps[:-1]}
            self.assertEqual(call("feedback", {"participant": me, "round_id": first["round_id"],
                                               "ratings": partial})[0], 400)
            bad = {str(a): "love" for a in apps}
            self.assertEqual(call("feedback", {"participant": me, "round_id": first["round_id"],
                                               "ratings": bad})[0], 400)
            ratings = {str(a): ("like" if n % 2 else "dislike") for n, a in enumerate(apps)}
            status, done = call("feedback", {"participant": me, "round_id": first["round_id"], "ratings": ratings})
            self.assertEqual((status, done), (200, {"done": False, "next_round": 2}))
            self.assertEqual(call("feedback", {"participant": me, "round_id": first["round_id"],
                                               "ratings": ratings})[0], 400)  # rated once
            _, where = call("resume", {"participant": me})
            self.assertEqual((where["pending"], where["next_round"]), (None, 2))
            _, second = call("round", {"participant": me, "games": [2, 3]})
            self.assertFalse(set(apps) & {i["app_id"] for i in second["items"]})  # no repeats for a person
            ratings2 = {str(i["app_id"]): "played" for i in second["items"]}
            _, done = call("feedback", {"participant": me, "round_id": second["round_id"], "ratings": ratings2})
            self.assertEqual(done, {"done": True, "next_round": None})
            self.assertEqual(call("round", {"participant": me, "games": [2]})[0], 400)  # all rounds done
            other = call("start", {})[1]["participant"]
            self.assertEqual(call("feedback", {"participant": other, "round_id": first["round_id"],
                                               "ratings": ratings})[0], 404)  # not their round
            _, status_counts = call("status")
            self.assertEqual(status_counts, {"participants": 2, "rounds": 2, "rated_rounds": 2})
            rows = study.log.rows()
            self.assertEqual(len(rows), 8)
            result = analyse(rows, study.design["arms"], study.log.overlaps(), study.design["k"])
            self.assertEqual(len(result["overlap_top_k"]["distribution"]), 5)
            self.assertEqual(sum(result["overlap_top_k"]["distribution"]), 2)
            self.assertEqual((result["participants"], result["rated_rounds"]), (1, 2))
            for path in ("/", "/app.js", "/style.css"):
                with urllib.request.urlopen(base + path) as res:
                    self.assertEqual(res.status, 200)
            with self.assertRaises(urllib.error.HTTPError):
                urllib.request.urlopen(base + "/%2e%2e/server.py")
        finally:
            server.shutdown()
            server.server_close()
            study.close()
        with self.assertRaises(ValueError):  # same study name, different design
            Study({**self.config, "k": 5}).close()


if __name__ == "__main__":
    unittest.main()
