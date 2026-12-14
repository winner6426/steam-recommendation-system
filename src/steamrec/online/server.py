"""Online interleaving study server (stdlib HTTP), separate from the demo page.

A participant (anonymous token) does `rounds` rounds. Each round: pick games (and tags only when
`allow_tags`; the tag path of Bundle.similar gave off-topic lists in a manual check) they like ->
both arms rank candidates by item-to-item similarity to the picks (Bundle.similar, the demo's
new-user path) -> team-draft interleaving of the two lists into `k` games shown blind -> the
participant rates every game like / played / dislike. Picked games and games shown in earlier rounds
of the same person are removed from both lists before interleaving.

JSON API (all under /api/online/):
  GET  info                       study design shown to the page (no arm names)
  GET  search?q=&n=               candidate games by title (reuses Demo.search)
  GET  tags                       store tags (reuses Demo.tags)
  GET  status                     counts only (no per-arm result while the study runs)
  POST start     {gamer_level}    -> {participant}
  POST resume    {participant}    -> {pending, next_round, done} for a page that reloads
  POST round     {participant, games, tags} -> {round_id, round_no, items}; a pending (unrated)
                                     round is returned again instead of drawing a new one
  POST feedback  {participant, round_id, ratings: {app_id: like|played|dislike}} -> {done, next_round}
"""

import json
import mimetypes
import secrets
import random
import socket
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from steamrec.online.interleave import team_draft
from steamrec.online.store import RATINGS, StudyLog
from steamrec.serving.demo import Demo

WEB = Path(__file__).with_name("web")
GAMER_LEVELS = ("it", "thinh-thoang", "thuong-xuyen")
MAX_BODY = 64 * 1024


def design(config):
    """The parts of the config that define the study; fixed by the first run of a study log."""
    return {"arms": list(config["arms"]), "k": int(config["k"]), "pool": int(config["pool"]),
            "rounds": int(config["rounds"]), "bundle": str(config["bundle"]),
            "min_picks": int(config["min_picks"]), "max_picks": int(config["max_picks"]),
            "allow_tags": bool(config.get("allow_tags", False))}


class Study:
    def __init__(self, config, root=".", log_path=None):
        root = Path(root)
        self.config = config
        self.design = design(config)
        arms = self.design["arms"]
        if len(arms) != 2 or arms[0] == arms[1]:
            raise ValueError("arms must name two different models")
        demo_config = {**config, "default_model": arms[0], "onboarding_model": arms[0]}
        self.demo = Demo(demo_config, root)
        try:
            missing = [a for a in arms if a not in self.demo.bundle.models]
            if missing:
                raise ValueError(f"arms not in the bundle: {missing}; bundle has {list(self.demo.bundle.models)}")
            self.design["bundle_cutoff"] = self.demo.bundle.manifest["cutoff"]
            self.design["bundle_models"] = {a: self.demo.bundle.manifest["models"][a]["trial"]["name"]
                                            for a in arms}
            log_path = log_path or root / config["log_dir"] / config["study"] / "log.sqlite"
            self.log = StudyLog(log_path, meta={**self.design, "study": config["study"]})
        except Exception:
            self.demo.con.close()
            raise
        self.rng = random.SystemRandom()

    def close(self):
        self.log.close()
        self.demo.con.close()

    def info(self):
        d = self.design
        return {"study": self.config["study"], "rounds": d["rounds"], "k": d["k"],
                "min_picks": d["min_picks"], "max_picks": d["max_picks"], "cutoff": d["bundle_cutoff"],
                "allow_tags": d["allow_tags"],
                "gamer_levels": list(GAMER_LEVELS)}

    def start(self, gamer_level=None):
        if gamer_level not in (None, "", *GAMER_LEVELS):
            raise ValueError("gamer_level không hợp lệ")
        participant = secrets.token_urlsafe(12)
        self.log.add_participant(participant, gamer_level or None)
        return {"participant": participant}

    def _participant(self, participant):
        if not isinstance(participant, str) or not self.log.has_participant(participant):
            raise LookupError("Không tìm thấy người tham gia; hãy bắt đầu lại")
        return participant

    def _cards(self, round_id):
        return [{"position": p, **self.demo.catalog.card(a)}
                for p, a in enumerate(self.log.round_apps(round_id), start=1)]

    def _pending(self, participant):
        pending = [r for r in self.log.rounds_of(participant) if r[2] is None]
        if not pending:
            return None
        round_id, round_no, _ = pending[0]
        return {"round_id": round_id, "round_no": round_no, "rounds": self.design["rounds"],
                "items": self._cards(round_id), "repeated": True}

    def resume(self, participant):
        """Where a returning page continues: a pending round, the next round to pick, or done."""
        participant = self._participant(participant)
        pending = self._pending(participant)
        if pending:
            return {"pending": pending, "next_round": None, "done": False}
        rated = len(self.log.rounds_of(participant))
        done = rated >= self.design["rounds"]
        return {"pending": None, "next_round": None if done else rated + 1, "done": done}

    def round(self, participant, games, tags):
        participant = self._participant(participant)
        pending = self._pending(participant)
        if pending:  # refresh / double submit: same round again, never a new draw
            return pending
        done = self.log.rounds_of(participant)
        if len(done) >= self.design["rounds"]:
            raise ValueError("Bạn đã hoàn thành tất cả các vòng")
        games = list(dict.fromkeys(int(g) for g in games))
        tags = list(dict.fromkeys(str(t).strip() for t in tags if str(t).strip()))
        if not self.design["min_picks"] <= len(games) + len(tags) <= self.design["max_picks"]:
            raise ValueError(f"Chọn từ {self.design['min_picks']} đến {self.design['max_picks']} game hoặc tag")
        if tags and not self.design["allow_tags"]:
            raise ValueError("Thử nghiệm này chỉ cho chọn game, không chọn tag")
        unknown = [t for t in tags if t not in self.demo.tag_games]
        if unknown:
            raise ValueError(f"Tag không có trong danh sách: {', '.join(unknown)}")
        bundle = self.demo.bundle
        exclude = self.log.shown_apps(participant) | set(games)
        pool = self.design["pool"] + len(exclude)
        rankings, used = {}, set()
        for arm in self.design["arms"]:
            ranked, model, _ = bundle.similar(arm, games, [self.demo.tag_games[t] for t in tags], pool)
            used.add(model)
            rankings[arm] = [r["app_id"] for r in ranked if r["app_id"] not in exclude][:self.design["pool"]]
        if used != set(self.design["arms"]):
            raise ValueError("Các game/tag đã chọn chưa có dữ liệu để so sánh; hãy chọn game khác")
        seed = secrets.randbits(32)
        shown = team_draft(rankings, self.design["k"], random.Random(seed))
        a, b = self.design["arms"]
        rank = {arm: {app: i for i, app in enumerate(rankings[arm], start=1)} for arm in (a, b)}
        rows = [(app, team, rank[a].get(app), rank[b].get(app)) for app, team in shown]
        k = self.design["k"]
        overlap = len(set(rankings[a][:k]) & set(rankings[b][:k]))
        round_no = len(done) + 1
        round_id = self.log.add_round(participant, round_no, games, tags, seed, rows, overlap)
        return {"round_id": round_id, "round_no": round_no, "rounds": self.design["rounds"],
                "items": self._cards(round_id), "repeated": False}

    def feedback(self, participant, round_id, ratings):
        participant = self._participant(participant)
        rounds = {r[0]: r for r in self.log.rounds_of(participant)}
        if round_id not in rounds:
            raise LookupError("Vòng này không thuộc người tham gia")
        apps = self.log.round_apps(round_id)
        try:
            ratings = {int(a): r for a, r in dict(ratings).items()}
        except (TypeError, ValueError):
            raise ValueError("ratings phải là {app_id: rating}") from None
        if set(ratings) != set(apps):
            raise ValueError("Hãy đánh giá đủ tất cả game của vòng này")
        if any(r not in RATINGS for r in ratings.values()):
            raise ValueError(f"rating phải là một trong {RATINGS}")
        self.log.rate(round_id, ratings)
        finished = len(rounds) >= self.design["rounds"]
        return {"done": finished, "next_round": None if finished else len(rounds) + 1}


def handler_for(study):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def send(self, status, body, kind="application/json; charset=utf-8"):
            data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def error(self, status, message):
            self.send(status, {"error": message})

        def guarded(self, action):
            try:
                return action()
            except BrokenPipeError:
                pass
            except LookupError as exc:
                return self.error(HTTPStatus.NOT_FOUND, str(exc))
            except ValueError as exc:
                return self.error(HTTPStatus.BAD_REQUEST, str(exc))
            except Exception as exc:  # report, keep serving
                return self.error(HTTPStatus.INTERNAL_SERVER_ERROR, f"{type(exc).__name__}: {exc}")

        def do_GET(self):
            url = urlparse(self.path)
            params = {k: v[-1] for k, v in parse_qs(url.query).items()}

            def run():
                if not url.path.startswith("/api/online/"):
                    return self.static(url.path)
                name = url.path[len("/api/online/"):]
                if name == "info":
                    return self.send(HTTPStatus.OK, study.info())
                if name == "status":
                    return self.send(HTTPStatus.OK, study.log.counts())
                if name == "tags":
                    return self.send(HTTPStatus.OK, study.demo.tags())
                if name == "search":
                    try:
                        n = max(1, min(30, int(params.get("n", 12))))
                    except ValueError:
                        raise ValueError("n phải là số nguyên") from None
                    return self.send(HTTPStatus.OK, study.demo.search(params.get("q", "")[:100], n))
                return self.error(HTTPStatus.NOT_FOUND, "Không có API này")
            self.guarded(run)

        def do_POST(self):
            url = urlparse(self.path)

            def run():
                length = int(self.headers.get("Content-Length") or 0)
                if length > MAX_BODY:
                    raise ValueError("Yêu cầu quá lớn")
                try:
                    body = json.loads(self.rfile.read(length) or b"{}")
                except json.JSONDecodeError:
                    raise ValueError("Body phải là JSON") from None
                if not isinstance(body, dict):
                    raise ValueError("Body phải là một object JSON")
                name = url.path[len("/api/online/"):] if url.path.startswith("/api/online/") else None
                if name == "start":
                    return self.send(HTTPStatus.OK, study.start(body.get("gamer_level")))
                if name == "resume":
                    return self.send(HTTPStatus.OK, study.resume(body.get("participant")))
                if name == "round":
                    games, tags = body.get("games") or [], body.get("tags") or []
                    if not isinstance(games, list) or not isinstance(tags, list):
                        raise ValueError("games và tags phải là danh sách")
                    try:
                        games = [int(g) for g in games]
                    except (TypeError, ValueError):
                        raise ValueError("games phải là app_id") from None
                    return self.send(HTTPStatus.OK, study.round(body.get("participant"), games, tags))
                if name == "feedback":
                    try:
                        round_id = int(body.get("round_id"))
                    except (TypeError, ValueError):
                        raise ValueError("round_id phải là số nguyên") from None
                    ratings = body.get("ratings")
                    if not isinstance(ratings, dict):
                        raise ValueError("ratings phải là object")
                    return self.send(HTTPStatus.OK, study.feedback(body.get("participant"), round_id, ratings))
                return self.error(HTTPStatus.NOT_FOUND, "Không có API này")
            self.guarded(run)

        def static(self, path):
            name = "index.html" if path in ("", "/") else path.lstrip("/")
            target = (WEB / name).resolve()
            if WEB.resolve() not in target.parents or not target.is_file():
                return self.error(HTTPStatus.NOT_FOUND, "Không có trang này")
            kind = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
            if kind.startswith("text/") or kind in ("application/javascript", "text/javascript"):
                kind += "; charset=utf-8"
            return self.send(HTTPStatus.OK, target.read_bytes(), kind)

    return Handler


def lan_address():
    """Best-effort LAN IP to print for participants on the same network (no packet is sent)."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            return s.getsockname()[0]
    except OSError:
        return None


def make_server(config, root="."):
    study = Study(config, root)
    server = ThreadingHTTPServer((config.get("host", "127.0.0.1"), int(config.get("port", 8100))),
                                 handler_for(study))
    return study, server


def serve(config, root="."):
    study, server = make_server(config, root)
    host, port = server.server_address[:2]
    print(f"Online study '{config['study']}': http://{host}:{port}  arms {study.design['arms']} "
          f"(log {study.log.path})", flush=True)
    if host == "0.0.0.0" and (ip := lan_address()):
        print(f"Participants on the same network: http://{ip}:{port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        study.close()
