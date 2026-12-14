"""Local demo server: a store-style page over a serving bundle and the review database.

Pure standard library HTTP (no web framework). JSON API:
  GET /api/info                      cutoff, models, default model
  GET /api/sample?n=8                random bundle users with history and later reviews
  GET /api/user?id=<user_id>         the user's reviews (before / after the bundle cutoff)
  GET /api/recommend?id=&model=&k=   top-k games, never one reviewed up to the cutoff
  GET /api/game?id=<app_id>          one game of the catalog, with this dataset's review counts
  GET /api/users?q=&sort=&bundle=&page=&size=   every user of users.csv (q: digits of user_id)
  GET /api/games?q=&tag=&scope=&sort=&page=&size=   every catalog game (q: title or app_id)
  GET /api/catalog_tags              store tags of the catalog with their game counts
  GET /api/search?q=&n=10            candidate games whose title contains q (most popular first)
  GET /api/tags                      store tags a new user can pick (enough games with a learned ID)
  GET /api/onboard?game=&tag=&k=     new user: games similar to the picked games/tags (repeat game=
                                     and tag=), or the popularity ranking when nothing is picked
The database is opened read-only; review text does not exist in the dataset.
"""

import json
import mimetypes
import threading
from datetime import date
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import duckdb
import numpy as np
import pyarrow as pa

from steamrec.serving.bundle import POPULARITY, Bundle

WEB = Path(__file__).with_name("web")
MAX_PICKS = 5  # games and tags a new user may pick


def plain(text):
    """Title form for search: case-folded, without trademark signs, single spaces."""
    return " ".join(str(text).translate({ord(c): " " for c in "™®©"}).casefold().split())
MODEL_NOTES = {
    "mf+bce": "Phase 1 · Matrix Factorization + BCE",
    "mf+bpr": "Phase 1 · Matrix Factorization + BPR",
    "hybrid+bce": "Phase 2 · Hybrid CF + content + BCE",
    "hybrid+bpr": "Phase 2 · Hybrid CF + content + BPR",
    "hybrid+infonce": "Phase 3 · Hybrid CF + content + InfoNCE",
    "hybrid+bpr+batch": "Phase 3 · Hybrid + BPR + in-batch negatives (đối chứng)",
    "hybrid+infonce+batch": "Phase 3 · Hybrid + InfoNCE + in-batch negatives",
    POPULARITY: "Baseline · phổ biến đến cutoff",
}


class Catalog:
    """Game metadata for display only (never a model feature here)."""

    GAME_COLUMNS = ("title", "date_release", "win", "mac", "linux", "rating", "positive_ratio",
                    "user_reviews", "price_final", "price_original", "discount")
    CONTENT_COLUMNS = ("tags", "description")

    def __init__(self, con):
        def columns(table):
            return {row[0] for row in con.execute(f"DESCRIBE {table}").fetchall()}

        have_games, have_content = columns("games"), columns("content")
        pick = [f"g.{c}" if c in have_games else "NULL" for c in self.GAME_COLUMNS]
        pick += [f"c.{c}" if c in have_content else "NULL" for c in self.CONTENT_COLUMNS]
        rows = con.execute(f"SELECT g.app_id, {', '.join(pick)} "
                           "FROM games g LEFT JOIN content c USING (app_id)").fetchall()
        self.games = {}
        self.all_tags = {}  # app_id -> every store tag (cards show the first 8)
        for (app_id, title, release, win, mac, linux, rating, ratio, reviews, price, original,
             discount, tags, description) in rows:
            self.games[int(app_id)] = {
                "app_id": int(app_id), "title": title or f"App {app_id}",
                "release": release.isoformat() if isinstance(release, date) else None,
                "platforms": [p for p, ok in (("win", win), ("mac", mac), ("linux", linux)) if ok],
                "rating": rating, "positive_ratio": ratio, "user_reviews": reviews,
                "price": price, "price_original": original, "discount": discount,
                "tags": list(tags or [])[:8], "description": description or ""}
            self.all_tags[int(app_id)] = frozenset(tags or ())

    def card(self, app_id, full=False):
        game = self.games.get(int(app_id)) or {"app_id": int(app_id), "title": f"App {app_id}", "tags": []}
        if full:
            return game
        return {k: v for k, v in game.items() if k != "description"}


class Demo:
    def __init__(self, config, root="."):
        root = Path(root)
        self.config = config
        self.bundle = Bundle(root / config["bundle"])
        self.cutoff = date.fromisoformat(self.bundle.manifest["cutoff"])
        self.con = duckdb.connect(str(root / config["database"]), read_only=True)
        self.lock = threading.Lock()
        self.catalog = Catalog(self.con)
        offsets = self.bundle.csr["reviewed"][0]
        target_offsets = self.bundle.csr["targets"][0]
        rows = np.flatnonzero((np.diff(offsets) >= 3) & (np.diff(target_offsets) >= 1))
        self.sample_rows = rows if len(rows) else np.arange(len(self.bundle.user_ids))
        self.default_model = config.get("default_model", self.bundle.model_names[0])
        if self.default_model not in self.bundle.model_names:
            raise ValueError(f"default_model {self.default_model} is not in the bundle")
        self.onboarding_model = config.get("onboarding_model", self.default_model)
        if self.onboarding_model not in self.bundle.models:
            raise ValueError(f"onboarding_model {self.onboarding_model} is not a model of the bundle")
        candidates = self.bundle.app_ids[self.bundle.candidates]
        learned = dict(zip(candidates.tolist(), self.bundle.learned[self.bundle.candidates].tolist()))
        popularity = dict(zip(candidates.tolist(), self.bundle.popularity[self.bundle.candidates].tolist()))
        self.searchable = [(a, plain(self.catalog.games[a]["title"]))  # (app_id, searchable title)
                           for a in sorted((a for a in learned if a in self.catalog.games),
                                           key=lambda a: (-popularity[a], a))]
        self.tag_games = {}
        for app, _ in self.searchable:
            if learned[app]:
                for tag in self.catalog.games[app]["tags"]:
                    self.tag_games.setdefault(tag, []).append(app)
        minimum = int(config.get("min_tag_games", 20))
        self.tag_games = {t: g for t, g in self.tag_games.items() if len(g) >= minimum}
        self._build_game_table(candidates, learned, popularity)
        # user listing: its own cursor (a registered table is visible to one connection only)
        self.users_con = self.con.cursor()
        self.users_con.register("bundle_users", pa.table({"user_id": np.asarray(self.bundle.user_ids)}))
        self.users_lock = threading.Lock()

    def _build_game_table(self, candidates, learned, popularity):
        """Rows of the games page: catalog metadata plus counts of this dataset's reviews."""
        stats = {int(a): (int(n), int(p), int(b)) for a, n, p, b in self.query(
            "SELECT app_id, count(*), sum(is_recommended::INT), sum((date <= ?)::INT) "
            "FROM interactions GROUP BY app_id", [self.cutoff])}
        rank = {a: r for r, (a, _) in enumerate(self.searchable, start=1)}
        self.game_rows = []
        counts = {}
        for app_id, game in self.catalog.games.items():
            n, positive, before = stats.get(app_id, (0, 0, 0))
            row = {k: v for k, v in game.items() if k != "description"}
            row.update({"reviews": n, "positive": positive, "before_cutoff": before, "after_cutoff": n - before,
                        "candidate": app_id in learned, "learned": bool(learned.get(app_id, False)),
                        "popularity": popularity.get(app_id), "popularity_rank": rank.get(app_id),
                        "search": plain(game["title"])})
            self.game_rows.append(row)
            for tag in self.catalog.all_tags[app_id]:
                counts[tag] = counts.get(tag, 0) + 1
        self.game_stats = {r["app_id"]: r for r in self.game_rows}
        self.catalog_tags = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))

    def query(self, sql, params=()):
        cursor = self.con.cursor()  # one cursor per call: safe across server threads
        try:
            return cursor.execute(sql, params).fetchall()
        finally:
            cursor.close()

    def info(self):
        m = self.bundle.manifest
        return {"cutoff": m["cutoff"], "users_in_bundle": m["users"], "candidates": m["candidates"],
                "default_model": self.default_model, "top_k": self.config.get("top_k", 20),
                "models": [{"name": n, "note": MODEL_NOTES.get(n, n),
                            "trial": m["models"].get(n, {}).get("trial", {}).get("name")}
                           for n in self.bundle.model_names]}

    def sample(self, n):
        rng = np.random.default_rng()
        rows = rng.choice(self.sample_rows, size=min(n, len(self.sample_rows)), replace=False)
        out = []
        for row in rows:
            out.append({"user_id": int(self.bundle.user_ids[row]),
                        "reviews_before": len(self.bundle.items_of("reviewed", int(row))),
                        "positives_after": len(self.bundle.items_of("targets", int(row)))})
        return {"users": out}

    def reviews(self, user_id):
        rows = self.query("""SELECT app_id, date, is_recommended, hours, helpful, funny
                             FROM interactions WHERE user_id = ? ORDER BY date DESC, review_id DESC""",
                          [user_id])
        return [{"app_id": int(a), "date": d.isoformat(), "recommended": bool(r), "hours": h,
                 "helpful": hp, "funny": f, "after_cutoff": d > self.cutoff,
                 **{k: v for k, v in self.catalog.card(a).items() if k in ("title", "tags", "price")}}
                for a, d, r, h, hp, f in rows]

    def user(self, user_id):
        profile = self.query("SELECT products, reviews FROM users WHERE user_id = ?", [user_id])
        reviews = self.reviews(user_id)
        if not profile and not reviews:
            return None
        row = self.bundle.row(user_id)
        return {"user_id": user_id, "in_bundle": row is not None, "cutoff": self.bundle.manifest["cutoff"],
                "products": profile[0][0] if profile else None,
                "reviews_total": profile[0][1] if profile else len(reviews),
                "before_cutoff": sum(not r["after_cutoff"] for r in reviews),
                "after_cutoff": sum(r["after_cutoff"] for r in reviews), "reviews": reviews}

    def search(self, text, n):
        text = plain(text)
        found = []
        for app, title in self.searchable:  # most popular first
            if not text or text in title:
                found.append(self.catalog.card(app))
                if len(found) == n:
                    break
        return {"games": found}

    USER_SORTS = {"reviews": "u.reviews DESC NULLS LAST, u.user_id", "products": "u.products DESC NULLS LAST, u.user_id",
                  "id": "u.user_id"}

    def users_page(self, text="", sort="reviews", bundle_only=False, page=1, size=50):
        """One page of every user in users.csv, with this dataset's review counts for that page."""
        text = text.strip()
        if text and not text.isdigit():
            raise ValueError("Tìm user theo user_id (chỉ gồm chữ số)")
        if sort not in self.USER_SORTS:
            raise ValueError(f"sort phải là một trong {', '.join(self.USER_SORTS)}")
        where, params = [], []
        if text:
            where.append("CAST(u.user_id AS VARCHAR) LIKE ?")
            params.append(f"%{text}%")
        source = "users u" + (" SEMI JOIN bundle_users b USING (user_id)" if bundle_only else "")
        clause = f" WHERE {' AND '.join(where)}" if where else ""
        with self.users_lock:
            con = self.users_con
            total = con.execute(f"SELECT count(*) FROM {source}{clause}", params).fetchone()[0]
            rows = con.execute(f"SELECT u.user_id, u.products, u.reviews FROM {source}{clause} "
                               f"ORDER BY {self.USER_SORTS[sort]} LIMIT ? OFFSET ?",
                               [*params, size, (page - 1) * size]).fetchall()
            ids = [int(r[0]) for r in rows]
            stats = {int(r[0]): r[1:] for r in con.execute(
                "SELECT user_id, count(*), sum(is_recommended::INT), sum((date <= ?)::INT), min(date), max(date), "
                "sum(hours) FROM interactions WHERE user_id IN (SELECT unnest(?::BIGINT[])) GROUP BY user_id",
                [self.cutoff, ids]).fetchall()} if ids else {}
        users = []
        for user_id, products, reviews in rows:
            n, positive, before, first, last, hours = stats.get(int(user_id), (0, 0, 0, None, None, None))
            row = self.bundle.row(user_id)
            users.append({"user_id": int(user_id), "products": products, "reviews_total": reviews,
                          "in_bundle": row is not None, "reviews": n, "positive": positive or 0,
                          "before_cutoff": before or 0, "after_cutoff": n - (before or 0),
                          "targets": None if row is None else len(self.bundle.items_of("targets", row)),
                          "first_review": first.isoformat() if first else None,
                          "last_review": last.isoformat() if last else None,
                          "hours": None if hours is None else round(float(hours), 1)})
        return {"total": int(total), "page": page, "size": size, "cutoff": self.bundle.manifest["cutoff"],
                "users": users}

    GAME_SORTS = {
        "reviews": lambda g: (-g["reviews"], g["app_id"]),
        "popularity": lambda g: (g["popularity_rank"] is None, g["popularity_rank"] or 0, g["app_id"]),
        "release": lambda g: (g["release"] is None, -date.fromisoformat(g["release"]).toordinal()
                              if g["release"] else 0, g["app_id"]),  # newest first
        "title": lambda g: (g["search"], g["app_id"]),
        "price": lambda g: (g["price"] is None, g["price"] or 0, g["app_id"]),
        "positive_ratio": lambda g: (g["positive_ratio"] is None, -(g["positive_ratio"] or 0), g["app_id"]),
    }
    GAME_SCOPES = ("all", "candidate", "learned")

    def games_page(self, text="", tag="", scope="all", sort="reviews", page=1, size=50):
        """One page of every catalog game, filtered by title/app_id, tag and scope."""
        if sort not in self.GAME_SORTS:
            raise ValueError(f"sort phải là một trong {', '.join(self.GAME_SORTS)}")
        if scope not in self.GAME_SCOPES:
            raise ValueError(f"scope phải là một trong {', '.join(self.GAME_SCOPES)}")
        text = plain(text)
        found = [g for g in self.game_rows
                 if (not text or text in g["search"] or (text.isdigit() and text in str(g["app_id"])))
                 and (not tag or tag in self.catalog.all_tags[g["app_id"]])
                 and (scope == "all" or g[scope])]
        found.sort(key=self.GAME_SORTS[sort])
        chosen = found[(page - 1) * size: page * size]
        return {"total": len(found), "page": page, "size": size, "cutoff": self.bundle.manifest["cutoff"],
                "games": [{k: v for k, v in g.items() if k != "search"} for g in chosen]}

    def catalog_tag_list(self):
        return {"tags": [{"tag": t, "games": n} for t, n in self.catalog_tags]}

    def game(self, app_id):
        stats = {k: v for k, v in self.game_stats[app_id].items() if k != "search"}
        return {**stats, **self.catalog.card(app_id, full=True)}

    def tags(self):
        return {"tags": [{"tag": t, "games": len(g)}
                         for t, g in sorted(self.tag_games.items(), key=lambda kv: (-len(kv[1]), kv[0]))]}

    def onboard(self, games, tags, k):
        unknown = [t for t in tags if t not in self.tag_games]
        if unknown:
            raise ValueError(f"Tag không có trong danh sách: {', '.join(unknown)}")
        ranked, used, ignored = self.bundle.similar(self.onboarding_model, games,
                                                    [self.tag_games[t] for t in tags], k)
        if used == POPULARITY:
            note = ("Chưa chọn game/tag nào: hiển thị game phổ biến nhất đến cutoff." if not (games or tags) else
                    "Không game/tag nào đã chọn có dữ liệu để so sánh: hiển thị game phổ biến nhất.")
        else:
            note = (f"Game giống nhất với lựa chọn của bạn, theo vector game của mô hình {used} "
                    "(độ tương đồng cosine giữa các game; chưa đánh giá offline).")
        return {"mode": "similar" if used != POPULARITY else POPULARITY, "model": used, "note": note,
                "cutoff": self.bundle.manifest["cutoff"],
                "picked": {"games": [self.catalog.card(a) for a in games], "tags": list(tags)},
                "ignored": [self.catalog.card(a) for a in ignored],
                "items": [{"rank": rank, "score": round(item["score"], 4), **self.catalog.card(item["app_id"])}
                          for rank, item in enumerate(ranked, start=1)]}

    def recommend(self, user_id, model, k):
        reviews = self.reviews(user_id)
        row = self.bundle.row(user_id)
        before = [r["app_id"] for r in reviews if not r["after_cutoff"]]
        ranked, used = self.bundle.recommend(user_id, model, k, exclude_apps=() if row is not None else before)
        later = {r["app_id"]: r for r in reviews if r["after_cutoff"]}
        if row is not None:
            targets = {int(self.bundle.app_ids[i]) for i in self.bundle.items_of("targets", row)}
        else:
            targets = {a for a, r in later.items() if r["recommended"]}
        items = []
        for rank, item in enumerate(ranked, start=1):
            later_review = later.get(item["app_id"])
            items.append({"rank": rank, "score": round(item["score"], 4), **self.catalog.card(item["app_id"]),
                          "hit": item["app_id"] in targets,
                          "later_review": None if later_review is None else
                          {"recommended": later_review["recommended"], "date": later_review["date"]}})
        fallback = None
        if used != model:
            fallback = ("User không có trong bundle (bundle chỉ chứa user có review sau cutoff); "
                        "hiển thị gợi ý theo độ phổ biến.")
        return {"user_id": user_id, "model": model, "used_model": used, "fallback": fallback,
                "cutoff": self.bundle.manifest["cutoff"], "hits": sum(i["hit"] for i in items),
                "targets": len(targets), "items": items}


def handler_for(demo):
    max_k = int(demo.config.get("max_k", 100))

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # quieter console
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

        def do_GET(self):
            url = urlparse(self.path)
            lists = parse_qs(url.query)
            params = {k: v[-1] for k, v in lists.items()}
            try:
                if url.path.startswith("/api/"):
                    return self.api(url.path[5:], params, lists)
                return self.static(url.path)
            except BrokenPipeError:
                pass
            except Exception as exc:  # report, keep serving
                self.error(HTTPStatus.INTERNAL_SERVER_ERROR, f"{type(exc).__name__}: {exc}")

        def integer(self, params, key, default=None, low=None, high=None):
            raw = params.get(key, default)
            try:
                value = int(str(raw).strip())
            except (TypeError, ValueError):
                raise ValueError(f"{key} phải là số nguyên") from None
            if (low is not None and value < low) or (high is not None and value > high):
                raise ValueError(f"{key} ngoài khoảng cho phép")
            return value

        def api(self, name, params, lists):
            try:
                if name == "info":
                    return self.send(HTTPStatus.OK, demo.info())
                if name == "sample":
                    return self.send(HTTPStatus.OK, demo.sample(self.integer(params, "n", 8, 1, 50)))
                if name == "user":
                    user = demo.user(self.integer(params, "id"))
                    if user is None:
                        return self.error(HTTPStatus.NOT_FOUND, "Không tìm thấy user này trong dữ liệu")
                    return self.send(HTTPStatus.OK, user)
                if name == "recommend":
                    model = params.get("model", demo.default_model)
                    if model not in demo.bundle.model_names:
                        return self.error(HTTPStatus.BAD_REQUEST, f"Model không có trong bundle: {model}")
                    k = self.integer(params, "k", demo.config.get("top_k", 20), 1, max_k)
                    return self.send(HTTPStatus.OK, demo.recommend(self.integer(params, "id"), model, k))
                if name == "search":
                    n = self.integer(params, "n", 10, 1, 50)
                    return self.send(HTTPStatus.OK, demo.search(params.get("q", "")[:100], n))
                if name == "tags":
                    return self.send(HTTPStatus.OK, demo.tags())
                if name == "onboard":
                    games = [self.integer({"game": g}, "game") for g in lists.get("game", [])]
                    tags = [t.strip() for t in lists.get("tag", []) if t.strip()]
                    if len(set(games)) > MAX_PICKS or len(set(tags)) > MAX_PICKS:
                        raise ValueError(f"Chọn tối đa {MAX_PICKS} game và {MAX_PICKS} tag")
                    k = self.integer(params, "k", demo.config.get("top_k", 20), 1, max_k)
                    return self.send(HTTPStatus.OK, demo.onboard(list(dict.fromkeys(games)),
                                                                 list(dict.fromkeys(tags)), k))
                if name == "game":
                    app_id = self.integer(params, "id")
                    if app_id not in demo.catalog.games:
                        return self.error(HTTPStatus.NOT_FOUND, "Không có game này")
                    return self.send(HTTPStatus.OK, demo.game(app_id))
                if name == "users":
                    return self.send(HTTPStatus.OK, demo.users_page(
                        params.get("q", "")[:20], params.get("sort", "reviews"), params.get("bundle") == "1",
                        self.integer(params, "page", 1, 1, 10**6), self.integer(params, "size", 50, 1, 200)))
                if name == "games":
                    return self.send(HTTPStatus.OK, demo.games_page(
                        params.get("q", "")[:100], params.get("tag", ""), params.get("scope", "all"),
                        params.get("sort", "reviews"), self.integer(params, "page", 1, 1, 10**6),
                        self.integer(params, "size", 50, 1, 200)))
                if name == "catalog_tags":
                    return self.send(HTTPStatus.OK, demo.catalog_tag_list())
            except ValueError as exc:
                return self.error(HTTPStatus.BAD_REQUEST, str(exc))
            return self.error(HTTPStatus.NOT_FOUND, "Không có API này")

        def static(self, path):
            name = "index.html" if path in ("", "/") else path.lstrip("/")
            target = (WEB / name).resolve()
            if WEB.resolve() not in target.parents or not target.is_file():
                return self.error(HTTPStatus.NOT_FOUND, "Không có trang này")
            kind = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
            if kind.startswith("text/") or kind == "application/javascript":
                kind += "; charset=utf-8"
            return self.send(HTTPStatus.OK, target.read_bytes(), kind)

    return Handler


def serve(config, root="."):
    demo = Demo(config, root)
    server = ThreadingHTTPServer((config.get("host", "127.0.0.1"), int(config.get("port", 8000))), handler_for(demo))
    host, port = server.server_address[:2]
    print(f"Demo: http://{host}:{port}  (bundle {config['bundle']}, cutoff {demo.bundle.manifest['cutoff']}, "
          f"models {demo.bundle.model_names})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
