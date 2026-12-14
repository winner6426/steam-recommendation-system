"""End-to-end smoke run of the online study with SIMULATED participants (bots), over real HTTP.

python scripts/simulate_online.py [--config configs/online.yaml] [--participants 40] [--seed 0]

Starts the study server in this process on a free local port with a fresh study log
(<log_dir>/sim-<time>/), lets bots go through start -> pick -> round -> rate for every round, then
runs the same analysis as scripts/analyze_online.py. A bot "likes" a game with a probability that
grows with the overlap between the game's store tags and the tags of what it picked (a toy rule). It only
checks that the pipeline works; its numbers say nothing about real people and are never results.
"""

import argparse
import json
import random
import threading
import urllib.request
from datetime import datetime
from pathlib import Path

from steamrec.common import read_yaml
from steamrec.online.analysis import analyse, summary
from steamrec.online.server import GAMER_LEVELS, make_server

WORDS = ("war", "space", "farm", "zombie", "racing", "puzzle", "city", "dungeon", "football", "survival",
         "horror", "dragon", "simulator", "tactics", "ninja", "pirate", "train", "kingdom")


def call(base, path, body=None):
    data = None if body is None else json.dumps(body).encode("utf-8")
    request = urllib.request.Request(f"{base}/api/online/{path}", data=data,
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read())


def bot(base, rng, tags, rounds, allow_tags):
    participant = call(base, "start", {"gamer_level": rng.choice((None, *GAMER_LEVELS))})["participant"]
    for _ in range(rounds):
        chosen = rng.sample(tags, rng.randint(1, 2)) if allow_tags else []
        taste = set(chosen)
        games = []
        for word in rng.sample(WORDS, len(WORDS)):
            if len(games) == (2 if allow_tags else 3):
                break
            found = [g for g in call(base, f"search?q={word}&n=5")["games"] if g["app_id"] not in games]
            if found:
                game = rng.choice(found)
                games.append(game["app_id"])
                taste.update(game.get("tags", [])[:3])
        shown = call(base, "round", {"participant": participant, "games": games, "tags": chosen})
        ratings = {}
        for item in shown["items"]:
            overlap = len(taste & set(item.get("tags", [])))
            draw = rng.random()
            ratings[str(item["app_id"])] = ("like" if draw < min(0.9, 0.1 + 0.15 * overlap) else
                                            "played" if draw < min(0.95, 0.2 + 0.15 * overlap) else "dislike")
        call(base, "feedback", {"participant": participant, "round_id": shown["round_id"], "ratings": ratings})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/online.yaml")
    parser.add_argument("--participants", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    config = read_yaml(args.config)
    config.update(host="127.0.0.1", port=0, study=f"sim-{datetime.now():%Y%m%d-%H%M%S}")
    study, server = make_server(config)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        rng = random.Random(args.seed)
        tags = [t["tag"] for t in call(base, "tags")["tags"][:40]]
        for i in range(args.participants):
            bot(base, rng, tags, study.design["rounds"], study.design["allow_tags"])
            if (i + 1) % 10 == 0:
                print(f"{i + 1}/{args.participants} simulated participants", flush=True)
        status = call(base, "status")
        result = analyse(study.log.rows(), study.design["arms"], study.log.overlaps(), study.design["k"])
        result.update(study=config["study"], simulated=True, design=study.log.meta(), status=status)
        out = Path(study.log.path).with_name("analysis.json")
        out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        print("SIMULATED bots, not a result:\n" + summary(result))
        print(f"-> {out}")
    finally:
        server.shutdown()
        server.server_close()
        study.close()


if __name__ == "__main__":
    main()
