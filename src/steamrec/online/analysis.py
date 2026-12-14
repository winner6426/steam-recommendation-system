"""Analysis of an interleaving study log.

Primary test (fixed before the study): unit = participant, credit = games rated "like" summed over the
participant's rated rounds; a participant is a win for the arm with more credit, ties are dropped;
exact two-sided sign test. Rounds of one person are not independent, so the round-level test is
reported only as a secondary view, as are credit = like or played, per-arm rates and positions.
"""

import math
from collections import defaultdict

import numpy as np

POSITIVE = {"like": ("like",), "like_or_played": ("like", "played")}


def sign_test(wins, losses):
    """Exact two-sided binomial test of wins vs losses under p = 1/2 (ties already removed)."""
    n = wins + losses
    if n == 0:
        return 1.0
    low = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(low + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def duel(votes, arms):
    """votes: [{arm: credit}] per unit -> wins, ties, delta, p."""
    a, b = arms
    wins = {a: 0, b: 0}
    ties = 0
    for v in votes:
        if v[a] > v[b]:
            wins[a] += 1
        elif v[b] > v[a]:
            wins[b] += 1
        else:
            ties += 1
    total = wins[a] + wins[b] + ties
    return {"units": total, "wins": wins, "ties": ties,
            "delta": (wins[a] - wins[b]) / total if total else None,  # > 0 favours the first arm
            "p_value": sign_test(wins[a], wins[b])}


def bootstrap_mean(values, seed=0, draws=10000):
    values = np.asarray(values, dtype=np.float64)
    if len(values) == 0:
        return {"mean": None, "ci95": None}
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), size=(draws, len(values)))].mean(axis=1)
    return {"mean": float(values.mean()), "ci95": [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]}


def analyse(rows, arms, overlaps=None, k=None):
    """rows: StudyLog.rows(); arms: the two arm names in design order; overlaps: StudyLog.overlaps()
    (games shared by the two arms' top k, per rated round)."""
    a, b = arms
    rounds = defaultdict(list)  # (participant, round_no) -> rows
    level = {}
    for participant, gamer_level, round_no, position, app_id, team, rank_a, rank_b, rating in rows:
        rounds[(participant, round_no)].append((position, app_id, team, rank_a, rank_b, rating))
        level[participant] = gamer_level or "không trả lời"

    def votes(credit, unit):
        good = POSITIVE[credit]
        per_round = {key: {a: sum(r[5] in good for r in items if r[2] == a),
                           b: sum(r[5] in good for r in items if r[2] == b)}
                     for key, items in rounds.items()}
        if unit == "round":
            return per_round
        per_person = defaultdict(lambda: {a: 0, b: 0})
        for (participant, _), v in per_round.items():
            per_person[participant][a] += v[a]
            per_person[participant][b] += v[b]
        return dict(per_person)

    primary_votes = votes("like", "participant")
    result = {
        "arms": list(arms),
        "participants": len(primary_votes),
        "rated_rounds": len(rounds),
        "shown": len(rows),
        "primary": {"unit": "participant", "credit": "like", **duel(primary_votes.values(), arms)},
        "secondary": {
            "round_like": {"unit": "round", "credit": "like", **duel(votes("like", "round").values(), arms)},
            "participant_like_or_played": {"unit": "participant", "credit": "like_or_played",
                                           **duel(votes("like_or_played", "participant").values(), arms)},
        },
    }
    rounds_of = defaultdict(int)
    for participant, _ in rounds:
        rounds_of[participant] += 1
    result["primary"]["likes_difference_per_round"] = bootstrap_mean(
        [(v[a] - v[b]) / rounds_of[p] for p, v in primary_votes.items()])

    per_arm = {}
    for arm in arms:
        ratings = [r[5] for items in rounds.values() for r in items if r[2] == arm]
        per_arm[arm] = {"shown": len(ratings), **{r: ratings.count(r) for r in ("like", "played", "dislike")}}
        for r in ("like", "played", "dislike"):
            per_arm[arm][f"{r}_rate"] = per_arm[arm][r] / len(ratings) if ratings else None
    result["per_arm"] = per_arm

    by_position = defaultdict(lambda: {"shown": 0, "like": 0})
    for items in rounds.values():
        for position, *_, rating in items:
            by_position[position]["shown"] += 1
            by_position[position]["like"] += rating == "like"
    result["by_position"] = [{"position": p, **v, "like_rate": v["like"] / v["shown"]}
                             for p, v in sorted(by_position.items())]

    first = [min(items)[2] for items in rounds.values()]
    result["balance"] = {  # sanity checks of the interleaving, not results
        "share_of_shown": {arm: per_arm[arm]["shown"] / len(rows) if rows else None for arm in arms},
        "first_position": {arm: first.count(arm) for arm in arms},
    }
    if overlaps is not None:
        # games both arms put in their own top k: such games say little about which arm is better,
        # so a high overlap means a small study can hardly separate the arms
        overlaps = np.asarray(overlaps, dtype=np.int64)
        result["overlap_top_k"] = {"k": k, "mean": float(overlaps.mean()) if len(overlaps) else None,
                                   "distribution": np.bincount(overlaps, minlength=(k or 0) + 1).tolist()
                                   if len(overlaps) else []}

    segments = defaultdict(dict)
    for participant, v in primary_votes.items():
        segments[level[participant]][participant] = v
    result["segments"] = {name: duel(v.values(), arms) for name, v in sorted(segments.items())}
    n = result["primary"]["units"] - result["primary"]["ties"]
    result["note"] = (f"{n} participants with a winner; exact sign test. With fewer than about 20 such "
                      "participants only a large preference can reach p < 0.05; p >= 0.05 does not show "
                      "the two arms are equal.")
    return result


def summary(result):
    a, b = result["arms"]
    p = result["primary"]
    lines = [f"participants {result['participants']}, rated rounds {result['rated_rounds']}, games rated {result['shown']}",
             f"PRIMARY (per participant, credit = like): {a} wins {p['wins'][a]}, {b} wins {p['wins'][b]}, "
             f"ties {p['ties']}; delta {p['delta'] if p['delta'] is None else round(p['delta'], 3)}; "
             f"sign test p = {p['p_value']:.4f}"]
    d = p["likes_difference_per_round"]
    if d["mean"] is not None:
        lines.append(f"  likes({a}) - likes({b}) per round: {d['mean']:.3f}, bootstrap 95% CI "
                     f"[{d['ci95'][0]:.3f}, {d['ci95'][1]:.3f}]")
    for name, s in result["secondary"].items():
        lines.append(f"secondary {name}: {a} {s['wins'][a]} / {b} {s['wins'][b]} / ties {s['ties']}, p = {s['p_value']:.4f}")
    for arm, s in result["per_arm"].items():
        if s["shown"]:
            lines.append(f"{arm}: shown {s['shown']}, like {s['like_rate']:.1%}, played {s['played_rate']:.1%}, "
                         f"dislike {s['dislike_rate']:.1%}")
    lines.append(f"balance: share of shown {result['balance']['share_of_shown']}, "
                 f"first position {result['balance']['first_position']}")
    overlap = result.get("overlap_top_k")
    if overlap and overlap["mean"] is not None:
        lines.append(f"games shared by both arms' top {overlap['k']}: mean {overlap['mean']:.2f} per round")
    lines.append(result["note"])
    return "\n".join(lines)
