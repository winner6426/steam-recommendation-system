"""Team-draft interleaving (Radlinski, Kurup & Joachims, CIKM 2008).

Two rankers each draft items into one shown list, like picking teams: the team with fewer picks so
far drafts next, a coin decides when both have the same number; a team drafts its highest-ranked item
not yet shown. Each shown item is credited to the team that drafted it, so a click/like is a vote for
that ranker. With the coin, neither ranker is favoured by position on average.
"""


def team_draft(rankings, k, rng):
    """rankings: {arm: [item, ...]} with exactly two arms; rng: object with .random() in [0, 1).

    Returns [(item, arm), ...] of length <= k, no item twice. When one list runs out, the other
    keeps drafting.
    """
    if len(rankings) != 2:
        raise ValueError("team-draft interleaving needs exactly two rankings")
    (arm_a, list_a), (arm_b, list_b) = rankings.items()
    if arm_a == arm_b:
        raise ValueError("the two arms need different names")
    lists = {arm_a: list(list_a), arm_b: list(list_b)}
    pointer = {arm_a: 0, arm_b: 0}
    picks = {arm_a: 0, arm_b: 0}
    shown, seen = [], set()

    def advance(arm):
        items = lists[arm]
        while pointer[arm] < len(items) and items[pointer[arm]] in seen:
            pointer[arm] += 1
        return pointer[arm] < len(items)

    while len(shown) < k:
        has_a, has_b = advance(arm_a), advance(arm_b)
        if not (has_a or has_b):
            break
        if picks[arm_a] < picks[arm_b]:
            arm = arm_a
        elif picks[arm_b] < picks[arm_a]:
            arm = arm_b
        else:
            arm = arm_a if rng.random() < 0.5 else arm_b
        if arm == arm_a and not has_a:
            arm = arm_b
        elif arm == arm_b and not has_b:
            arm = arm_a
        item = lists[arm][pointer[arm]]
        shown.append((item, arm))
        seen.add(item)
        picks[arm] += 1
    return shown


def credit(shown, positives):
    """Votes per arm: shown is [(item, arm)], positives the set of items the person liked."""
    votes = {}
    for item, arm in shown:
        votes.setdefault(arm, 0)
        if item in positives:
            votes[arm] += 1
    return votes
