"""Exact rational models of search-harness comparison for LLM discovery.

A landscape is a tuple of integer scores on positions 0..n-1 arranged on a
path.  A harness is a proposal kernel P(next candidate | incumbent), where
the incumbent is the best candidate found so far.  A model backbone changes
the kernel (flattening / prior alignment) and the per-candidate API cost.

Everything is computed exactly with fractions.Fraction: expected best score
by dynamic programming over (incumbent, steps remaining), final-incumbent
distributions, hitting times by exact linear algebra, batch proposals,
portfolios, noisy evaluators, fixed overheads and plateau stopping.
No randomness anywhere.
"""

from fractions import Fraction
from itertools import permutations, product

HARNESSES = ("independent", "greedy", "tree", "evolutionary", "agent")
MODELS = ("weak", "strong")

# Per-candidate API cost with the weak model; the strong model doubles it.
BASE_COST = {
    "independent": 1,
    "greedy": 2,
    "tree": 3,
    "evolutionary": 2,
    "agent": 4,
}


def cost_per_candidate(harness, model):
    c = BASE_COST[harness]
    return c * 2 if model == "strong" else c


def _normalize(weights):
    total = sum(weights)
    return tuple(Fraction(w, total) for w in weights)


def _feature(n):
    """Asymmetric observable feature (what an agent prior can see)."""
    return tuple(max(1, n - abs(2 * i - (n - 2))) for i in range(n))


def kernel(harness, model, scores, x):
    n = len(scores)
    """Proposal distribution over positions given incumbent x."""
    if harness == "independent":
        if model == "strong":
            base = _normalize(list(_feature(n)))
        else:
            base = tuple(Fraction(1, n) for _ in range(n))
    elif harness == "greedy":
        w = [Fraction(0)] * n
        for y in (x - 1, x + 1):
            if 0 <= y < n:
                d = max(-2, min(2, scores[y] - scores[x]))
                w[y] = Fraction(2) ** d if model == "strong" else Fraction(1)
        base = _normalize(w)
    elif harness == "tree":
        w = [Fraction(0)] * n
        for y in (x - 1, x + 1):
            if 0 <= y < n:
                d = max(-2, min(2, scores[y] - scores[x]))
                w[y] = Fraction(2) ** d if model == "strong" else Fraction(1)
        neigh = _normalize(w)
        restart = _normalize(list(_feature(n))) if model == "strong" else \
            tuple(Fraction(1, n) for _ in range(n))
        base = tuple(Fraction(1, 2) * restart[y] + Fraction(1, 2) * neigh[y]
                     for y in range(n))
    elif harness == "evolutionary":
        w = []
        for y in range(n):
            d = max(-2, min(2, scores[y] - scores[x]))
            tilt = Fraction(2) ** d if model == "strong" else Fraction(1)
            w.append(Fraction(1, 2) ** abs(y - x) * tilt)
        base = _normalize(w)
    elif harness == "agent":
        f = _feature(n)
        if model == "strong":
            w = [v * v for v in f]          # prior aligned with the feature
        else:
            w = list(reversed(f))           # weak model reads the feature backwards
        base = _normalize(w)
    else:
        raise ValueError(harness)
    if model == "weak" and harness != "agent":
        # A weak backbone flattens every structured kernel towards uniform.
        base = tuple(Fraction(1, 2) * base[y] + Fraction(1, 2) * Fraction(1, n)
                     for y in range(n))
    return base


def _next_incumbent(scores, x, y, tie_switch=False):
    if scores[y] > scores[x] or (tie_switch and scores[y] == scores[x]):
        return y
    return x


def value_table(scores, harness, model, max_steps, tie_switch=False):
    """V[t][x] = expected final incumbent score with t proposals remaining."""
    n = len(scores)
    kern = [kernel(harness, model, scores, x) for x in range(n)]
    V = [[Fraction(scores[x]) for x in range(n)]]
    for _ in range(max_steps):
        prev = V[-1]
        row = []
        for x in range(n):
            row.append(sum(kern[x][y] * prev[_next_incumbent(scores, x, y, tie_switch)]
                           for y in range(n)))
        V.append(row)
    return V


def expected_best(scores, harness, model, candidates, tie_switch=False):
    """Expected best score; the first candidate is uniform, then proposals."""
    if candidates < 1:
        return Fraction(0)
    n = len(scores)
    V = value_table(scores, harness, model, candidates - 1, tie_switch)
    return sum(V[candidates - 1][x] for x in range(n)) / n


def candidates_under_cost(harness, model, budget, overhead=0):
    c = cost_per_candidate(harness, model)
    if budget <= overhead:
        return 0
    return (budget - overhead) // c


def expected_best_cost(scores, harness, model, budget, overhead=0):
    k = candidates_under_cost(harness, model, budget, overhead)
    return expected_best(scores, harness, model, k)


def final_distribution(scores, harness, model, candidates, tie_switch=False):
    """Exact distribution of the final incumbent position."""
    n = len(scores)
    dist = [Fraction(1, n)] * n
    kern = [kernel(harness, model, scores, x) for x in range(n)]
    for _ in range(candidates - 1):
        new = [Fraction(0)] * n
        for x in range(n):
            if dist[x] == 0:
                continue
            for y in range(n):
                new[_next_incumbent(scores, x, y, tie_switch)] += dist[x] * kern[x][y]
        dist = new
    return tuple(dist)


def hit_optimum_prob(scores, harness, model, candidates):
    dist = final_distribution(scores, harness, model, candidates)
    top = max(scores)
    return sum(dist[x] for x in range(len(scores)) if scores[x] == top)


def _solve(matrix, rhs):
    """Exact Gaussian elimination for a small square Fraction system."""
    n = len(rhs)
    aug = [row[:] + [rhs[i]] for i, row in enumerate(matrix)]
    for col in range(n):
        piv = next(r for r in range(col, n) if aug[r][col] != 0)
        aug[col], aug[piv] = aug[piv], aug[col]
        pv = aug[col][col]
        aug[col] = [v / pv for v in aug[col]]
        for r in range(n):
            if r != col and aug[r][col] != 0:
                f = aug[r][col]
                aug[r] = [a - f * b for a, b in zip(aug[r], aug[col])]
    return [aug[i][n] for i in range(n)]


def expected_candidates_to_optimum(scores, harness, model):
    """Expected total candidates until the incumbent first is optimal.

    Returns None when the optimum is not reached with probability 1
    (e.g. greedy trapped on a local peak with positive probability).
    """
    n = len(scores)
    top = max(scores)
    transient = [x for x in range(n) if scores[x] < top]
    if not transient:
        return Fraction(1)
    idx = {x: i for i, x in enumerate(transient)}
    kern = [kernel(harness, model, scores, x) for x in range(n)]
    # Reachability of an optimum from every transient state (graph check).
    reach = {x: any(scores[_next_incumbent(scores, x, y)] == top and kern[x][y] > 0
                    for y in range(n)) for x in transient}
    changed = True
    while changed:
        changed = False
        for x in transient:
            if not reach[x] and any(
                    kern[x][y] > 0 and reach.get(_next_incumbent(scores, x, y), False)
                    for y in range(n)):
                reach[x] = True
                changed = True
    # Absorption a.s. also needs no closed transient class: check via the
    # linear system being solvable with the spectral condition approximated
    # by verifying every state can reach optimum AND the solved times are
    # finite positive; a closed class makes the matrix singular.
    if not all(reach.values()):
        return None
    m = len(transient)
    matrix = [[Fraction(1 if i == j else 0) for j in range(m)] for i in range(m)]
    for x in transient:
        i = idx[x]
        for y in range(n):
            nxt = _next_incumbent(scores, x, y)
            if nxt in idx:
                matrix[i][idx[nxt]] -= kern[x][y]
    try:
        times = _solve(matrix, [Fraction(1)] * m)
    except StopIteration:
        return None
    if any(t < 0 for t in times):
        return None
    # 1 initial candidate + expected proposals, averaged over the start.
    total = Fraction(0)
    for x in range(n):
        total += Fraction(1, n) * (0 if scores[x] == top else times[idx[x]])
    return 1 + total


def batch_expected_best(scores, harness, model, candidates, batch):
    """Proposals are generated in parallel batches from the same incumbent.

    The incumbent only updates between batches, so a batch of b proposals
    is worth less than b sequential proposals at equal candidate count.
    """
    n = len(scores)
    kern = [kernel(harness, model, scores, x) for x in range(n)]
    # dist over incumbent after the initial candidate
    dist = [Fraction(1, n)] * n
    remaining = candidates - 1
    while remaining > 0:
        b = min(batch, remaining)
        new = [Fraction(0)] * n
        for x in range(n):
            if dist[x] == 0:
                continue
            for ys in product(range(n), repeat=b):
                p = Fraction(1)
                best = x
                for y in ys:
                    p *= kern[x][y]
                    best = _next_incumbent(scores, best, y)
                new[best] += dist[x] * p
        dist = new
        remaining -= b
    return sum(dist[x] * scores[x] for x in range(n))


def portfolio_expected_best(scores, legs):
    """Run harnesses in sequence; the incumbent carries over.

    legs: list of (harness, model, candidates).  The first candidate of the
    first leg is uniform; later legs spend all their candidates proposing.
    """
    n = len(scores)
    # value function over incumbent, built backwards leg by leg
    value = [Fraction(scores[x]) for x in range(n)]
    for harness, model, cands in reversed(legs):
        kern = [kernel(harness, model, scores, x) for x in range(n)]
        steps = cands
        for _ in range(steps):
            value = [sum(kern[x][y] * value[_next_incumbent(scores, x, y)]
                         for y in range(n)) for x in range(n)]
    # The very first candidate overall is uniform and not a proposal:
    # recompute by treating legs[0] as (cands-1) proposals from a uniform start.
    # Simpler: rerun with adjusted first leg.
    if legs and legs[0][2] >= 1:
        adj = [(legs[0][0], legs[0][1], legs[0][2] - 1)] + list(legs[1:])
        value = [Fraction(scores[x]) for x in range(n)]
        for harness, model, cands in reversed(adj):
            kern = [kernel(harness, model, scores, x) for x in range(n)]
            for _ in range(cands):
                value = [sum(kern[x][y] * value[_next_incumbent(scores, x, y)]
                             for y in range(n)) for x in range(n)]
        return sum(value) / n
    return sum(value) / n


def noisy_expected_final(scores, harness, model, candidates, eps, archive=False):
    """Shared evaluator noise: comparisons flip with probability eps.

    Without an archive the reported program is the (possibly regressed)
    incumbent.  With an archive the best-ever true score is kept, but the
    search still steers by the noisy incumbent.
    State: (incumbent, best-ever score) when archive else incumbent.
    """
    n = len(scores)
    kern = [kernel(harness, model, scores, x) for x in range(n)]

    def accept_prob(x, y):
        if scores[y] > scores[x]:
            return 1 - eps
        if scores[y] < scores[x]:
            return eps
        return Fraction(1, 2)

    if not archive:
        value = [Fraction(scores[x]) for x in range(n)]
        for _ in range(candidates - 1):
            value = [sum(kern[x][y] * (accept_prob(x, y) * value[y]
                                       + (1 - accept_prob(x, y)) * value[x])
                         for y in range(n)) for x in range(n)]
        return sum(value) / n
    levels = sorted(set(scores))
    # value[x][b]: b = best-ever score so far (>= scores[x] not required)
    value = {x: {b: Fraction(max(b, scores[x])) for b in levels} for x in range(n)}
    for _ in range(candidates - 1):
        new = {}
        for x in range(n):
            new[x] = {}
            for b in levels:
                total = Fraction(0)
                for y in range(n):
                    a = accept_prob(x, y)
                    nb = max(b, scores[y])
                    total += kern[x][y] * (a * value[y][nb] + (1 - a) * value[x][nb])
                new[x][b] = total
        value = new
    return sum(value[x][scores[x]] for x in range(n)) / n


def plateau_stopping(scores, harness, model, max_candidates, patience):
    """Stop after `patience` consecutive non-improving proposals.

    Returns (expected best score, expected candidates actually spent).
    """
    n = len(scores)
    kern = [kernel(harness, model, scores, x) for x in range(n)]
    # DP over (incumbent, streak, proposals remaining) -> (score, spent)
    from functools import lru_cache

    @lru_cache(maxsize=None)
    def go(x, streak, remaining):
        if remaining == 0 or streak >= patience:
            return (Fraction(scores[x]), Fraction(0))
        score = Fraction(0)
        spent = Fraction(0)
        for y in range(n):
            nxt = _next_incumbent(scores, x, y)
            ns = 0 if nxt != x else streak + 1
            s, c = go(nxt, ns, remaining - 1)
            score += kern[x][y] * s
            spent += kern[x][y] * (1 + c)
        return (score, spent)

    score = sum(go(x, 0, max_candidates - 1)[0] for x in range(n)) / n
    spent = 1 + sum(go(x, 0, max_candidates - 1)[1] for x in range(n)) / n
    return score, spent


def run_diversity(scores, harness, model, candidates):
    """Two independent runs: same incumbent / same score, different program."""
    dist = final_distribution(scores, harness, model, candidates)
    same_pos = sum(p * p for p in dist)
    same_score = Fraction(0)
    for a in range(len(scores)):
        for b in range(len(scores)):
            if a != b and scores[a] == scores[b]:
                same_score += dist[a] * dist[b]
    exp_gap = sum(dist[a] * dist[b] * abs(scores[a] - scores[b])
                  for a in range(len(scores)) for b in range(len(scores)))
    return same_pos, same_score, exp_gap


def census_landscapes(n=6):
    """All score permutations of 0..n-1 on a path."""
    return permutations(range(n))


def ranking(values):
    """Harness names sorted by value desc, ties broken by name."""
    return tuple(sorted(values, key=lambda h: (-values[h], h)))


def census_rankings(n=6, cand_budget=8, cost_budget=16, model="weak"):
    """For every permutation landscape: rankings under both budget units."""
    top_changes = 0
    pair_reversals = 0
    pair_total = 0
    total = 0
    harness_means_cand = {h: Fraction(0) for h in HARNESSES}
    harness_means_cost = {h: Fraction(0) for h in HARNESSES}
    oracle_cand = Fraction(0)
    oracle_cost = Fraction(0)
    for scores in census_landscapes(n):
        total += 1
        vc = {h: expected_best(scores, h, model, cand_budget) for h in HARNESSES}
        vk = {h: expected_best_cost(scores, h, model, cost_budget) for h in HARNESSES}
        for h in HARNESSES:
            harness_means_cand[h] += vc[h]
            harness_means_cost[h] += vk[h]
        oracle_cand += max(vc.values())
        oracle_cost += max(vk.values())
        if ranking(vc)[0] != ranking(vk)[0]:
            top_changes += 1
        for i, a in enumerate(HARNESSES):
            for b in HARNESSES[i + 1:]:
                pair_total += 1
                if (vc[a] - vc[b]) * (vk[a] - vk[b]) < 0:
                    pair_reversals += 1
    return {
        "total": total,
        "top_changes": top_changes,
        "pair_reversals": pair_reversals,
        "pair_total": pair_total,
        "means_cand": {h: harness_means_cand[h] / total for h in HARNESSES},
        "means_cost": {h: harness_means_cost[h] / total for h in HARNESSES},
        "oracle_cand": oracle_cand / total,
        "oracle_cost": oracle_cost / total,
    }


def census_model_switch(n=6, cand_budget=8, cost_budget=16):
    """Pairwise harness reversals when the model backbone switches."""
    out = {}
    for unit in ("cand", "cost"):
        reversals = 0
        pairs = 0
        top_changes = 0
        total = 0
        for scores in census_landscapes(n):
            total += 1
            vals = {}
            for model in MODELS:
                if unit == "cand":
                    vals[model] = {h: expected_best(scores, h, model, cand_budget)
                                   for h in HARNESSES}
                else:
                    vals[model] = {h: expected_best_cost(scores, h, model, cost_budget)
                                   for h in HARNESSES}
            if ranking(vals["weak"])[0] != ranking(vals["strong"])[0]:
                top_changes += 1
            for i, a in enumerate(HARNESSES):
                for b in HARNESSES[i + 1:]:
                    pairs += 1
                    if (vals["weak"][a] - vals["weak"][b]) * \
                       (vals["strong"][a] - vals["strong"][b]) < 0:
                        reversals += 1
        out[unit] = {"reversals": reversals, "pairs": pairs,
                     "top_changes": top_changes, "total": total}
    return out
