"""Print the 10 exact benchmark tables (all values are Fractions)."""

from fractions import Fraction
from itertools import permutations

from harnessbudget.core import (
    HARNESSES, MODELS, batch_expected_best, census_model_switch,
    census_rankings, expected_best, expected_best_cost,
    expected_candidates_to_optimum, hit_optimum_prob, noisy_expected_final,
    plateau_stopping, portfolio_expected_best, run_diversity,
)

FAMILIES = {
    "slope": (0, 1, 2, 3, 4, 5),
    "centerpeak": (1, 3, 5, 4, 2, 0),
    "deceptive": (9, 7, 4, 2, 5, 10),
    "needle": (0, 0, 0, 0, 0, 10),
    "plateau": (5, 5, 5, 5, 5, 6),
    "twinpeak": (9, 3, 1, 2, 4, 9),
}


def f(v):
    return "  inf " if v is None else f"{float(v):.4f}"


def table1_census_budget_units():
    print("== 1. Census 720 permutation landscapes, weak model: candidate vs cost budget ==")
    r = census_rankings()
    print(f"top harness changes with budget unit: {r['top_changes']}/{r['total']}")
    print(f"pairwise reversals: {r['pair_reversals']}/{r['pair_total']}")
    print(f"{'harness':<15}{'cand=8':>9}{'cost=16':>9}")
    for h in HARNESSES:
        print(f"{h:<15}{f(r['means_cand'][h]):>9}{f(r['means_cost'][h]):>9}")
    print(f"{'oracle/landscape':<15}{f(r['oracle_cand']):>9}{f(r['oracle_cost']):>9}")


def table2_model_switch():
    print("\n== 2. Census: switching model backbone reverses harness pairs ==")
    out = census_model_switch()
    for unit in ("cand", "cost"):
        o = out[unit]
        print(f"{unit}: pair reversals {o['reversals']}/{o['pairs']}, "
              f"top changes {o['top_changes']}/{o['total']}")
    for model in MODELS:
        for unit in ("cand", "cost"):
            means = {}
            for h in HARNESSES:
                vals = [expected_best(s, h, model, 8) if unit == "cand"
                        else expected_best_cost(s, h, model, 16)
                        for s in permutations(range(6))]
                means[h] = sum(vals) / len(vals)
            print(model, unit, {h: round(float(v), 4) for h, v in means.items()})


def table3_families():
    print("\n== 3. Landscape families, expected best (cand=8 / cost=16, weak) ==")
    for name, s in FAMILIES.items():
        print(name, s)
        print("  cand8 ", {h: round(float(expected_best(s, h, 'weak', 8)), 3)
                            for h in HARNESSES})
        print("  cost16", {h: round(float(expected_best_cost(s, h, 'weak', 16)), 3)
                            for h in HARNESSES})
        print("  cand8 strong", {h: round(float(expected_best(s, h, 'strong', 8)), 3)
                                  for h in HARNESSES})


def table4_hitting():
    print("\n== 4. P(hit optimum in 8) / expected candidates to optimum, weak ==")
    for name, s in FAMILIES.items():
        row = {}
        for h in HARNESSES:
            t = expected_candidates_to_optimum(s, h, "weak")
            row[h] = (round(float(hit_optimum_prob(s, h, "weak", 8)), 3),
                      None if t is None else round(float(t), 2))
        print(name, row)
    s = FAMILIES["deceptive"]
    print("deceptive strong E[candidates]:",
          {h: (None if expected_candidates_to_optimum(s, h, "strong") is None
               else round(float(expected_candidates_to_optimum(s, h, "strong")), 2))
           for h in HARNESSES})


def table5_budget_scaling():
    print("\n== 5. Census means as the budget grows (weak) ==")
    perms = list(permutations(range(6)))
    for n in (2, 4, 8, 16, 32):
        means = {h: sum(expected_best(s, h, "weak", n) for s in perms) / 720
                  for h in HARNESSES}
        print(f"cand={n:<3}", {h: round(float(v), 4) for h, v in means.items()})
    for b in (4, 8, 16, 32, 64):
        means = {h: sum(expected_best_cost(s, h, "weak", b) for s in perms) / 720
                  for h in HARNESSES}
        print(f"cost={b:<3}", {h: round(float(v), 4) for h, v in means.items()})


def table6_cost_ratio():
    print("\n== 6. Centre-peak: agent (strong) vs independent as agent cost grows ==")
    s = FAMILIES["centerpeak"]
    budget = 64
    ind = expected_best(s, "independent", "weak", budget)
    print(f"independent weak, cost {budget}: {float(ind):.4f} ({budget} candidates)")
    for c in (1, 2, 4, 8, 16, 20, 32):
        k = budget // c
        print(f"agent strong cost/cand={c:<3} candidates={k:<3} "
              f"expected={float(expected_best(s, 'agent', 'strong', k)):.4f}")


def table7_batch():
    print("\n== 7. Parallel batches at equal candidate count ==")
    for name, h, total in (("slope", "tree", 12), ("deceptive", "greedy", 13),
                           ("centerpeak", "evolutionary", 13),
                           ("needle", "tree", 13)):
        s = FAMILIES[name]
        print(name, h, {b: round(float(batch_expected_best(s, h, "weak", total, b)), 4)
                        for b in (1, 2, 3, 4, 6)})


def table8_portfolio():
    print("\n== 8. Sequential portfolios, 8 candidates total, weak ==")
    for name in ("deceptive", "centerpeak", "needle", "twinpeak"):
        s = FAMILIES[name]
        best = None
        for a in HARNESSES:
            for b in HARNESSES:
                for k in range(1, 8):
                    v = portfolio_expected_best(s, [(a, "weak", k), (b, "weak", 8 - k)])
                    if best is None or v > best[0]:
                        best = (v, a, k, b)
        pure = {h: expected_best(s, h, "weak", 8) for h in HARNESSES}
        print(name, "best portfolio", best[1], best[2], "+", best[3], 8 - best[2],
              round(float(best[0]), 4),
              "best pure", max(pure, key=pure.get), round(float(max(pure.values())), 4))


def table9_noise_and_stopping():
    print("\n== 9. Evaluator noise (deceptive, 12 cand) and plateau stopping ==")
    s = FAMILIES["deceptive"]
    for eps in (Fraction(0), Fraction(1, 20), Fraction(1, 10),
                Fraction(1, 4), Fraction(1, 2)):
        print(f"eps={str(eps):<5} greedy no-archive "
              f"{float(noisy_expected_final(s, 'greedy', 'weak', 12, eps)):.4f} "
              f"archive {float(noisy_expected_final(s, 'greedy', 'weak', 12, eps, True)):.4f} "
              f"independent archive "
              f"{float(noisy_expected_final(s, 'independent', 'weak', 12, eps, True)):.4f}")
    for patience in (1, 2, 3, 5, 99):
        score, spent = plateau_stopping(s, "tree", "weak", 20, patience)
        print(f"patience={patience:<3} expected score {float(score):.4f} "
              f"expected candidates spent {float(spent):.3f}")


def table10_diversity_overhead():
    print("\n== 10. Run diversity (twinpeak, 8 cand) and fixed overhead ==")
    s = FAMILIES["twinpeak"]
    for h in HARNESSES:
        same_pos, same_score, gap = run_diversity(s, h, "weak", 8)
        print(f"{h:<15} same program {float(same_pos):.4f} "
              f"same score diff program {float(same_score):.4f} "
              f"E|score gap| {float(gap):.4f}")
    c = FAMILIES["centerpeak"]
    for overhead in (0, 8, 16, 24):
        print(f"agent strong cost budget 32 overhead {overhead}: "
              f"{float(expected_best_cost(c, 'agent', 'strong', 32, overhead)):.4f}")


if __name__ == "__main__":
    table1_census_budget_units()
    table2_model_switch()
    table3_families()
    table4_hitting()
    table5_budget_scaling()
    table6_cost_ratio()
    table7_batch()
    table8_portfolio()
    table9_noise_and_stopping()
    table10_diversity_overhead()
