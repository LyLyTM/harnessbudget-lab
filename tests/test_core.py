import unittest
from fractions import Fraction
from itertools import permutations

from harnessbudget.core import (
    HARNESSES, MODELS, batch_expected_best, candidates_under_cost,
    census_model_switch, census_rankings, cost_per_candidate,
    expected_best, expected_best_cost, expected_candidates_to_optimum,
    final_distribution, hit_optimum_prob, kernel, noisy_expected_final,
    plateau_stopping, portfolio_expected_best, run_diversity,
)

SLOPE = (0, 1, 2, 3, 4, 5)
CENTER = (1, 3, 5, 4, 2, 0)
DECEPTIVE = (9, 7, 4, 2, 5, 10)
NEEDLE = (0, 0, 0, 0, 0, 10)
PLATEAU = (5, 5, 5, 5, 5, 6)
TWIN = (9, 3, 1, 2, 4, 9)


class KernelTest(unittest.TestCase):
    def test_kernels_are_distributions(self):
        for h in HARNESSES:
            for m in MODELS:
                for x in range(6):
                    self.assertEqual(sum(kernel(h, m, DECEPTIVE, x)), 1)

    def test_costs_double_for_strong_model(self):
        for h in HARNESSES:
            self.assertEqual(cost_per_candidate(h, "strong"),
                             2 * cost_per_candidate(h, "weak"))

    def test_candidates_under_cost_floors_and_overhead(self):
        self.assertEqual(candidates_under_cost("agent", "weak", 16), 4)
        self.assertEqual(candidates_under_cost("agent", "weak", 16, overhead=8), 2)
        self.assertEqual(candidates_under_cost("agent", "weak", 8, overhead=8), 0)


class ExpectedBestTest(unittest.TestCase):
    def test_one_candidate_is_uniform_mean(self):
        for h in HARNESSES:
            for m in MODELS:
                self.assertEqual(expected_best(DECEPTIVE, h, m, 1),
                                 Fraction(sum(DECEPTIVE), 6))

    def test_zero_candidates_zero(self):
        self.assertEqual(expected_best(DECEPTIVE, "tree", "weak", 0), 0)

    def test_monotone_in_candidates(self):
        for h in HARNESSES:
            vals = [expected_best(DECEPTIVE, h, "weak", k) for k in range(1, 13)]
            self.assertEqual(vals, sorted(vals))

    def test_independent_closed_form(self):
        # P(best <= s) for iid uniform candidates, exact.
        for k in (1, 2, 5, 8):
            expect = Fraction(0)
            for v in range(6):
                below = sum(1 for s in SLOPE if s < v)
                upto = sum(1 for s in SLOPE if s <= v)
                expect += v * (Fraction(upto, 6) ** k - Fraction(below, 6) ** k)
            self.assertEqual(expected_best(SLOPE, "independent", "weak", k), expect)

    def test_distribution_matches_expectation(self):
        for h in HARNESSES:
            dist = final_distribution(DECEPTIVE, h, "weak", 8)
            self.assertEqual(sum(dist), 1)
            self.assertEqual(sum(dist[x] * DECEPTIVE[x] for x in range(6)),
                             expected_best(DECEPTIVE, h, "weak", 8))

    def test_hit_probability_independent(self):
        self.assertEqual(hit_optimum_prob(SLOPE, "independent", "weak", 8),
                         1 - Fraction(5, 6) ** 8)

    def test_tie_switch_helps_on_plateau(self):
        self.assertGreater(expected_best(PLATEAU, "greedy", "strong", 8, True),
                           expected_best(PLATEAU, "greedy", "strong", 8, False))


class HittingTimeTest(unittest.TestCase):
    def test_independent_geometric(self):
        self.assertEqual(expected_candidates_to_optimum(SLOPE, "independent", "weak"), 6)

    def test_greedy_strong_trapped_on_deceptive(self):
        # Pure uphill greedy can sit on the local peak forever: no finite mean.
        self.assertIsNone(expected_candidates_to_optimum(DECEPTIVE, "greedy", "strong"))

    def test_weak_flattening_escapes(self):
        t = expected_candidates_to_optimum(DECEPTIVE, "greedy", "weak")
        self.assertIsNotNone(t)
        self.assertGreater(t, 6)

    def test_all_optimal_landscape(self):
        self.assertEqual(expected_candidates_to_optimum((3, 3, 3), "tree", "weak"), 1)


class BatchPortfolioTest(unittest.TestCase):
    def test_batch_one_equals_sequential(self):
        self.assertEqual(batch_expected_best(DECEPTIVE, "tree", "weak", 9, 1),
                         expected_best(DECEPTIVE, "tree", "weak", 9))

    def test_batch_can_beat_sequential_by_not_trapping(self):
        seq = batch_expected_best(DECEPTIVE, "greedy", "weak", 13, 1)
        par = batch_expected_best(DECEPTIVE, "greedy", "weak", 13, 3)
        self.assertGreater(par, seq)

    def test_portfolio_single_leg_equals_pure(self):
        self.assertEqual(portfolio_expected_best(DECEPTIVE, [("tree", "weak", 8)]),
                         expected_best(DECEPTIVE, "tree", "weak", 8))

    def test_portfolio_order_matters(self):
        a = portfolio_expected_best(DECEPTIVE, [("independent", "weak", 4),
                                                ("greedy", "weak", 4)])
        b = portfolio_expected_best(DECEPTIVE, [("greedy", "weak", 4),
                                                ("independent", "weak", 4)])
        self.assertNotEqual(a, b)


class NoiseStoppingTest(unittest.TestCase):
    def test_no_noise_matches_clean(self):
        self.assertEqual(noisy_expected_final(DECEPTIVE, "greedy", "weak", 12, Fraction(0)),
                         expected_best(DECEPTIVE, "greedy", "weak", 12))
        self.assertEqual(noisy_expected_final(DECEPTIVE, "greedy", "weak", 12,
                                              Fraction(0), archive=True),
                         expected_best(DECEPTIVE, "greedy", "weak", 12))

    def test_archive_independent_invariant_to_noise(self):
        clean = noisy_expected_final(DECEPTIVE, "independent", "weak", 12, Fraction(0), True)
        for eps in (Fraction(1, 10), Fraction(1, 4), Fraction(1, 2)):
            self.assertEqual(
                noisy_expected_final(DECEPTIVE, "independent", "weak", 12, eps, True), clean)

    def test_noise_without_archive_regresses(self):
        self.assertLess(noisy_expected_final(DECEPTIVE, "greedy", "weak", 12, Fraction(1, 4)),
                        noisy_expected_final(DECEPTIVE, "greedy", "weak", 12, Fraction(0)))

    def test_moderate_noise_with_archive_helps_greedy_escape(self):
        self.assertGreater(
            noisy_expected_final(DECEPTIVE, "greedy", "weak", 12, Fraction(1, 4), True),
            noisy_expected_final(DECEPTIVE, "greedy", "weak", 12, Fraction(0), True))

    def test_plateau_stopping_saves_candidates(self):
        score, spent = plateau_stopping(DECEPTIVE, "tree", "weak", 20, 3)
        full_score, full_spent = plateau_stopping(DECEPTIVE, "tree", "weak", 20, 99)
        self.assertLess(spent, full_spent)
        self.assertEqual(full_spent, 20)
        self.assertLess(score, full_score)


class DiversityTest(unittest.TestCase):
    def test_twin_peaks_same_score_different_program(self):
        same_pos, same_score, gap = run_diversity(TWIN, "tree", "weak", 8)
        self.assertGreater(same_score, 0)
        self.assertGreater(same_pos, 0)
        self.assertGreater(gap, 0)

    def test_distinct_scores_no_same_score_different_program(self):
        _, same_score, _ = run_diversity(SLOPE, "tree", "weak", 8)
        self.assertEqual(same_score, 0)


class CensusTest(unittest.TestCase):
    def test_budget_unit_reverses_rankings(self):
        r = census_rankings()
        self.assertEqual(r["total"], 720)
        self.assertGreater(r["top_changes"], 360)          # majority of landscapes
        self.assertGreater(r["pair_reversals"], 0)
        # Under the cost budget independent sampling is the census oracle:
        # it is top on every permutation landscape at these parameters.
        self.assertEqual(r["oracle_cost"], r["means_cost"]["independent"])
        self.assertGreater(r["oracle_cand"], max(r["means_cand"].values()))

    def test_model_switch_reverses_pairs(self):
        out = census_model_switch()
        self.assertGreater(out["cand"]["reversals"], out["cost"]["reversals"])
        self.assertGreater(out["cand"]["top_changes"], 0)

    def test_census_means_recompute(self):
        total = sum(expected_best(s, "tree", "weak", 8) for s in permutations(range(6)))
        r = census_rankings()
        self.assertEqual(r["means_cand"]["tree"], total / 720)


if __name__ == "__main__":
    unittest.main()
