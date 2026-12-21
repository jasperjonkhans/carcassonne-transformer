import unittest

from src.metrics.duel import summarize


class DuelMetricsTests(unittest.TestCase):
    def test_seed_pairs_stay_together_when_bootstrapping(self):
        games, turns = [], []
        for seed, first, a, b in (
            (1, "a", 20, 0),
            (1, "b", 0, 10),
            (2, "b", 10, 10),
            (2, "a", 10, 0),
        ):
            games.append(
                dict(
                    seed=seed,
                    first=first,
                    a_score=a,
                    b_score=b,
                    a_margin=a - b,
                    b_margin=b - a,
                )
            )
            for name in ("a", "b"):
                turns.append(
                    dict(policy=name, policy_ms=seed, cpu_ms=seed, claim="pass", free=0)
                )
        stats = summarize(
            games, turns, ("a", "b"), bootstrap_seed=12, bootstrap_samples=100
        )
        # Game margins vary from -10 to 20, but both two-game averages are +5.
        self.assertEqual(stats["margin"]["ci95"], [5.0, 5.0])
        self.assertEqual(stats["a"]["as_first"]["wins"], 2)
        self.assertEqual(stats["b"]["as_first"], {"wins": 1, "draws": 1, "losses": 0})
        self.assertEqual(stats["a"]["p50_ms"], 1.5)
        self.assertEqual(stats["a"]["no_meeples_pct"], 100)
