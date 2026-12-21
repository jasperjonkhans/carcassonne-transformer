"""Two-player head-to-head metrics; games sharing a deck seed form one sample."""

from collections import Counter, defaultdict

import numpy as np


def _record(margins):
    return {
        "wins": sum(x > 0 for x in margins),
        "draws": sum(x == 0 for x in margins),
        "losses": sum(x < 0 for x in margins),
    }


def summarize(games, turns, names, bootstrap_seed, bootstrap_samples):
    result = {"games": len(games), "turns": len(turns)}
    first, second = names
    pairs = defaultdict(list)
    for game in games:
        pairs[game["seed"]].append(game[first + "_score"] - game[second + "_score"])
    # Resample whole seat-swapped pairs, not individual games or moves.
    margins = np.array(list(pairs.values())).mean(axis=1)
    rng = np.random.default_rng(bootstrap_seed)
    means = rng.choice(margins, size=(bootstrap_samples, len(margins))).mean(axis=1)
    result["margin"] = {
        "direction": f"{first} minus {second}",
        "mean": float(margins.mean()),
        "ci95": np.percentile(means, [2.5, 97.5]).tolist(),
        "seed_pairs": _record(margins.tolist()),
    }
    for name in names:
        rows = [t for t in turns if t["policy"] == name]
        scores = [g[name + "_score"] for g in games]
        diff = [g[name + "_margin"] for g in games]
        times = np.array([t["policy_ms"] for t in rows])
        claims = Counter(t["claim"] for t in rows)
        result[name] = {
            **_record(diff),
            "as_first": _record(
                [g[name + "_margin"] for g in games if g["first"] == name]
            ),
            "as_second": _record(
                [g[name + "_margin"] for g in games if g["first"] != name]
            ),
            "score_mean": sum(scores) / len(games),
            "score_sd": float(np.std(scores)),
            "decisions": len(rows),
            "claims_per_game": (len(rows) - claims["pass"]) / len(games),
            "claims": dict(claims),
            "no_meeples_pct": 100 * sum(not t["free"] for t in rows) / len(rows),
            "mean_ms": float(times.mean()),
            "p50_ms": float(np.median(times)),
            "p95_ms": float(np.percentile(times, 95)),
            "p99_ms": float(np.percentile(times, 99)),
            "policy_ms_per_game": float(times.sum() / len(games)),
            "cpu_ms_per_decision": sum(t["cpu_ms"] for t in rows) / len(rows),
        }
    return result
