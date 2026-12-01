"""
Study 5 — Dueling + Prioritized Experience Replay, at 30 seeds.

The first draft compared the baseline DQN against Dueling+PER at five
seeds, observed a two-to-three-fold reduction in cross-seed standard
deviation, and could only report Levene's test at p=0.10-0.40 — that is,
the most interesting result in the architecture section was exactly the
one the seed count could not support. Variance is the quantity being
estimated here, and variance estimates converge slowly, so five seeds was
never going to be enough.

This re-run uses 30 independent training seeds per architecture in the
simplified environment (chosen because it is the only environment cheap
enough to train 60 agents in, and the claim under test is about training
variance, not about environment fidelity). Levene's and Bartlett's tests
are reported on the cross-seed spread, alongside the usual paired
comparison of central tendency.
"""

import json
import os
import sys
import time

import numpy as np
from scipy import stats as sps

_BACKEND = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _BACKEND)
sys.path.insert(0, os.path.join(_BACKEND, "sumo"))

from research.harness import dqn_policy, run_simple_episode  # noqa: E402
from research.stats_util import compare, summarise  # noqa: E402
from research.train import train_dqn  # noqa: E402
from rl.state_features import StateFeatureExtractor  # noqa: E402

RES = os.path.join(_BACKEND, "research", "results")
os.makedirs(RES, exist_ok=True)

TRAIN_SEEDS = [
    42,
    1337,
    7777,
    2024,
    9999,
    101,
    202,
    303,
    404,
    505,
    606,
    707,
    808,
    909,
    111,
    222,
    333,
    444,
    555,
    666,
    777,
    888,
    999,
    1212,
    2323,
    3434,
    4545,
    5656,
    6767,
    7878,
]
EVAL_SEEDS = list(range(2000, 2015))
EPISODES = 300
METRICS = ["reward", "emerg_acc", "amb_delay", "avg_queue"]


def evaluate(agent):
    policy = dqn_policy(agent, StateFeatureExtractor())
    rows = [run_simple_episode(policy, seed=s) for s in EVAL_SEEDS]
    return {m: float(np.nanmean([r[m] for r in rows])) for m in METRICS}


def main():
    t0 = time.time()
    arms = {"baseline": dict(dueling=False, per=False), "dueling_per": dict(dueling=True, per=True)}
    results = {a: {m: [] for m in METRICS} for a in arms}

    for i, seed in enumerate(TRAIN_SEEDS):
        for arm, kw in arms.items():
            agent, _ = train_dqn("simple", episodes=EPISODES, seed=seed, **kw)
            r = evaluate(agent)
            for m in METRICS:
                results[arm][m].append(r[m])
        print(
            f"[{time.strftime('%H:%M:%S')}] seed {seed} ({i+1}/{len(TRAIN_SEEDS)}) "
            f"base R={results['baseline']['reward'][-1]:8.1f} "
            f"acc={results['baseline']['emerg_acc'][-1]:5.1f} | "
            f"D+PER R={results['dueling_per']['reward'][-1]:8.1f} "
            f"acc={results['dueling_per']['emerg_acc'][-1]:5.1f}",
            flush=True,
        )

    variance_tests = {}
    for m in METRICS:
        a = np.array(results["baseline"][m], dtype=float)
        b = np.array(results["dueling_per"][m], dtype=float)
        keep = ~(np.isnan(a) | np.isnan(b))
        a, b = a[keep], b[keep]
        lev_stat, lev_p = sps.levene(a, b, center="median")
        bar_stat, bar_p = sps.bartlett(a, b)
        variance_tests[m] = {
            "std_baseline": float(np.std(a, ddof=1)),
            "std_dueling_per": float(np.std(b, ddof=1)),
            "variance_ratio_baseline_over_variant": float(
                np.var(a, ddof=1) / max(np.var(b, ddof=1), 1e-9)
            ),
            "levene_p": float(lev_p),
            "bartlett_p": float(bar_p),
            "n": int(a.size),
        }

    comps = [
        compare("baseline", results["baseline"][m], "dueling_per", results["dueling_per"][m], m)
        for m in METRICS
    ]

    out = {
        "study": "dueling_per_30seed",
        "environment": "simplified queueing simulator",
        "train_seeds": TRAIN_SEEDS,
        "eval_seeds": EVAL_SEEDS,
        "episodes_per_agent": EPISODES,
        "summary": {a: {m: summarise(results[a][m]) for m in METRICS} for a in arms},
        "raw": results,
        "variance_tests": variance_tests,
        "central_tendency": [c for c in comps if c],
        "wall_clock_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(RES, "study5_architecture.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("wrote study5_architecture.json", flush=True)


if __name__ == "__main__":
    main()
