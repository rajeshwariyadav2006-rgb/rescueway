"""
Study 11 — does the ranking survive a change of demand?

Two gaps motivate this. First, every result in the first draft came from
a single demand regime, so nothing in it distinguished "this controller
is better" from "this controller is better at exactly this arrival rate".
Second, the Webster baseline turns out to be uninformative under the
medium pattern: Webster's method applied to this network's symmetric
medium demand yields a five-step (25 s) green per approach, which is
exactly the hand-chosen setting of the project's own Fixed-Timer, so the
two controllers coincide tick for tick. That coincidence is a small
validation of the Fixed-Timer setting, but it means the external
fixed-time baseline only becomes a distinct data point under ASYMMETRIC
demand, where Webster apportions green unequally and Fixed-Timer cannot.

This study therefore evaluates the field across three regimes — low,
high, and rush_hour (the asymmetric one, and the one held out of training
entirely) — and reports whether the ordering of controllers is stable.
Policies are evaluated exactly as trained: no retraining, no retuning,
which is what makes rush_hour a genuine held-out generalisation test.
"""

import json
import os
import sys
import time

import numpy as np

_BACKEND = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _BACKEND)
sys.path.insert(0, os.path.join(_BACKEND, "sumo"))

from controllers.fixed_timer import FixedTimerController  # noqa: E402
from controllers.max_pressure import MaxPressureController  # noqa: E402
from controllers.rule_based import RuleBasedController  # noqa: E402
from research.baselines import SOTLController, WebsterController  # noqa: E402
from research.harness import (  # noqa: E402
    dqn_policy,
    heuristic_policy,
    run_sumo_episode,
    tabular_policy,
)
from research.stats_util import compare, family, summarise  # noqa: E402
from rl.state_features import StateFeatureExtractor  # noqa: E402

ART = os.path.join(_BACKEND, "research", "artifacts")
RES = os.path.join(_BACKEND, "research", "results")
os.makedirs(RES, exist_ok=True)

EVAL_SEEDS = list(range(1000, 1015))  # 15 seeds x 3 patterns
PATTERNS = ["low", "high", "rush_hour"]
METRICS = ["reward", "emerg_acc", "amb_delay", "avg_queue"]
CANONICAL_SEED = 42


def build():
    from rl.dqn_agent import DQNAgent

    ext = StateFeatureExtractor()
    q = np.load(os.path.join(ART, f"tab_sumo_{CANONICAL_SEED}.npy"))
    agent = DQNAgent(inference_mode=True)
    agent.load(os.path.join(ART, f"dqn_sumo_{CANONICAL_SEED}.pt"))
    return [
        ("Fixed-Timer", heuristic_policy(FixedTimerController()), False, False),
        ("Webster [fixed-time]", heuristic_policy(WebsterController()), False, False),
        ("SOTL [external]", heuristic_policy(SOTLController()), False, False),
        ("Max-Pressure [external]", heuristic_policy(MaxPressureController()), False, False),
        ("Q-Learning (raw)", tabular_policy(q), False, False),
        ("DQN (raw)", dqn_policy(agent, ext), False, False),
        ("DQN + Shield", dqn_policy(agent, ext), True, False),
        ("Rule-Based (oracle)", heuristic_policy(RuleBasedController()), False, True),
    ]


def main():
    t0 = time.time()
    raw = {}
    oracles = set()
    for pattern in PATTERNS:
        for label, policy, shield, is_oracle in build():
            if is_oracle:
                oracles.add(label)
            rows = [
                run_sumo_episode(policy, seed=s, shield=shield, pattern=pattern) for s in EVAL_SEEDS
            ]
            key = f"{pattern}|{label}"
            raw[key] = {m: [r[m] for r in rows] for m in METRICS}
            print(
                f"[{time.strftime('%H:%M:%S')}] {key:40s} "
                f"acc={np.nanmean(raw[key]['emerg_acc']):5.1f} "
                f"delay={np.nanmean(raw[key]['amb_delay']):6.2f} "
                f"q={np.mean(raw[key]['avg_queue']):5.1f}",
                flush=True,
            )

    # Is the ordering the same in every regime?
    rankings = {}
    for pattern in PATTERNS:
        rankable = [l for l, _, _, o in build() if not o]
        rankings[pattern] = sorted(
            rankable, key=lambda l: np.nanmean(raw[f"{pattern}|{l}"]["amb_delay"])
        )

    # Held-out generalisation: the deployed policy against each external
    # baseline on the rush_hour pattern, which no agent trained on.
    comps = []
    for label in [
        "Fixed-Timer",
        "Webster [fixed-time]",
        "SOTL [external]",
        "Max-Pressure [external]",
    ]:
        for metric in ("emerg_acc", "amb_delay"):
            c = compare(
                "DQN + Shield",
                raw["rush_hour|DQN + Shield"][metric],
                label,
                raw[f"rush_hour|{label}"][metric],
                metric,
            )
            if c:
                comps.append(c)

    out = {
        "study": "demand_regime_generalisation",
        "patterns": PATTERNS,
        "eval_seeds": EVAL_SEEDS,
        "n_seeds_per_cell": len(EVAL_SEEDS),
        "summary": {k: {m: summarise(v[m]) for m in METRICS} for k, v in raw.items()},
        "raw": raw,
        "ranking_by_ambulance_delay": rankings,
        "ranking_identical_across_patterns": len({tuple(v) for v in rankings.values()}) == 1,
        "held_out_rush_hour_family_holm": family(comps, method="holm"),
        "wall_clock_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(RES, "study11_demand.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("wrote study11_demand.json", flush=True)


if __name__ == "__main__":
    main()
