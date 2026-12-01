"""
Study 1 — flagship benchmark.

Every controller is evaluated natively in SUMO, over the same 30
evaluation seeds, through the same runner, with the same metric
definitions. Nothing in this table comes from the simplified environment;
the earlier draft's flagship table mixed the two and is superseded.

The controller field is deliberately wide: two non-learned heuristics
written for this project (Fixed-Timer, Random), two published external
baselines (Webster 1958 fixed-time, SOTL / Cools et al. 2013), one
published non-learned adaptive method (Max-Pressure / Varaiya 2013), the
perfect-information Rule-Based oracle (reported as a ceiling, excluded
from ranking), and the learned policies raw and shielded.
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
from controllers.random_controller import RandomController  # noqa: E402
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

EVAL_SEEDS = list(range(1000, 1030))  # 30 evaluation seeds
METRICS = ["reward", "emerg_acc", "amb_delay", "stop_rate", "avg_queue", "switches"]
CANONICAL_SEED = 42


def build_controllers():
    """Return [(label, policy, shielded, is_oracle)]."""
    from rl.dqn_agent import DQNAgent

    q_sumo = np.load(os.path.join(ART, f"tab_sumo_{CANONICAL_SEED}.npy"))
    q_mixed = np.load(os.path.join(ART, f"tab_mixed_{CANONICAL_SEED}.npy"))

    dqn_sumo = DQNAgent(inference_mode=True)
    dqn_sumo.load(os.path.join(ART, f"dqn_sumo_{CANONICAL_SEED}.pt"))
    dqn_mixed = DQNAgent(inference_mode=True)
    dqn_mixed.load(os.path.join(ART, f"dqn_mixed_{CANONICAL_SEED}.pt"))

    ext = StateFeatureExtractor()

    return [
        ("Fixed-Timer", heuristic_policy(FixedTimerController()), False, False),
        ("Random", heuristic_policy(RandomController()), False, False),
        ("Webster [fixed-time]", heuristic_policy(WebsterController()), False, False),
        ("SOTL [external]", heuristic_policy(SOTLController()), False, False),
        ("Max-Pressure [external]", heuristic_policy(MaxPressureController()), False, False),
        ("Q-Learning (raw)", tabular_policy(q_sumo), False, False),
        ("Q-Learning + Shield", tabular_policy(q_sumo), True, False),
        ("DQN (raw)", dqn_policy(dqn_sumo, ext), False, False),
        ("DQN + Shield", dqn_policy(dqn_sumo, ext), True, False),
        ("DQN-mixed (raw)", dqn_policy(dqn_mixed, ext), False, False),
        ("Q-Learning-mixed (raw)", tabular_policy(q_mixed), False, False),
        ("Rule-Based (oracle)", heuristic_policy(RuleBasedController()), False, True),
    ]


def main():
    t0 = time.time()
    raw = {}
    oracles = set()
    for label, policy, shield, is_oracle in build_controllers():
        if is_oracle:
            oracles.add(label)
        rows = []
        for s in EVAL_SEEDS:
            rows.append(run_sumo_episode(policy, seed=s, shield=shield))
        raw[label] = {m: [r[m] for r in rows] for m in METRICS}
        print(
            f"[{time.strftime('%H:%M:%S')}] {label:26s} "
            f"acc={np.nanmean(raw[label]['emerg_acc']):5.1f}  "
            f"delay={np.nanmean(raw[label]['amb_delay']):6.2f}  "
            f"q={np.mean(raw[label]['avg_queue']):5.1f}  "
            f"R={np.mean(raw[label]['reward']):8.1f}",
            flush=True,
        )

    summary = {label: {m: summarise(v[m]) for m in METRICS} for label, v in raw.items()}

    # Confirmatory family: the deployed shielded DQN against every
    # rankable (non-oracle) controller, on the two metrics the system
    # exists to improve. Holm-Bonferroni across the whole family.
    reference = "DQN + Shield"
    families = {}
    for metric in ("emerg_acc", "amb_delay"):
        comps = []
        for label in raw:
            if label == reference or label in oracles:
                continue
            c = compare(reference, raw[reference][metric], label, raw[label][metric], metric)
            if c:
                comps.append(c)
        families[metric] = family(comps, method="holm")

    out = {
        "study": "flagship_sumo_benchmark",
        "environment": "SUMO/TraCI (microscopic), medium pattern, 300 s episodes",
        "eval_seeds": EVAL_SEEDS,
        "n_seeds": len(EVAL_SEEDS),
        "oracle_controllers": sorted(oracles),
        "summary": summary,
        "raw": raw,
        "confirmatory_family": families,
        "wall_clock_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(RES, "study1_flagship.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("wrote study1_flagship.json", flush=True)


if __name__ == "__main__":
    main()
