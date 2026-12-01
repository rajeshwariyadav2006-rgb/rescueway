"""
Study 2 — the train/evaluation domain gap, as a transfer matrix.

The first draft reported a single alarming number: a DQN checkpoint that
scored 84.6% in SUMO scored 35.0% in the simplified environment. That is
a finding about one checkpoint, not about the two environments, because
no agent had ever been trained in both. Here every agent is trained in
each of three configurations (simplified-only, SUMO-only, and mixed) and
then evaluated in BOTH environments over the same 30 evaluation seeds,
producing a full transfer matrix. The diagonal is in-domain performance,
the off-diagonal is transfer, and the mixed row tests whether the gap is
a property of the environments or simply of never having trained on both.
"""

import json
import os
import sys
import time

import numpy as np

_BACKEND = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _BACKEND)
sys.path.insert(0, os.path.join(_BACKEND, "sumo"))

from research.harness import (  # noqa: E402
    dqn_policy,
    run_simple_episode,
    run_sumo_episode,
    tabular_policy,
)
from research.stats_util import compare, summarise  # noqa: E402
from rl.state_features import StateFeatureExtractor  # noqa: E402

ART = os.path.join(_BACKEND, "research", "artifacts")
RES = os.path.join(_BACKEND, "research", "results")
os.makedirs(RES, exist_ok=True)

EVAL_SEEDS = list(range(1000, 1030))
SEEDS_SUMO = [42, 1337, 7777, 2024, 9999]
METRICS = ["reward", "emerg_acc", "amb_delay", "avg_queue"]


def eval_policy(policy, env):
    runner = run_sumo_episode if env == "sumo" else run_simple_episode
    rows = [runner(policy, seed=s) for s in EVAL_SEEDS]
    return {m: [r[m] for r in rows] for m in METRICS}


def load_policies():
    """{(agent, train_env): [(seed, policy)]}"""
    from rl.dqn_agent import DQNAgent

    ext = StateFeatureExtractor()
    out = {}
    for train_env in ("simple", "sumo", "mixed"):
        tab = []
        for s in SEEDS_SUMO:
            p = os.path.join(ART, f"tab_{train_env}_{s}.npy")
            if os.path.exists(p):
                tab.append((s, tabular_policy(np.load(p))))
        out[("tabular", train_env)] = tab

        dqn = []
        for s in SEEDS_SUMO:
            p = os.path.join(ART, f"dqn_{train_env}_{s}.pt")
            if os.path.exists(p):
                agent = DQNAgent(inference_mode=True)
                agent.load(p)
                dqn.append((s, dqn_policy(agent, ext)))
        out[("dqn", train_env)] = dqn
    return out


def main():
    t0 = time.time()
    policies = load_policies()
    matrix = {}
    per_seed = {}

    for (agent, train_env), entries in policies.items():
        for eval_env in ("simple", "sumo"):
            key = f"{agent}|train={train_env}|eval={eval_env}"
            seed_means = {m: [] for m in METRICS}
            for seed, policy in entries:
                res = eval_policy(policy, eval_env)
                for m in METRICS:
                    seed_means[m].append(float(np.nanmean(res[m])))
            matrix[key] = {m: summarise(seed_means[m]) for m in METRICS}
            per_seed[key] = seed_means
            print(
                f"[{time.strftime('%H:%M:%S')}] {key:38s} "
                f"acc={matrix[key]['emerg_acc']['mean']:5.1f} "
                f"delay={matrix[key]['amb_delay']['mean']:6.2f} "
                f"(n={matrix[key]['emerg_acc']['n']} training seeds)",
                flush=True,
            )

    # The headline question: does the same agent, trained in one
    # environment, lose accuracy when moved to the other — and does
    # mixed training remove that loss?
    gaps = {}
    for agent in ("tabular", "dqn"):
        for train_env in ("simple", "sumo", "mixed"):
            a = per_seed.get(f"{agent}|train={train_env}|eval=sumo", {}).get("emerg_acc")
            b = per_seed.get(f"{agent}|train={train_env}|eval=simple", {}).get("emerg_acc")
            if not a or not b:
                continue
            gaps[f"{agent}|{train_env}"] = {
                "sumo_minus_simple_pp": float(np.mean(a) - np.mean(b)),
                "paired": compare("eval=sumo", a, "eval=simple", b, "emerg_acc"),
            }

    out = {
        "study": "domain_gap_transfer_matrix",
        "eval_seeds": EVAL_SEEDS,
        "training_seeds": SEEDS_SUMO,
        "matrix": matrix,
        "per_training_seed": per_seed,
        "gaps": gaps,
        "wall_clock_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(RES, "study2_domain_gap.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("wrote study2_domain_gap.json", flush=True)


if __name__ == "__main__":
    main()
