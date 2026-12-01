"""
Study 3 — what does the safety shield actually contribute, and what is
left for the learned policy to contribute?

The sharpest criticism of the first draft was that the shield overrides
the policy during exactly the situations the paper is about, which makes
the reinforcement learning look decorative. That criticism is answerable
empirically rather than rhetorically, and this study is the answer: run
the SAME shield on top of six different wrapped policies, from a uniform
random policy to the trained DQN, over the same 30 seeds.

If the shield is doing all the work, then shielded-Random and
shielded-DQN should be indistinguishable on every metric. The design
predicts something more specific: identical on the emergency metrics (the
shield's guarantee is by construction independent of the policy) and
clearly separated on the congestion metrics (which the shield never
touches). It also reports the override rate, which is the natural
measure of how much of the guarantee the policy earns unaided — a policy
that never has to be overridden would satisfy the safety specification on
its own.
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
from research.baselines import WebsterController  # noqa: E402
from research.harness import (  # noqa: E402
    dqn_policy,
    heuristic_policy,
    random_policy,
    run_sumo_episode,
    tabular_policy,
)
from research.stats_util import compare, family, summarise  # noqa: E402
from rl.state_features import StateFeatureExtractor  # noqa: E402

ART = os.path.join(_BACKEND, "research", "artifacts")
RES = os.path.join(_BACKEND, "research", "results")
os.makedirs(RES, exist_ok=True)

EVAL_SEEDS = list(range(1000, 1030))
METRICS = ["reward", "emerg_acc", "amb_delay", "avg_queue", "switches", "shield_rate"]
CANONICAL_SEED = 42


def wrapped_policies():
    from rl.dqn_agent import DQNAgent

    ext = StateFeatureExtractor()
    q = np.load(os.path.join(ART, f"tab_sumo_{CANONICAL_SEED}.npy"))
    agent = DQNAgent(inference_mode=True)
    agent.load(os.path.join(ART, f"dqn_sumo_{CANONICAL_SEED}.pt"))
    return [
        ("Random", random_policy()),
        ("Fixed-Timer", heuristic_policy(FixedTimerController())),
        ("Webster", heuristic_policy(WebsterController())),
        ("Max-Pressure", heuristic_policy(MaxPressureController())),
        ("Q-Learning", tabular_policy(q)),
        ("DQN", dqn_policy(agent, ext)),
    ]


def main():
    t0 = time.time()
    raw = {}
    for label, policy in wrapped_policies():
        for shield in (False, True):
            key = f"{label} + Shield" if shield else label
            rows = [run_sumo_episode(policy, seed=s, shield=shield) for s in EVAL_SEEDS]
            raw[key] = {m: [r[m] for r in rows] for m in METRICS}
            print(
                f"[{time.strftime('%H:%M:%S')}] {key:24s} "
                f"acc={np.nanmean(raw[key]['emerg_acc']):5.1f} "
                f"delay={np.nanmean(raw[key]['amb_delay']):6.2f} "
                f"q={np.mean(raw[key]['avg_queue']):5.1f} "
                f"override={np.nanmean(raw[key]['shield_rate']):5.1f}%",
                flush=True,
            )

    summary = {k: {m: summarise(v[m]) for m in METRICS} for k, v in raw.items()}

    # Does the wrapped policy still matter once the shield is on?
    # Confirmatory family: shielded-DQN vs every other shielded
    # configuration, on the congestion metrics the shield never touches.
    comps_congestion = []
    comps_emergency = []
    for label, _ in wrapped_policies():
        if label == "DQN":
            continue
        for metric, bucket in (
            ("avg_queue", comps_congestion),
            ("reward", comps_congestion),
            ("emerg_acc", comps_emergency),
            ("amb_delay", comps_emergency),
        ):
            c = compare(
                "DQN + Shield",
                raw["DQN + Shield"][metric],
                f"{label} + Shield",
                raw[f"{label} + Shield"][metric],
                metric,
            )
            if c:
                bucket.append(c)

    out = {
        "study": "shield_decomposition",
        "eval_seeds": EVAL_SEEDS,
        "n_seeds": len(EVAL_SEEDS),
        "summary": summary,
        "raw": raw,
        "shielded_congestion_family_holm": family(comps_congestion, method="holm"),
        "shielded_emergency_family_holm": family(comps_emergency, method="holm"),
        "wall_clock_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(RES, "study3_shield.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("wrote study3_shield.json", flush=True)


if __name__ == "__main__":
    main()
