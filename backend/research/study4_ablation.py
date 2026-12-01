"""
Study 4 — reward-component ablation, properly powered.

The first draft ran this at three seeds (null), re-ran it at ten
(significant, but in the counter-intuitive direction: the agent trained
WITHOUT the ambulance-delay reward term achieved lower delay than the
agent trained with it), and left the contradiction unresolved with
achieved power of 0.63-0.76, below the project's own 0.80 convention.

This re-run does three things the earlier one did not:

  1. It runs at 30 paired seeds, the project's own robustness-study
     convention, so the result is either confirmed or refuted at
     adequate power rather than left open.
  2. It evaluates every trained pair on a held-out evaluation seed set
     that is disjoint from the training seeds, so the comparison is not
     contaminated by the specific episodes each agent trained on.
  3. It tests a MECHANISM rather than only reporting the sign. If the
     counter-intuitive direction is real, the most plausible explanation
     is that the delay term rewards holding the ambulance's zone green,
     which suppresses switching, which lets the other approaches build
     queues that the ambulance's own approach then inherits. That
     predicts the ablated agent switches more and carries shorter
     queues. Switch count and queue length are therefore recorded and
     tested alongside the delay outcome, which turns "unresolved
     discrepancy" into a falsifiable claim.
"""

import json
import os
import sys
import time

import numpy as np

_BACKEND = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _BACKEND)
sys.path.insert(0, os.path.join(_BACKEND, "sumo"))

from research.harness import run_simple_episode, tabular_policy  # noqa: E402
from research.stats_util import compare, family, summarise  # noqa: E402
from research.train import train_tabular  # noqa: E402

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
EVAL_SEEDS = list(range(2000, 2020))
EPISODES = 3000
METRICS = ["amb_delay", "stop_rate", "switches", "avg_queue", "emerg_acc", "reward"]


def evaluate(q):
    policy = tabular_policy(q)
    rows = [run_simple_episode(policy, seed=s) for s in EVAL_SEEDS]
    return {m: float(np.nanmean([r[m] for r in rows])) for m in METRICS}


def main():
    t0 = time.time()
    baseline = {m: [] for m in METRICS}
    ablated = {m: [] for m in METRICS}

    for i, seed in enumerate(TRAIN_SEEDS):
        q_base, _ = train_tabular(
            "simple", episodes=EPISODES, seed=seed, disable_delay_reward=False
        )
        q_abl, _ = train_tabular("simple", episodes=EPISODES, seed=seed, disable_delay_reward=True)
        rb, ra = evaluate(q_base), evaluate(q_abl)
        for m in METRICS:
            baseline[m].append(rb[m])
            ablated[m].append(ra[m])
        print(
            f"[{time.strftime('%H:%M:%S')}] seed {seed} ({i+1}/{len(TRAIN_SEEDS)}) "
            f"delay {rb['amb_delay']:.3f} vs {ra['amb_delay']:.3f}  "
            f"switches {rb['switches']:.1f} vs {ra['switches']:.1f}",
            flush=True,
        )

    comps = []
    for m in METRICS:
        c = compare("with delay term", baseline[m], "delay term ablated", ablated[m], m)
        if c:
            comps.append(c)

    out = {
        "study": "reward_component_ablation_30seed",
        "train_seeds": TRAIN_SEEDS,
        "eval_seeds": EVAL_SEEDS,
        "episodes_per_agent": EPISODES,
        "n_pairs": len(TRAIN_SEEDS),
        "summary": {
            "with_delay_term": {m: summarise(baseline[m]) for m in METRICS},
            "delay_term_ablated": {m: summarise(ablated[m]) for m in METRICS},
        },
        "raw": {"with_delay_term": baseline, "delay_term_ablated": ablated},
        "family_holm": family(comps, method="holm"),
        "wall_clock_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(RES, "study4_ablation.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("wrote study4_ablation.json", flush=True)


if __name__ == "__main__":
    main()
