"""
Study 6 — how much does the 4320-state discretization actually lose?

"Severe perceptual aliasing" was asserted about the tabular encoder in
the first draft's own limitations section, but never measured. Aliasing
is measurable directly, and this study measures it two ways.

  1. Behavioural aliasing. Roll out real episodes, and for every visited
     situation record both the tabular state index and the 19-dimensional
     continuous feature vector. Group the situations by tabular index:
     every group is, by definition, a set of situations the tabular agent
     CANNOT tell apart. Then ask the trained DQN — which does see the
     continuous features — what it would do in each. The fraction of
     situations whose greedy action differs from the majority action of
     their own group is the aliasing rate: the proportion of decisions on
     which the discretization demonstrably destroys a distinction that a
     policy with access to the full state chooses to act on.

  2. Value spread within a cell. For each group, the spread of the DQN's
     max Q-value tells us how much return variation the tabular agent is
     forced to average over inside a single table entry.

Both are reported alongside the occupancy statistics of the table (how
many of the 4320 states are ever visited at all), which addresses the
separate question of whether the state space is the right size.
"""

import json
import os
import sys
import time
from collections import defaultdict

import numpy as np

_BACKEND = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _BACKEND)
sys.path.insert(0, os.path.join(_BACKEND, "sumo"))

from rl.state_encoder import N_STATES  # noqa: E402
from rl.state_features import StateFeatureExtractor  # noqa: E402

ART = os.path.join(_BACKEND, "research", "artifacts")
RES = os.path.join(_BACKEND, "research", "results")
os.makedirs(RES, exist_ok=True)

CANONICAL_SEED = 42
N_EPISODES = 60


def collect(policy_for_rollout, n_episodes=N_EPISODES):
    """Roll out episodes, recording (tabular index, feature vector)."""
    from research.harness import run_simple_episode

    samples = []
    extractor = StateFeatureExtractor()

    def recording_policy(ctx):
        samples.append(
            (
                int(ctx["state"]),
                extractor.extract(
                    emergency_active=ctx["emergency_active"],
                    ambulance_zone=ctx["ambulance_zone"],
                    active_signal=ctx["active_signal"],
                    queue_lengths=ctx["queue_lengths"],
                    emergency_eta=ctx["emergency_eta"],
                    distance=ctx["distance"],
                ),
            )
        )
        return policy_for_rollout(ctx)

    for s in range(3000, 3000 + n_episodes):
        run_simple_episode(recording_policy, seed=s)
    return samples


def main():
    t0 = time.time()
    import torch

    from research.harness import tabular_policy
    from rl.dqn_agent import DQNAgent

    q_table = np.load(os.path.join(ART, f"tab_simple_{CANONICAL_SEED}.npy"))
    agent = DQNAgent(inference_mode=True)
    agent.load(os.path.join(ART, f"dqn_simple_{CANONICAL_SEED}.pt"))

    samples = collect(tabular_policy(q_table))
    print(f"collected {len(samples)} decision situations", flush=True)

    # DQN greedy action and max Q for every situation.
    feats = np.array([f for _, f in samples], dtype=np.float32)
    with torch.no_grad():
        qv = agent.online_net(torch.from_numpy(feats)).numpy()
    actions = qv.argmax(axis=1)
    maxq = qv.max(axis=1)

    groups = defaultdict(list)
    for i, (idx, _) in enumerate(samples):
        groups[idx].append(i)

    disagreements = 0
    total = 0
    spreads = []
    multi_action_cells = 0
    for idx, members in groups.items():
        acts = actions[members]
        vals, counts = np.unique(acts, return_counts=True)
        majority = counts.max()
        disagreements += len(members) - majority
        total += len(members)
        if len(vals) > 1:
            multi_action_cells += 1
        if len(members) > 1:
            spreads.append(float(np.std(maxq[members], ddof=1)))

    visited = len(groups)
    tabular_actions = np.array([int(np.argmax(q_table[idx])) for idx, _ in samples])
    policy_agreement = float(np.mean(tabular_actions == actions) * 100)

    out = {
        "study": "state_aliasing",
        "n_situations": len(samples),
        "table_size": int(N_STATES),
        "states_visited": visited,
        "state_occupancy_pct": round(100.0 * visited / N_STATES, 2),
        "aliasing_rate_pct": round(100.0 * disagreements / max(total, 1), 2),
        "cells_with_conflicting_actions": multi_action_cells,
        "cells_with_conflicting_actions_pct": round(
            100.0 * multi_action_cells / max(visited, 1), 2
        ),
        "mean_within_cell_maxQ_std": float(np.mean(spreads)) if spreads else 0.0,
        "median_within_cell_maxQ_std": float(np.median(spreads)) if spreads else 0.0,
        "global_maxQ_std": float(np.std(maxq, ddof=1)),
        "tabular_vs_dqn_action_agreement_pct": round(policy_agreement, 2),
        "wall_clock_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(RES, "study6_aliasing.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
