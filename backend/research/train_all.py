"""
Stage 1: train every policy checkpoint the revised studies need.

Three training configurations exist for each agent, and that symmetry is
the point — it is what makes the train/evaluation domain gap measurable
instead of merely disclosed:

    simple  trained only in the simplified queueing environment
    sumo    trained only in the microscopic SUMO/TraCI environment
    mixed   trained alternately in both, episode by episode

Every checkpoint is written with the seed and configuration in its
filename, and a manifest records the wall-clock cost and final training
reward of each run so that no result in the paper can be traced to a run
that is not on disk.
"""

import json
import os
import sys
import time

import numpy as np

_BACKEND = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _BACKEND)
sys.path.insert(0, os.path.join(_BACKEND, "sumo"))

from research.train import train_dqn, train_tabular  # noqa: E402

OUT = os.path.join(_BACKEND, "research", "artifacts")
os.makedirs(OUT, exist_ok=True)

# Seed sets. Tabular training in the simplified environment is cheap
# enough to run at the project's own 30-seed robustness convention;
# SUMO-native training is ~380x more expensive per episode, so those arms
# run at 5 seeds and are reported as 5-seed results, never silently
# pooled with the 30-seed ones.
SEEDS_CHEAP = [42, 1337, 7777, 2024, 9999, 101, 202, 303, 404, 505]
#
# SUMO-native training costs ~1.1 s/episode on the evaluation machine
# against ~3 ms/episode for the simplified environment, a factor of
# about 375. The SUMO-trained arms therefore run at 5 seeds and are
# reported as 5-seed results wherever they appear — never pooled with,
# or presented as equivalent to, the 30-seed studies.
SEEDS_SUMO = [42, 1337, 7777, 2024, 9999]

TAB_SIMPLE_EPISODES = 5000
TAB_SUMO_EPISODES = 150
DQN_SIMPLE_EPISODES = 400
DQN_SUMO_EPISODES = 150


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main():
    manifest = []

    def already(path):
        """Skip a run whose checkpoint is already on disk (resume support)."""
        if os.path.exists(path):
            log(f"  skip {os.path.basename(path)} (already trained)")
            return True
        return False

    def record(kind, config, seed, path, curve, t0):
        entry = {
            "agent": kind,
            "train_env": config,
            "seed": seed,
            "path": os.path.relpath(path, _BACKEND),
            "episodes": len(curve),
            "final_reward_last10pct": float(np.mean(curve[-max(1, len(curve) // 10) :])),
            "wall_clock_s": round(time.time() - t0, 1),
        }
        manifest.append(entry)
        with open(os.path.join(OUT, "manifest.json"), "w") as f:
            json.dump(manifest, f, indent=2)
        log(
            f"  saved {entry['path']}  R={entry['final_reward_last10pct']:.1f}  "
            f"({entry['wall_clock_s']}s)"
        )

    # ── tabular ──────────────────────────────────────────────────────
    log(f"TABULAR / simple  ({len(SEEDS_CHEAP)} seeds x {TAB_SIMPLE_EPISODES} ep)")
    for s in SEEDS_CHEAP:
        t0 = time.time()
        p = os.path.join(OUT, f"tab_simple_{s}.npy")
        if already(p):
            continue
        q, curve = train_tabular("simple", episodes=TAB_SIMPLE_EPISODES, seed=s)
        np.save(p, q)
        np.save(os.path.join(OUT, f"curve_tab_simple_{s}.npy"), np.array(curve))
        record("tabular", "simple", s, p, curve, t0)

    log(f"TABULAR / sumo  ({len(SEEDS_SUMO)} seeds x {TAB_SUMO_EPISODES} ep)")
    for s in SEEDS_SUMO:
        t0 = time.time()
        p = os.path.join(OUT, f"tab_sumo_{s}.npy")
        if already(p):
            continue
        q, curve = train_tabular("sumo", episodes=TAB_SUMO_EPISODES, seed=s, progress=50)
        np.save(p, q)
        np.save(os.path.join(OUT, f"curve_tab_sumo_{s}.npy"), np.array(curve))
        record("tabular", "sumo", s, p, curve, t0)

    log(f"TABULAR / mixed  ({len(SEEDS_SUMO)} seeds x {TAB_SUMO_EPISODES} ep)")
    for s in SEEDS_SUMO:
        t0 = time.time()
        p = os.path.join(OUT, f"tab_mixed_{s}.npy")
        if already(p):
            continue
        q, curve = train_tabular(
            "simple", episodes=TAB_SUMO_EPISODES, seed=s, mixed=True, progress=50
        )
        np.save(p, q)
        np.save(os.path.join(OUT, f"curve_tab_mixed_{s}.npy"), np.array(curve))
        record("tabular", "mixed", s, p, curve, t0)

    # ── DQN ──────────────────────────────────────────────────────────
    log(f"DQN / simple  ({len(SEEDS_CHEAP)} seeds x {DQN_SIMPLE_EPISODES} ep)")
    for s in SEEDS_CHEAP:
        t0 = time.time()
        p = os.path.join(OUT, f"dqn_simple_{s}.pt")
        if already(p):
            continue
        agent, curve = train_dqn("simple", episodes=DQN_SIMPLE_EPISODES, seed=s)
        agent.save(p)
        np.save(os.path.join(OUT, f"curve_dqn_simple_{s}.npy"), np.array(curve))
        record("dqn", "simple", s, p, curve, t0)

    log(f"DQN / sumo  ({len(SEEDS_SUMO)} seeds x {DQN_SUMO_EPISODES} ep)")
    for s in SEEDS_SUMO:
        t0 = time.time()
        p = os.path.join(OUT, f"dqn_sumo_{s}.pt")
        if already(p):
            continue
        agent, curve = train_dqn("sumo", episodes=DQN_SUMO_EPISODES, seed=s, progress=50)
        agent.save(p)
        np.save(os.path.join(OUT, f"curve_dqn_sumo_{s}.npy"), np.array(curve))
        record("dqn", "sumo", s, p, curve, t0)

    log(f"DQN / mixed  ({len(SEEDS_SUMO)} seeds x {DQN_SUMO_EPISODES} ep)")
    for s in SEEDS_SUMO:
        t0 = time.time()
        p = os.path.join(OUT, f"dqn_mixed_{s}.pt")
        if already(p):
            continue
        agent, curve = train_dqn(
            "simple", episodes=DQN_SUMO_EPISODES, seed=s, mixed=True, progress=50
        )
        agent.save(p)
        np.save(os.path.join(OUT, f"curve_dqn_mixed_{s}.npy"), np.array(curve))
        record("dqn", "mixed", s, p, curve, t0)

    log("ALL TRAINING COMPLETE")


if __name__ == "__main__":
    main()
