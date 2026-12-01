"""
Study 10 — GPS error, calibrated against published measurements, and
what it does to the safety guarantee.

Two things were wrong with the first draft's noise treatment. The noise
parameters were admitted to be uncalibrated ("none is calibrated against
measured real-world GNSS or sensor error distributions"), and the safety
shield's guarantee was stated unconditionally ("100% accuracy, 0.0 s
delay ... independent of the learned policy"). The second problem is the
more serious one, and the first is what hides it: the shield's guarantee
is conditional on being told the right zone. It is a guarantee about
control, not about perception. Under a mis-reported ambulance zone the
shield will confidently and deterministically serve the wrong approach.

Calibration. Rather than choose a misclassification probability, this
study derives it from published horizontal-error statistics for urban
GNSS and the geometry of the network. Three regimes are used, spanning
the range reported in the literature: a light-urban regime consistent
with the 1.2-1.6 m horizontal RMSE reported for modern receivers and
fusion methods in semi-occluded conditions; a dense-urban regime; and a
deep-urban-canyon regime consistent with the ~48 m horizontal RMS
reported for low-cost single-frequency receivers under significant
non-line-of-sight conditions, where pseudorange biases of tens to
hundreds of metres are documented. Zone misclassification probability is
then computed geometrically, as the probability that a Gaussian
horizontal error of the given scale displaces the reported position
across the boundary between adjacent approaches.

Scoring. The reported zone is what the policy and the shield see. The
TRUE zone is what correctness is scored against. That separation is the
whole point: it measures the system as a perception-plus-control
pipeline rather than crediting it with information it would not have.
"""

import json
import math
import os
import random
import sys
import time

import numpy as np

_BACKEND = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _BACKEND)
sys.path.insert(0, os.path.join(_BACKEND, "sumo"))

from controllers.max_pressure import MaxPressureController  # noqa: E402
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

EVAL_SEEDS = list(range(1000, 1030))
METRICS = ["reward", "emerg_acc", "amb_delay", "avg_queue"]
CANONICAL_SEED = 42

# Half-width of an approach corridor, metres: the lateral displacement
# that must be exceeded for a position fix to fall on a different
# approach of this four-way junction.
CORRIDOR_HALF_WIDTH_M = 8.0

# Published horizontal error scales (see module docstring).
REGIMES = {
    "light_urban": 1.6,
    "dense_urban": 8.0,
    "deep_urban_canyon": 47.9,
}


def misclassification_probability(sigma_m, half_width_m=CORRIDOR_HALF_WIDTH_M):
    """
    P(|lateral error| > corridor half-width) for a zero-mean Gaussian
    horizontal error of scale sigma. This is the probability the fix
    lands outside the true approach corridor at all; a fix that does so
    is assumed to be attributed to one of the three other approaches.
    """
    z = half_width_m / sigma_m
    return float(math.erfc(z / math.sqrt(2.0)))


def zone_noise_model(p_misclass, rng):
    """
    Build the callable the harness uses to turn a true ambulance zone
    into a reported one. Misclassification is adjacency-weighted, as in
    the original noise model: a physically adjacent approach is more
    likely to be reported than the opposite one.
    """
    adjacency = {1: [2, 4, 3], 2: [1, 3, 4], 3: [2, 4, 1], 4: [1, 3, 2]}
    weights = [0.4, 0.4, 0.2]

    def report(true_zone):
        if true_zone and rng.random() < p_misclass:
            return rng.choices(adjacency[true_zone], weights=weights, k=1)[0]
        return true_zone

    return report


def main():
    t0 = time.time()
    from rl.dqn_agent import DQNAgent

    ext = StateFeatureExtractor()
    q = np.load(os.path.join(ART, f"tab_sumo_{CANONICAL_SEED}.npy"))
    agent = DQNAgent(inference_mode=True)
    agent.load(os.path.join(ART, f"dqn_sumo_{CANONICAL_SEED}.pt"))

    configs = [
        ("DQN + Shield", dqn_policy(agent, ext), True),
        ("DQN (raw)", dqn_policy(agent, ext), False),
        ("Q-Learning + Shield", tabular_policy(q), True),
        ("Max-Pressure", heuristic_policy(MaxPressureController()), False),
    ]

    p_by_regime = {r: misclassification_probability(s) for r, s in REGIMES.items()}
    p_by_regime["clean"] = 0.0
    print(json.dumps(p_by_regime, indent=2), flush=True)

    raw = {}
    for regime in ["clean"] + list(REGIMES):
        p = p_by_regime[regime]
        for label, policy, shield in configs:
            rng = random.Random(20260810)
            noise = zone_noise_model(p, rng) if p > 0 else None
            rows = [
                run_sumo_episode(policy, seed=s, shield=shield, zone_noise=noise)
                for s in EVAL_SEEDS
            ]
            key = f"{regime}|{label}"
            raw[key] = {m: [r[m] for r in rows] for m in METRICS}
            print(
                f"[{time.strftime('%H:%M:%S')}] {key:38s} "
                f"acc={np.nanmean(raw[key]['emerg_acc']):5.1f} "
                f"delay={np.nanmean(raw[key]['amb_delay']):6.2f}",
                flush=True,
            )

    # Exploratory sweep across regimes: Benjamini-Hochberg, per the
    # project's own convention that FWER control is too conservative for
    # a many-condition exploratory sweep.
    comps = []
    for regime in REGIMES:
        for label, _, _ in configs:
            c = compare(
                f"clean|{label}",
                raw[f"clean|{label}"]["emerg_acc"],
                f"{regime}|{label}",
                raw[f"{regime}|{label}"]["emerg_acc"],
                "emerg_acc",
            )
            if c:
                comps.append(c)

    out = {
        "study": "calibrated_gps_noise",
        "corridor_half_width_m": CORRIDOR_HALF_WIDTH_M,
        "horizontal_error_sigma_m": REGIMES,
        "derived_misclassification_probability": p_by_regime,
        "eval_seeds": EVAL_SEEDS,
        "summary": {k: {m: summarise(v[m]) for m in METRICS} for k, v in raw.items()},
        "raw": raw,
        "degradation_family_bh": family(comps, method="bh"),
        "wall_clock_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(RES, "study10_noise.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("wrote study10_noise.json", flush=True)


if __name__ == "__main__":
    main()
