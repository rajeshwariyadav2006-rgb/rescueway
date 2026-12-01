"""
Study 9 — is the composite benchmark score's ranking an artefact of its
own weights?

The first draft assigned seven hand-chosen weights (0.30 ambulance delay,
0.21 emergency accuracy, and so on) with no justification, and checked
ranking stability only under a +/-50% perturbation of each weight. That
check is much weaker than it looks: perturbing weights one at a time
around a fixed point explores a tiny neighbourhood of the simplex.

This study replaces it with a global one. Ten thousand weight vectors are
drawn from a flat Dirichlet distribution over the seven metrics -- i.e.
every possible convex weighting is equally likely, including ones that
disagree completely with the authors' preferences -- and the controller
ranking is recomputed for each. What gets reported is the probability
that each controller comes first, and the probability that the ranking
matches the one the hand-chosen weights produce. A conclusion that
survives an arbitrary weighting is a conclusion about the controllers; a
conclusion that only survives the authors' own weighting is a conclusion
about the authors.
"""
import json
import os
import sys
import time
from collections import Counter

import numpy as np

_BACKEND = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _BACKEND)

RES = os.path.join(_BACKEND, "research", "results")

# metric -> (hand-chosen weight, higher_is_better)
HAND_WEIGHTS = {
    "amb_delay": (0.30, False),
    "emerg_acc": (0.21, True),
    "reward": (0.14, True),
    "avg_queue": (0.11, False),
    "stop_rate": (0.11, False),
    "switches": (0.07, False),
}
N_DRAWS = 10000


def normalise(values, higher_is_better):
    v = np.array(values, dtype=float)
    lo, hi = np.nanmin(v), np.nanmax(v)
    if not np.isfinite(lo) or hi - lo < 1e-12:
        return np.zeros_like(v)
    scaled = (v - lo) / (hi - lo)
    return scaled if higher_is_better else 1.0 - scaled


def main():
    t0 = time.time()
    with open(os.path.join(RES, "study1_flagship.json")) as f:
        flagship = json.load(f)

    oracle = set(flagship["oracle_controllers"])
    labels = [c for c in flagship["summary"] if c not in oracle]
    metrics = list(HAND_WEIGHTS)

    # Per-metric normalised score matrix (controllers x metrics).
    M = np.zeros((len(labels), len(metrics)))
    for j, m in enumerate(metrics):
        raw = [flagship["summary"][c][m]["mean"] for c in labels]
        M[:, j] = normalise(raw, HAND_WEIGHTS[m][1])

    hand_w = np.array([HAND_WEIGHTS[m][0] for m in metrics])
    hand_w = hand_w / hand_w.sum()
    hand_scores = M @ hand_w
    hand_ranking = [labels[i] for i in np.argsort(-hand_scores)]

    rng = np.random.default_rng(0)
    W = rng.dirichlet(np.ones(len(metrics)), size=N_DRAWS)
    scores = M @ W.T                       # controllers x draws
    winners = np.argmax(scores, axis=0)
    win_counts = Counter(labels[i] for i in winners)

    top1_stability = win_counts[hand_ranking[0]] / N_DRAWS
    same_full_ranking = 0
    order_hand = np.argsort(-hand_scores)
    for d in range(N_DRAWS):
        if np.array_equal(np.argsort(-scores[:, d]), order_hand):
            same_full_ranking += 1

    out = {
        "study": "composite_weight_robustness",
        "n_weight_draws": N_DRAWS,
        "metrics": metrics,
        "hand_chosen_weights": {m: HAND_WEIGHTS[m][0] for m in metrics},
        "ranking_under_hand_weights": hand_ranking,
        "composite_scores_hand_weights": {
            labels[i]: float(hand_scores[i]) for i in np.argsort(-hand_scores)
        },
        "p_first_place": {c: win_counts.get(c, 0) / N_DRAWS for c in labels},
        "p_top1_matches_hand_weights": top1_stability,
        "p_full_ranking_matches_hand_weights": same_full_ranking / N_DRAWS,
        "wall_clock_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(RES, "study9_composite.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
