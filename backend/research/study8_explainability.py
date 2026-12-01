"""
Study 8 — is the explainability layer faithful?

The first draft computed gradient saliency and permutation importance,
displayed them live on the operator dashboard, and then conceded that "no
formal human-interpretability or attribution-faithfulness evaluation was
performed". An attribution that has never been checked for faithfulness
is a plausible-looking number next to a safety-relevant decision, which
is worse than no number at all.

Faithfulness here is measured with the standard deletion test: rank the
features by attributed importance, then progressively neutralise them
(replace with the batch mean) from most to least important, and watch how
fast the chosen action's Q-value falls. A faithful attribution makes it
fall faster than removing features in random order; an unfaithful one is
indistinguishable from random. The summary statistic is the normalised
area between the two deletion curves, plus a rank correlation between the
attribution ranking and the true single-feature ablation effect, which is
the ground truth this can be checked against for a 19-feature model
because all 19 single-feature ablations are cheap to enumerate exactly.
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

from rl.state_features import StateFeatureExtractor  # noqa: E402

ART = os.path.join(_BACKEND, "research", "artifacts")
RES = os.path.join(_BACKEND, "research", "results")
os.makedirs(RES, exist_ok=True)

CANONICAL_SEED = 42
N_EPISODES = 40
N_RANDOM_ORDERS = 20


def collect_states(n_episodes=N_EPISODES):
    from research.harness import run_simple_episode, tabular_policy

    q_table = np.load(os.path.join(ART, f"tab_simple_{CANONICAL_SEED}.npy"))
    base = tabular_policy(q_table)
    ext = StateFeatureExtractor()
    out = []

    def rec(ctx):
        out.append(
            ext.extract(
                emergency_active=ctx["emergency_active"],
                ambulance_zone=ctx["ambulance_zone"],
                active_signal=ctx["active_signal"],
                queue_lengths=ctx["queue_lengths"],
                emergency_eta=ctx["emergency_eta"],
                distance=ctx["distance"],
            )
        )
        return base(ctx)

    for s in range(4000, 4000 + n_episodes):
        run_simple_episode(rec, seed=s)
    return np.array(out, dtype=np.float32)


def main():
    t0 = time.time()
    import torch

    from rl.dqn_agent import DQNAgent

    agent = DQNAgent(inference_mode=True)
    agent.load(os.path.join(ART, f"dqn_simple_{CANONICAL_SEED}.pt"))
    net = agent.online_net
    net.eval()

    X = collect_states()
    baseline_vec = X.mean(axis=0)
    n_feat = X.shape[1]
    print(f"{X.shape[0]} states, {n_feat} features", flush=True)

    xt = torch.from_numpy(X).requires_grad_(True)
    q = net(xt)
    chosen = q.argmax(dim=1)
    chosen_q = q.gather(1, chosen.unsqueeze(1)).squeeze(1)
    chosen_q.sum().backward()
    saliency = xt.grad.abs().detach().numpy()
    saliency = saliency / np.clip(saliency.sum(axis=1, keepdims=True), 1e-9, None)

    with torch.no_grad():
        base_q = chosen_q.detach().numpy()
    chosen_np = chosen.numpy()

    def q_of_chosen(mat):
        with torch.no_grad():
            vals = net(torch.from_numpy(mat.astype(np.float32))).numpy()
        return vals[np.arange(len(mat)), chosen_np]

    # Ground truth: exact single-feature ablation effect, per feature.
    true_effect = np.zeros(n_feat)
    for j in range(n_feat):
        pert = X.copy()
        pert[:, j] = baseline_vec[j]
        true_effect[j] = float(np.mean(np.abs(base_q - q_of_chosen(pert))))

    mean_saliency = saliency.mean(axis=0)
    rho, rho_p = sps.spearmanr(mean_saliency, true_effect)

    # Deletion curves: saliency order vs random orders.
    def deletion_curve(order_matrix):
        pert = X.copy()
        curve = [float(np.mean(base_q))]
        for k in range(n_feat):
            rows = np.arange(len(X))
            pert[rows, order_matrix[:, k]] = baseline_vec[order_matrix[:, k]]
            curve.append(float(np.mean(q_of_chosen(pert))))
        return np.array(curve)

    sal_order = np.argsort(-saliency, axis=1)
    sal_curve = deletion_curve(sal_order)

    rng = np.random.default_rng(0)
    rand_curves = []
    for _ in range(N_RANDOM_ORDERS):
        order = np.argsort(rng.random((len(X), n_feat)), axis=1)
        rand_curves.append(deletion_curve(order))
    rand_curve = np.mean(rand_curves, axis=0)

    span = max(abs(sal_curve[0] - sal_curve[-1]), 1e-9)
    abpc = float(np.mean(rand_curve - sal_curve) / span)

    out = {
        "study": "explainability_faithfulness",
        "n_states": int(X.shape[0]),
        "n_features": int(n_feat),
        "spearman_saliency_vs_true_ablation": float(rho),
        "spearman_p": float(rho_p),
        "deletion_curve_saliency_order": sal_curve.tolist(),
        "deletion_curve_random_order_mean": rand_curve.tolist(),
        "normalised_area_between_curves": abpc,
        "top5_features_by_saliency": [
            StateFeatureExtractor().get_feature_names()[i] for i in np.argsort(-mean_saliency)[:5]
        ],
        "top5_features_by_true_ablation": [
            StateFeatureExtractor().get_feature_names()[i] for i in np.argsort(-true_effect)[:5]
        ],
        "wall_clock_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(RES, "study8_explainability.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(
        json.dumps({k: v for k, v in out.items() if not k.startswith("deletion_curve")}, indent=2),
        flush=True,
    )


if __name__ == "__main__":
    main()
