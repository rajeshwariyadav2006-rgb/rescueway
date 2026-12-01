"""
Training entry points used by every study in the revised paper.

The important property here is symmetry: the same agent can be trained in
the simplified queueing environment, in SUMO, or in both alternately, via
one code path. The first draft could not make a like-for-like statement
about its train/evaluation domain gap because the tabular agent had only
ever been trained in the simplified environment and the DQN had only ever
been trained in SUMO; there was no configuration in which the same agent
had seen both. `train(..., env_kind="mixed")` is that configuration.
"""

import os
import random
import sys

import numpy as np

_BACKEND = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _BACKEND not in sys.path:
    sys.path.insert(0, _BACKEND)
_SUMO_DIR = os.path.join(_BACKEND, "sumo")
if _SUMO_DIR not in sys.path:
    sys.path.insert(0, _SUMO_DIR)

from rl.environment import TrafficEnv  # noqa: E402
from rl.state_encoder import N_ACTIONS, N_STATES  # noqa: E402
from rl.state_features import StateFeatureExtractor  # noqa: E402

ZONES = [1, 2, 3, 4]


class SimpleAdapter:
    """Simplified queueing environment, exposed as a ctx-producing env."""

    kind = "simple"

    def __init__(self, disable_delay_reward=False, patterns=None):
        self.disable_delay_reward = disable_delay_reward
        self.patterns = patterns
        self.env = None

    def reset(self, seed):
        random.seed(seed)
        np.random.seed(seed)
        self.env = TrafficEnv(
            disable_ambulance_delay_reward=self.disable_delay_reward,
            training_patterns=self.patterns,
        )
        state = self.env.reset()
        return state, self._ctx()

    def _ctx(self):
        e = self.env
        metrics = e.simulator.get_metrics()
        return {
            "queue_lengths": {z: metrics[z].queue_length for z in ZONES},
            "active_signal": e.active_signal,
            "emergency_active": e.ambulance_active,
            "ambulance_zone": e.ambulance_zone if e.ambulance_active else 0,
            "emergency_eta": e.ambulance_eta if e.ambulance_active else 0.0,
            "distance": 0.0,
        }

    def step(self, action):
        state, reward, done, _info = self.env.step(action)
        return state, self._ctx(), reward, done

    def close(self):
        pass


class SumoAdapter:
    """Microscopic SUMO/TraCI environment, exposed the same way."""

    kind = "sumo"

    def __init__(self, pattern="medium", duration=300, ambulance_prob=1.0):
        self.pattern = pattern
        self.duration = duration
        self.ambulance_prob = ambulance_prob
        self.env = None

    def reset(self, seed):
        from sumo_env import SumoTrafficEnv

        if self.env is not None:
            self.env.close()
        self.env = SumoTrafficEnv(
            pattern=self.pattern,
            duration=self.duration,
            ambulance_prob=self.ambulance_prob,
            use_discrete_encoder=True,
        )
        state = self.env.reset(seed=seed)
        return state, self._ctx()

    def _ctx(self):
        e = self.env
        try:
            queue_lengths = e.adapter.get_queue_lengths()
        except Exception:
            queue_lengths = {z: 0 for z in ZONES}
        return {
            "queue_lengths": queue_lengths,
            "active_signal": e.current_zone,
            "emergency_active": e.emergency_active,
            "ambulance_zone": e.ambulance_zone if e.emergency_active else 0,
            "emergency_eta": e.emergency_eta,
            "distance": e.ambulance_distance,
        }

    def step(self, action):
        state, reward, done = self.env.step(action)
        return state, self._ctx(), reward, done

    def close(self):
        if self.env is not None:
            self.env.close()


def make_adapter(env_kind, **kw):
    if env_kind == "simple":
        return SimpleAdapter(**kw)
    if env_kind == "sumo":
        return SumoAdapter(
            **{k: v for k, v in kw.items() if k in ("pattern", "duration", "ambulance_prob")}
        )
    raise ValueError(env_kind)


# ───────────────────────────── tabular ───────────────────────────────


def train_tabular(
    env_kind="simple",
    episodes=2000,
    seed=42,
    alpha=0.1,
    gamma=0.95,
    eps_start=1.0,
    eps_end=0.05,
    disable_delay_reward=False,
    patterns=None,
    pattern="medium",
    duration=300,
    mixed=False,
    progress=None,
):
    """
    Train a tabular Q-learning agent.

    mixed=True alternates episodes between the two environments (odd
    episodes in SUMO, even in the simplified simulator), which is the
    configuration used in Study 2 to test whether co-training removes the
    train/evaluation domain gap.
    """
    random.seed(seed)
    np.random.seed(seed)
    q = np.zeros((N_STATES, N_ACTIONS))

    simple = SimpleAdapter(disable_delay_reward=disable_delay_reward, patterns=patterns)
    sumo = (
        SumoAdapter(pattern=pattern, duration=duration) if (env_kind == "sumo" or mixed) else None
    )

    curve = []
    decay = (eps_start - eps_end) / max(1, episodes * 0.8)
    eps = eps_start

    for ep in range(episodes):
        if mixed:
            adapter = sumo if ep % 2 == 0 else simple
        else:
            adapter = sumo if env_kind == "sumo" else simple

        state, _ctx = adapter.reset(seed=seed * 100003 + ep)
        done = False
        total = 0.0
        while not done:
            if random.random() < eps:
                action = random.randint(0, N_ACTIONS - 1)
            else:
                action = int(np.argmax(q[int(state)]))
            nstate, _ctx, reward, done = adapter.step(action)
            s, ns = int(state), int(nstate)
            best_next = np.max(q[ns])
            target = reward + gamma * best_next * (1.0 - float(done))
            q[s, action] += alpha * (target - q[s, action])
            state = nstate
            total += reward
        curve.append(total)
        eps = max(eps_end, eps - decay)
        if progress and (ep + 1) % progress == 0:
            print(
                f"    ep {ep+1}/{episodes}  eps={eps:.2f}  "
                f"R(last50)={np.mean(curve[-50:]):.1f}",
                flush=True,
            )

    if sumo:
        sumo.close()
    return q, curve


# ─────────────────────────────── DQN ─────────────────────────────────


def train_dqn(
    env_kind="sumo",
    episodes=250,
    seed=42,
    dueling=False,
    per=False,
    alpha=5e-4,
    hidden_dim=128,
    target_update_freq=200,
    pattern="medium",
    duration=300,
    mixed=False,
    patterns=None,
    eps_start=1.0,
    eps_end=0.05,
    progress=None,
):
    """Train a Double DQN agent, optionally with Dueling and/or PER."""
    import torch

    from rl.dqn_agent import DQNAgent

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    agent = DQNAgent(
        alpha=alpha,
        epsilon=eps_start,
        hidden_dim=hidden_dim,
        target_update_freq=target_update_freq,
        dueling=dueling,
        prioritized_replay=per,
    )
    extractor = StateFeatureExtractor()

    simple = SimpleAdapter(patterns=patterns)
    sumo = (
        SumoAdapter(pattern=pattern, duration=duration) if (env_kind == "sumo" or mixed) else None
    )

    def feats(ctx):
        return extractor.extract(
            emergency_active=ctx["emergency_active"],
            ambulance_zone=ctx["ambulance_zone"],
            active_signal=ctx["active_signal"],
            queue_lengths=ctx["queue_lengths"],
            emergency_eta=ctx["emergency_eta"],
            distance=ctx["distance"],
        )

    curve = []
    decay = (eps_start - eps_end) / max(1, episodes * 0.8)
    agent.epsilon = eps_start

    for ep in range(episodes):
        if mixed:
            adapter = sumo if ep % 2 == 0 else simple
        else:
            adapter = sumo if env_kind == "sumo" else simple

        _s, ctx = adapter.reset(seed=seed * 100003 + ep)
        state = feats(ctx)
        done = False
        total = 0.0
        while not done:
            action = agent.choose(state)
            _ns, ctx, reward, done = adapter.step(action)
            next_state = feats(ctx)
            agent.update(state, action, reward, next_state, done)
            state = next_state
            total += reward
        curve.append(total)
        agent.epsilon = max(eps_end, agent.epsilon - decay)
        if progress and (ep + 1) % progress == 0:
            print(
                f"    ep {ep+1}/{episodes}  eps={agent.epsilon:.2f}  "
                f"R(last20)={np.mean(curve[-20:]):.1f}",
                flush=True,
            )

    if sumo:
        sumo.close()
    agent.epsilon = 0.0
    agent.inference_mode = True
    return agent, curve
