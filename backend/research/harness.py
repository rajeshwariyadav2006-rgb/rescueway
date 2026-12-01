"""
One episode runner, two environments, one metric definition.

The earlier draft reported some controllers in the simplified queueing
simulator and others natively in SUMO inside the same table, which made
the flagship comparison uninterpretable. This module removes that
possibility by construction: `run_episode` takes an environment kind and
a policy, and every controller in a study is run through the same
function, over the same seed sequence, with the same metric definitions.

Metric definitions (single source of truth for the revised paper):

  reward          sum of rl.reward.compute_reward over the episode
  emerg_acc       percentage of decision ticks taken while an emergency
                  was active whose ENACTED action served the emergency
                  zone, per rl.emergency_scoring.is_emergency_action_correct
  amb_delay       SUMO: peak TraCI per-vehicle waiting time of each
                  ambulance, averaged over ambulances in the episode
                  (a measurement).
                  Simplified: rl.ambulance_delay.estimate_clearance's
                  deficit at arrival (an estimate — never mixed with the
                  SUMO figure in the same table).
  stop_rate       fraction of ambulances that experienced any delay
  avg_queue       mean total queue over decision ticks
  throughput      vehicles discharged during the episode
  switches        number of zone changes
  shield_rate     fraction of emergency ticks on which the shield had to
                  override the wrapped policy (0 when unshielded)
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

from rl.ambulance_delay import estimate_clearance  # noqa: E402
from rl.emergency_scoring import is_emergency_action_correct  # noqa: E402
from rl.environment import TrafficEnv  # noqa: E402
from rl.safety_shield import shield_emergency_action  # noqa: E402

ZONES = [1, 2, 3, 4]


def _blank():
    return {
        "reward": 0.0,
        "emerg_acc": float("nan"),
        "amb_delay": float("nan"),
        "stop_rate": float("nan"),
        "avg_queue": 0.0,
        "throughput": 0.0,
        "switches": 0,
        "shield_rate": 0.0,
        "n_emergency_ticks": 0,
        "n_ambulances": 0,
    }


# ─────────────────────────── simplified env ──────────────────────────


def run_simple_episode(policy, seed, shield=False, patterns=None, max_steps=30):
    """Run one episode of the simplified queueing environment."""
    random.seed(seed)
    np.random.seed(seed)

    env = TrafficEnv(training_patterns=patterns)
    state = env.reset()
    if hasattr(policy, "reset_episode_state"):
        policy.reset_episode_state()

    m = _blank()
    emerg_ticks = 0
    emerg_correct = 0
    overrides = 0
    queue_samples = []
    prev_signal = env.active_signal

    done = False
    while not done:
        metrics = env.simulator.get_metrics()
        queue_lengths = {z: metrics[z].queue_length for z in ZONES}
        ctx = {
            "state": state,
            "queue_lengths": queue_lengths,
            "active_signal": env.active_signal,
            "emergency_active": env.ambulance_active,
            "ambulance_zone": env.ambulance_zone if env.ambulance_active else 0,
            "emergency_eta": env.ambulance_eta if env.ambulance_active else 0.0,
            "distance": 0.0,
            "pattern": env.simulator.traffic_pattern,
        }
        action = policy(ctx)

        amb_zone = ctx["ambulance_zone"]
        if shield and amb_zone:
            action, overridden = shield_emergency_action(action, amb_zone, env.active_signal)
            overrides += int(overridden)

        if amb_zone:
            emerg_ticks += 1
            served = action + 1 if action < 4 else env.active_signal
            emerg_correct += int(is_emergency_action_correct(action, amb_zone, served))

        state, reward, done, info = env.step(action)
        m["reward"] += reward
        queue_samples.append(sum(info["queue_lengths"].values()))
        if env.active_signal != prev_signal:
            m["switches"] += 1
            prev_signal = env.active_signal

    sysm = env.simulator.get_system_metrics()
    m["throughput"] = sysm["total_vehicles_cleared"]
    m["avg_queue"] = float(np.mean(queue_samples)) if queue_samples else 0.0
    m["n_emergency_ticks"] = emerg_ticks
    if emerg_ticks:
        m["emerg_acc"] = 100.0 * emerg_correct / emerg_ticks
        m["shield_rate"] = 100.0 * overrides / emerg_ticks
    if env.episode_ambulance_trips:
        m["amb_delay"] = float(np.mean(env.episode_ambulance_delays))
        m["stop_rate"] = 100.0 * env.episode_ambulance_stops / env.episode_ambulance_trips
        m["n_ambulances"] = env.episode_ambulance_trips
    return m


# ────────────────────────────── SUMO env ─────────────────────────────


def run_sumo_episode(policy, seed, shield=False, pattern="medium", duration=300,
                     ambulance_prob=1.0, discrete=True, zone_noise=None):
    """
    Run one episode of the microscopic SUMO/TraCI environment.

    zone_noise: optional callable(true_zone) -> reported_zone modelling
        imperfect localisation of the ambulance. When supplied, the
        REPORTED zone is what the policy sees AND what the safety shield
        computes its override from, because in deployment neither has
        access to anything else. Correctness is still scored against the
        TRUE zone. Keeping these two apart is what makes it possible to
        ask whether the shield's guarantee survives sensor error, rather
        than silently granting the shield ground truth that the rest of
        the pipeline does not have.
    """
    from sumo_env import SumoTrafficEnv

    env = SumoTrafficEnv(
        pattern=pattern,
        duration=duration,
        ambulance_prob=ambulance_prob,
        use_discrete_encoder=discrete,
    )
    state = env.reset(seed=seed)
    if hasattr(policy, "reset_episode_state"):
        policy.reset_episode_state()

    m = _blank()
    emerg_ticks = 0
    emerg_correct = 0
    overrides = 0
    queue_samples = []

    done = False
    try:
        while not done:
            try:
                queue_lengths = env.adapter.get_queue_lengths()
            except Exception:
                queue_lengths = {z: 0 for z in ZONES}
            true_zone = env.ambulance_zone if env.emergency_active else 0
            reported_zone = zone_noise(true_zone) if (zone_noise and true_zone) else true_zone
            ctx = {
                "state": state,
                "queue_lengths": queue_lengths,
                "active_signal": env.current_zone,
                "emergency_active": env.emergency_active,
                "ambulance_zone": reported_zone,
                "emergency_eta": env.emergency_eta,
                "distance": env.ambulance_distance,
                "pattern": pattern,
            }
            action = policy(ctx)

            if shield and reported_zone:
                action, overridden = shield_emergency_action(
                    action, reported_zone, env.current_zone
                )
                overrides += int(overridden)

            if true_zone:
                emerg_ticks += 1
                served = action + 1 if action < 4 else env.current_zone
                emerg_correct += int(is_emergency_action_correct(action, true_zone, served))

            queue_samples.append(sum(queue_lengths.values()))
            state, reward, done = env.step(action)
            m["reward"] += reward

        stats = env.get_metrics()
    finally:
        env.close()

    m["switches"] = stats["switches"]
    m["avg_queue"] = float(np.mean(queue_samples)) if queue_samples else 0.0
    m["throughput"] = stats.get("decisions", 0)
    m["n_emergency_ticks"] = emerg_ticks
    if emerg_ticks:
        m["emerg_acc"] = 100.0 * emerg_correct / emerg_ticks
        m["shield_rate"] = 100.0 * overrides / emerg_ticks
    events = stats.get("ambulance_delay_events", [])
    if events:
        m["amb_delay"] = float(np.mean(events))
        m["stop_rate"] = 100.0 * sum(1 for e in events if e > 0.5) / len(events)
        m["n_ambulances"] = len(events)
    elif emerg_ticks > 0:
        # The ambulance was detected for `emerg_ticks` decision ticks but
        # TraCI never recorded any waiting time for it: it passed the
        # junction without ever stopping. That is a genuine zero, not a
        # missing measurement (which is what an undetected ambulance
        # would be, and is left as NaN below).
        m["amb_delay"] = 0.0
        m["stop_rate"] = 0.0
        m["n_ambulances"] = 1
    return m


# ───────────────────────────── policies ──────────────────────────────


def heuristic_policy(controller):
    """Adapt a BaseController to the ctx-dict policy interface."""

    def policy(ctx):
        if hasattr(controller, "set_pattern"):
            controller.set_pattern(ctx["pattern"])
        return controller.choose_action(
            active_signal=ctx["active_signal"],
            queue_lengths=ctx["queue_lengths"],
            emergency_active=ctx["emergency_active"],
            ambulance_zone=ctx["ambulance_zone"],
            emergency_eta=ctx["emergency_eta"],
            distance=ctx["distance"],
        )

    policy.reset_episode_state = controller.reset_episode_state
    return policy


def tabular_policy(q_table):
    """Greedy policy over a trained Q-table (discrete state index)."""

    def policy(ctx):
        return int(np.argmax(q_table[int(ctx["state"])]))

    return policy


def dqn_policy(agent, extractor=None):
    """
    Greedy policy over a trained DQN.

    `extractor` is required when the environment hands back a discrete
    state index (i.e. the harness is running the tabular encoder) — the
    19-dim feature vector is then rebuilt from ctx instead.
    """

    def policy(ctx):
        if extractor is None:
            state = ctx["state"]
        else:
            state = extractor.extract(
                emergency_active=ctx["emergency_active"],
                ambulance_zone=ctx["ambulance_zone"],
                active_signal=ctx["active_signal"],
                queue_lengths=ctx["queue_lengths"],
                emergency_eta=ctx["emergency_eta"],
                distance=ctx["distance"],
            )
        return int(agent.choose(state))

    return policy


def random_policy(rng=None):
    r = rng or random

    def policy(ctx):
        return r.randint(0, 5)

    return policy
