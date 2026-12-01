"""
External, literature-specified baselines.

The first draft of this paper was criticised for having no external
baseline: every controller it compared against was written by this
project, so absolute numbers could not be calibrated against anything in
the wider traffic-signal literature. These two controllers are
independent re-implementations of published, fully-specified methods,
implemented from their published rule sets rather than tuned against this
project's reward function.

  * SOTL — Self-Organising Traffic Lights (Cools, Gershenson & D'Hooghe,
    "Self-organizing traffic lights: A realistic simulation", 2013). The
    published rule is: integrate a demand counter kappa over the vehicles
    waiting on the red approaches; when kappa exceeds a threshold theta,
    and the current green has been held for at least a minimum green
    phi_min, switch to the approach that accumulated the demand. Two
    published constraints modulate this: do not interrupt a platoon that
    is currently discharging (omega vehicles still close to the stop
    line), and always switch if the current green approach is empty.

  * Webster fixed-time (Webster, "Traffic Signal Settings", Road Research
    Technical Paper No. 39, 1958). Cycle length is computed from the
    published formula C = (1.5 L + 5) / (1 - Y), with L the total lost
    time per cycle and Y the sum of critical flow ratios, and green time
    is apportioned to each approach in proportion to its flow ratio. This
    is a genuinely fixed-time plan derived from the measured demand of
    the environment it runs in, not a naive equal-split round robin, and
    is the standard non-adaptive reference in the signal-control
    literature.

Neither controller is ambulance-aware, exactly as published. That is the
point: they are the "what does a traffic engineer already have" reference
that a learned emergency-preemption policy must beat on its own terms.
"""
from controllers.base import BaseController

ZONES = [1, 2, 3, 4]


class SOTLController(BaseController):
    """Self-Organising Traffic Lights (Cools et al., 2013)."""

    def __init__(self, theta=45.0, phi_min=2, omega=3, mu=3):
        super().__init__(name="SOTL")
        self.theta = theta          # demand-integral switching threshold
        self.phi_min = phi_min      # minimum green, in decision steps
        self.omega = omega          # platoon-protection window (vehicles)
        self.mu = mu                # max platoon size protected
        self.kappa = {z: 0.0 for z in ZONES}
        self.steps_on_current = 0

    def reset_episode_state(self):
        self.kappa = {z: 0.0 for z in ZONES}
        self.steps_on_current = 0

    def choose_action(
        self,
        active_signal,
        queue_lengths,
        emergency_active,
        ambulance_zone,
        emergency_eta=0.0,
        distance=0.0,
    ):
        self.steps_on_current += 1

        # Integrate demand on every red approach (published kappa update).
        for z in ZONES:
            if z != active_signal:
                self.kappa[z] += queue_lengths.get(z, 0)
        self.kappa[active_signal] = 0.0

        served_queue = queue_lengths.get(active_signal, 0)

        # Published constraint 1: hold at least the minimum green.
        if self.steps_on_current < self.phi_min:
            return 4

        # Published constraint 2: protect a discharging platoon — do not
        # cut off a green that still has a small, actively clearing group.
        if 0 < served_queue <= self.omega and self.steps_on_current <= self.mu:
            return 4

        # Published constraint 3: an empty green is always abandoned.
        if served_queue == 0:
            candidate = max(ZONES, key=lambda z: self.kappa[z])
            if self.kappa[candidate] > 0:
                self.steps_on_current = 0
                self.kappa[candidate] = 0.0
                return candidate - 1
            return 5

        # Main rule: switch once integrated demand passes theta.
        candidate = max(ZONES, key=lambda z: self.kappa[z])
        if self.kappa[candidate] >= self.theta:
            self.steps_on_current = 0
            self.kappa[candidate] = 0.0
            return candidate - 1

        return 4


class WebsterController(BaseController):
    """
    Webster (1958) fixed-time plan.

    Green splits are computed once from the design demand of the scenario
    the controller is operating in, then executed open-loop: the
    controller never looks at queues or emergencies, which is precisely
    the published behaviour of a fixed-time plan.

    UNITS. Webster's formula is expressed in seconds, but a controller
    step in this project is one decision, and a decision holds green for
    GREEN_STEP_SECONDS. An earlier version of this class computed the
    plan in seconds and then used the result directly as a number of
    decision steps, inflating every phase by a factor of five and
    producing a fixed-time baseline so bad it was not a fair reference
    for anything. Green times are now computed in seconds and converted
    explicitly. Demand is likewise specified per environment: the two
    environments differ in arrival rate by more than an order of
    magnitude, so a single hard-coded flow table would misdesign the plan
    for one of them.
    """

    #  Saturation flow of one approach (veh/s) and the seconds of green
    #  one decision step buys. Both are properties of the environment,
    #  not of Webster's method: SUMO discharges a real queue at roughly
    #  the standard 1800 veh/h single-lane design value and holds each
    #  green for five seconds, whereas the simplified simulator clears a
    #  fixed VEHICLE_CLEARANCE_RATE of 5 vehicles per one-second step.
    SATURATION = {"sumo": 0.5, "simple": 5.0}
    GREEN_STEP = {"sumo": 5.0, "simple": 1.0}
    LOST_TIME_PER_PHASE = 3.0    # yellow + all-red, seconds

    #  Design demand in veh/s per approach. The simplified environment's
    #  rates come from traffic/simulator.py; the SUMO rates come from
    #  sumo/generate_routes.py's per-second spawn probabilities.
    DEMAND = {
        "simple": {
            "low": {1: 0.5, 2: 0.5, 3: 0.5, 4: 0.5},
            "medium": {1: 1.0, 2: 1.0, 3: 1.0, 4: 1.0},
            "high": {1: 1.5, 2: 1.5, 3: 1.5, 4: 1.5},
            "rush_hour": {1: 2.0, 2: 1.8, 3: 1.6, 4: 1.4},
        },
        "sumo": {
            "low": {1: 0.05, 2: 0.05, 3: 0.05, 4: 0.05},
            "medium": {1: 0.10, 2: 0.10, 3: 0.10, 4: 0.10},
            "high": {1: 0.15, 2: 0.15, 3: 0.15, 4: 0.15},
            "rush_hour": {1: 0.20, 2: 0.18, 3: 0.16, 4: 0.14},
        },
    }

    def __init__(self, env_kind="sumo", pattern="medium"):
        super().__init__(name="Webster")
        self.env_kind = env_kind if env_kind in self.DEMAND else "sumo"
        self.pattern = pattern
        self.plan = self._compute_plan(pattern)
        self.phase_idx = 0
        self.steps_in_phase = 0

    def _compute_plan(self, pattern):
        table = self.DEMAND[self.env_kind]
        flows = table.get(pattern, table["medium"])
        saturation = self.SATURATION[self.env_kind]
        step_s = self.GREEN_STEP[self.env_kind]
        y = {z: flows[z] / saturation for z in ZONES}
        Y = min(sum(y.values()), 0.90)   # Webster's C diverges as Y -> 1
        L = self.LOST_TIME_PER_PHASE * len(ZONES)
        cycle = (1.5 * L + 5.0) / (1.0 - Y)
        effective_green = max(cycle - L, len(ZONES) * step_s)
        total_y = sum(y.values())
        greens_s = {z: effective_green * y[z] / total_y for z in ZONES}
        # Seconds -> decision steps, at least one step per approach.
        return {z: max(1, int(round(greens_s[z] / step_s))) for z in ZONES}

    def set_pattern(self, pattern):
        if pattern != self.pattern:
            self.pattern = pattern
            self.plan = self._compute_plan(pattern)

    def reset_episode_state(self):
        self.phase_idx = 0
        self.steps_in_phase = 0

    def choose_action(
        self,
        active_signal,
        queue_lengths,
        emergency_active,
        ambulance_zone,
        emergency_eta=0.0,
        distance=0.0,
    ):
        zone = ZONES[self.phase_idx]
        self.steps_in_phase += 1
        if self.steps_in_phase >= self.plan[zone]:
            self.steps_in_phase = 0
            self.phase_idx = (self.phase_idx + 1) % len(ZONES)
            return ZONES[self.phase_idx] - 1
        if zone != active_signal:
            return zone - 1
        return 4
