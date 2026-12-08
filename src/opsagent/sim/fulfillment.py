"""Stylized discrete-time fulfillment-center (FC) labor-allocation simulator.

Each step is one operating hour. The decision maker allocates the available
headcount across five processes:

    inbound :  receive -> stow
    outbound:  pick -> pack -> ship   (units must ship before their carrier pull time, CPT)

Design choices that matter for the learning problem
---------------------------------------------------
* Start-of-hour availability: a stage only processes units that were in its queue at
  the start of the hour, so an order needs >= 3 hours to traverse pick->pack->ship.
  Labor decisions therefore have delayed consequences (credit assignment).
* Deadline coupling: outbound units are bucketed by CPT; at each CPT all units of that
  bucket that have not shipped are *missed* (heavily penalised) and leave the system.
* Switching cost: workers newly assigned to a process lose ``switch_loss`` of their
  productivity for that hour, and every move incurs a small explicit penalty.
* Partial observability: the default observation only shows queue totals. CPT-level
  backlog, demand forecasts, current process rates and operational alerts (CPT
  changes, equipment outages) must be obtained through tools.
* Event timing: an event with ``hour == t`` is applied when hour ``t`` *starts* (in ``__init__`` for
  t=0, otherwise at the end of the previous ``step``), i.e. BEFORE the hour-t observation, before the
  hour-t arrivals are bucketed, and before any tool / heuristic reads the state. ``current_rates()``,
  ``cpt_status()``, ``active_alerts()``, ``deadline_greedy_plan`` and the dynamics executed by ``step()``
  therefore always agree about hour t. (Historically events were applied inside ``step()`` *after* the
  observation, so at the event hour every tool reported the pre-event world.)
* Common random numbers (CRN): the random stream is consumed in an action-independent
  order, so cloned environments that receive different actions see identical demand,
  absenteeism and productivity noise. This makes paired policy comparisons and
  rollout-based action-value estimates low-variance.

This is a research simulator, not a model of any real facility.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any

import numpy as np

PROCESSES: tuple[str, ...] = ("receive", "stow", "pick", "pack", "ship")
INBOUND: tuple[str, ...] = ("receive", "stow")
OUTBOUND: tuple[str, ...] = ("pick", "pack", "ship")

NOMINAL_RATES: dict[str, float] = {  # units per worker-hour
    "receive": 120.0,
    "stow": 90.0,
    "pick": 100.0,
    "pack": 80.0,
    "ship": 200.0,
}


@dataclass
class Event:
    """A scheduled operational disruption.

    kind:
      * ``cpt_shift``   – CPT index ``target`` moves by ``value`` hours (negative = earlier)
      * ``rate_outage`` – process ``target`` productivity multiplied by ``value``
    The event takes effect at ``hour`` and is announced (visible via ``get_alerts``)
    from ``announce_hour``.
    """

    kind: str
    hour: int
    announce_hour: int
    target: Any
    value: float
    message: str = ""


@dataclass
class ScenarioConfig:
    name: str = "normal"
    horizon: int = 10
    headcount: int = 40
    out_rate: float = 900.0  # mean outbound units arriving per hour
    in_rate: float = 1000.0  # mean inbound units arriving per hour
    absenteeism: float = 0.05
    cpt_hours: tuple[int, ...] = (4, 7, 10)  # CPT k = end of hour cpt_hours[k]-1
    order_lead: int = 3  # earliest CPT an arriving order may target is >= t + order_lead
    next_cpt_share: float = 0.6  # share of an hour's orders on the earliest eligible CPT
    productivity_sigma: float = 0.08
    switch_loss: float = 0.25
    w_ship: float = 1.0
    w_miss: float = 3.0
    w_inbound: float = 0.05  # per unit-hour of inbound backlog
    w_move: float = 5.0  # per worker moved between processes
    events: list[Event] = field(default_factory=list)
    demand_profile: tuple[float, ...] = ()  # optional per-hour multipliers
    # What the env executes when handed an invalid allocation: "zero" (stop-work, fail closed, default) or
    # "keep_previous" (LEGACY: silently re-use the previous allocation, which lets an invalid output earn a
    # normal reward -> reward hacking). See opsagent.sim.actions.fail_closed_allocation.
    invalid_policy: str = "zero"


@dataclass
class StepResult:
    reward: float
    shipped: int
    missed: int
    inbound_backlog: int
    moved: int
    done: bool
    info: dict


class FulfillmentEnv:
    """Hour-by-hour FC labor-allocation environment with CRN-friendly randomness."""

    def __init__(self, scenario: ScenarioConfig, seed: int):
        self.sc = copy.deepcopy(scenario)
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.t = 0
        self.cpts = list(self.sc.cpt_hours)
        self.rate_mult = {p: 1.0 for p in PROCESSES}
        self.receive_q = 0
        self.stow_q = 0
        n_c = len(self.cpts)
        self.pick_q = [0] * n_c
        self.pack_q = [0] * n_c
        self.ship_q = [0] * n_c
        self.prev_alloc = self.default_allocation()
        self.cum = {"shipped": 0, "missed": 0, "moved": 0, "inbound_unit_hours": 0, "reward": 0.0,
                    "arrived_out": 0, "stowed": 0}
        self.history: list[dict] = []
        self._events_applied_for = -1
        self.headcount = self._draw_headcount()
        self._apply_events()  # events effective at hour 0 are part of the t=0 world
        self._arrive()  # initial arrivals are visible at t=0

    # ------------------------------------------------------------------ helpers
    def default_allocation(self) -> dict[str, int]:
        """Static split proportional to nominal workload (used as initial staffing)."""
        need = {
            "receive": self.sc.in_rate / NOMINAL_RATES["receive"],
            "stow": self.sc.in_rate / NOMINAL_RATES["stow"],
            "pick": self.sc.out_rate / NOMINAL_RATES["pick"],
            "pack": self.sc.out_rate / NOMINAL_RATES["pack"],
            "ship": self.sc.out_rate / NOMINAL_RATES["ship"],
        }
        from opsagent.sim.actions import largest_remainder

        return largest_remainder(need, self.sc.headcount)

    def _profile(self, t: int) -> float:
        prof = self.sc.demand_profile
        if prof and t < len(prof):
            return float(prof[t])
        return 1.0

    def _draw_headcount(self) -> int:
        absent = self.rng.binomial(self.sc.headcount, self.sc.absenteeism)
        return int(self.sc.headcount - absent)

    def _apply_events(self) -> None:
        """Apply events effective at the start of hour ``t`` (idempotent; consumes no randomness)."""
        if self._events_applied_for >= self.t:
            return
        self._events_applied_for = self.t
        for ev in self.sc.events:
            if ev.hour == self.t:
                if ev.kind == "cpt_shift":
                    k = int(ev.target)
                    if 0 <= k < len(self.cpts):
                        new = max(self.t + 1, self.cpts[k] + int(ev.value))
                        self.cpts[k] = new
                elif ev.kind == "rate_outage":
                    self.rate_mult[str(ev.target)] = float(ev.value)

    def _arrive(self) -> None:
        """Draw arrivals for the current hour (always consumes the same RNG calls)."""
        mult = self._profile(self.t)
        n_out = int(self.rng.poisson(self.sc.out_rate * mult))
        n_in = int(self.rng.poisson(self.sc.in_rate * mult))
        u = self.rng.random()  # reserved draw: keeps stream action-independent
        del u
        eligible = [k for k, h in enumerate(self.cpts) if h >= self.t + self.sc.order_lead]
        if eligible:
            first = eligible[0]
            n_first = int(round(n_out * (self.sc.next_cpt_share if len(eligible) > 1 else 1.0)))
            self.pick_q[first] += n_first
            if len(eligible) > 1:
                self.pick_q[eligible[1]] += n_out - n_first
            self.cum["arrived_out"] += n_out
        self.receive_q += n_in

    @property
    def done(self) -> bool:
        return self.t >= self.sc.horizon

    def clone(self) -> FulfillmentEnv:
        return copy.deepcopy(self)

    def reseed(self, seed: int) -> None:
        """Replace the future random stream (used for CRN rollouts from a cloned state)."""
        self.rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------ observation
    def observe(self) -> dict:
        """Default (partial) observation shown to the agent every hour."""
        return {
            "hour": self.t,
            "clock": f"{6 + self.t:02d}:00",
            "hours_remaining": self.sc.horizon - self.t,
            "headcount_available": self.headcount,
            "previous_allocation": dict(self.prev_alloc),
            "queues": {
                "receive": self.receive_q,
                "stow": self.stow_q,
                "pick": int(sum(self.pick_q)),
                "pack": int(sum(self.pack_q)),
                "ship": int(sum(self.ship_q)),
            },
            "shift_to_date": {"shipped": self.cum["shipped"], "missed": self.cum["missed"]},
        }

    def cpt_status(self) -> list[dict]:
        out = []
        for k, h in enumerate(self.cpts):
            if h <= self.t:
                continue
            out.append({
                "cpt": f"{6 + h:02d}:00",
                "hours_left": h - self.t,
                "pick": self.pick_q[k],
                "pack": self.pack_q[k],
                "ship": self.ship_q[k],
            })
        return out

    def current_rates(self) -> dict[str, float]:
        return {p: round(NOMINAL_RATES[p] * self.rate_mult[p], 1) for p in PROCESSES}

    def forecast(self, hours: int = 3) -> list[dict]:
        """Expected (not realised) arrivals for the next ``hours`` hours."""
        out = []
        for dt in range(1, max(1, hours) + 1):
            tt = self.t + dt
            if tt >= self.sc.horizon:
                break
            m = self._profile(tt)
            out.append({"clock": f"{6 + tt:02d}:00", "outbound": round(self.sc.out_rate * m),
                        "inbound": round(self.sc.in_rate * m)})
        return out

    def active_alerts(self) -> list[str]:
        msgs = []
        for ev in self.sc.events:
            if ev.announce_hour <= self.t:
                if ev.message:
                    msgs.append(ev.message)
                elif ev.kind == "cpt_shift":
                    msgs.append(f"CPT #{ev.target} moves {int(ev.value):+d}h effective {6 + ev.hour:02d}:00")
                else:
                    msgs.append(f"{ev.target} productivity x{ev.value} from {6 + ev.hour:02d}:00")
        return msgs

    def project_one_hour(self, alloc: dict[str, int]) -> dict:
        """Deterministic expected one-hour projection for a candidate allocation (what-if tool)."""
        sim = self.clone()
        sim.sc.productivity_sigma = 0.0
        res = sim.step(alloc, _projection=True)
        return {
            "expected_shipped": res.shipped,
            "expected_missed": res.missed,
            "queues_after": sim.observe()["queues"],
            "workers_moved": res.moved,
        }

    # ------------------------------------------------------------------ dynamics
    def effective_workers(self, alloc: dict[str, int]) -> dict[str, float]:
        eff = {}
        for p in PROCESSES:
            joined = max(0, alloc[p] - self.prev_alloc.get(p, 0))
            eff[p] = alloc[p] - self.sc.switch_loss * joined
        return eff

    def step(self, alloc: dict[str, int], _projection: bool = False) -> StepResult:
        if self.done:
            raise RuntimeError("episode finished")
        from opsagent.sim.actions import fail_closed_allocation, validate_allocation

        alloc, ok, _ = validate_allocation(alloc, self.headcount,
                                           fallback=fail_closed_allocation(self, self.sc.invalid_policy))
        # NOTE: events for hour t were already applied when the hour started (see class docstring).
        noise = self.rng.lognormal(0.0, self.sc.productivity_sigma, size=len(PROCESSES))
        if self.sc.productivity_sigma == 0.0:
            noise = np.ones(len(PROCESSES))
        eff = self.effective_workers(alloc)
        cap = {p: max(0.0, eff[p] * NOMINAL_RATES[p] * self.rate_mult[p] * noise[i])
               for i, p in enumerate(PROCESSES)}
        moved = int(sum(max(0, alloc[p] - self.prev_alloc.get(p, 0)) for p in PROCESSES))

        # -------- outbound (start-of-hour availability, earliest CPT first)
        order = sorted(range(len(self.cpts)), key=lambda k: self.cpts[k])

        def drain(queue: list[int], capacity: float) -> list[int]:
            done = [0] * len(queue)
            c = int(capacity)
            for k in order:
                take = min(queue[k], c)
                done[k] = take
                c -= take
                if c <= 0:
                    break
            return done

        shipped_k = drain(self.ship_q, cap["ship"])
        packed_k = drain(self.pack_q, cap["pack"])
        picked_k = drain(self.pick_q, cap["pick"])
        shipped = 0
        for k in range(len(self.cpts)):
            self.ship_q[k] -= shipped_k[k]
            self.pack_q[k] -= packed_k[k]
            self.pick_q[k] -= picked_k[k]
            self.ship_q[k] += packed_k[k]
            self.pack_q[k] += picked_k[k]
            shipped += shipped_k[k]

        # -------- inbound
        stowed = min(self.stow_q, int(cap["stow"]))
        received = min(self.receive_q, int(cap["receive"]))
        self.stow_q += received - stowed
        self.receive_q -= received

        # -------- CPT cut-offs at end of hour t (time t+1)
        missed = 0
        for k, h in enumerate(self.cpts):
            if h == self.t + 1:
                m = self.pick_q[k] + self.pack_q[k] + self.ship_q[k]
                missed += m
                self.pick_q[k] = self.pack_q[k] = self.ship_q[k] = 0

        inbound_backlog = self.receive_q + self.stow_q
        reward = (self.sc.w_ship * shipped - self.sc.w_miss * missed
                  - self.sc.w_inbound * inbound_backlog - self.sc.w_move * moved)
        self.cum["shipped"] += shipped
        self.cum["missed"] += missed
        self.cum["moved"] += moved
        self.cum["inbound_unit_hours"] += inbound_backlog
        self.cum["reward"] += reward
        self.cum["stowed"] += stowed
        info = {"hour": self.t, "allocation": dict(alloc), "valid": ok, "capacity": {p: round(c, 1) for p, c in cap.items()},
                "shipped": shipped, "missed": missed, "inbound_backlog": inbound_backlog, "moved": moved,
                "reward": reward}
        if not _projection:
            self.history.append(info)
        self.prev_alloc = dict(alloc)
        self.t += 1
        if not self.done:
            self.headcount = self._draw_headcount()
            self._apply_events()  # hour-t events are visible from the start of hour t (before arrivals)
            self._arrive()
        else:  # keep RNG consumption identical across clones
            self._draw_headcount()
        return StepResult(reward=float(reward), shipped=shipped, missed=missed,
                          inbound_backlog=inbound_backlog, moved=moved, done=self.done, info=info)

    # ------------------------------------------------------------------ features
    MAX_CPT_SLOTS = 4
    MAX_EVENT_SLOTS = 4

    def state_features(self) -> np.ndarray:
        """Fixed-length numeric state for OPE / offline RL; contains everything the dynamics depend on.

        Markov for the simulator within one regime (arrival rates / absenteeism are regime constants):
        hour, headcount, inbound queues, rate multipliers, previous allocation, demand profile (now and
        next hour), ALL CPT buckets (hours left + pick/pack/ship queues + active flag, ordered by pull
        time, zero-padded to ``MAX_CPT_SLOTS``) and every scheduled event (announced / effective flags,
        time to effect, kind, magnitude, target; zero-padded to ``MAX_EVENT_SLOTS``). The historical
        feature vector only showed the two nearest CPT buckets and no event information, so the
        carrier-disruption announcement and the third bucket were invisible to FQE / FQI.
        """
        H = max(1, self.sc.headcount)
        hz = float(self.sc.horizon)
        scale = self.sc.out_rate + 1.0
        feats = [self.t / hz, self.headcount / H, self.receive_q / scale, self.stow_q / scale]
        if len(self.cpts) > self.MAX_CPT_SLOTS or len(self.sc.events) > self.MAX_EVENT_SLOTS:
            raise ValueError("scenario has more CPTs / events than the state-feature slots")
        order = sorted(range(len(self.cpts)), key=lambda k: self.cpts[k])
        for j in range(self.MAX_CPT_SLOTS):
            k = order[j] if j < len(order) else None
            if k is not None and self.cpts[k] > self.t:
                feats += [(self.cpts[k] - self.t) / hz, self.pick_q[k] / scale, self.pack_q[k] / scale,
                          self.ship_q[k] / scale, 1.0]
            else:
                feats += [0.0, 0.0, 0.0, 0.0, 0.0]
        for j in range(self.MAX_EVENT_SLOTS):
            if j < len(self.sc.events):
                ev = self.sc.events[j]
                is_cpt = ev.kind == "cpt_shift"
                target = (int(ev.target) / max(1, len(self.cpts))) if is_cpt else (PROCESSES.index(str(ev.target))
                                                                                    / len(PROCESSES))
                feats += [float(ev.announce_hour <= self.t), float(ev.hour <= self.t),
                          max(0, ev.hour - self.t) / hz, float(is_cpt), float(ev.value), target]
            else:
                feats += [0.0] * 6
        feats += [self._profile(self.t), self._profile(self.t + 1)]
        feats += [self.rate_mult[p] for p in PROCESSES]
        feats += [self.prev_alloc[p] / H for p in PROCESSES]
        return np.asarray(feats, dtype=np.float64)

    def plan_features(self, alloc: dict[str, int]) -> np.ndarray:
        """Action features: staffing shares + capacity-to-urgent-workload ratios."""
        H = max(1, self.headcount)
        shares = [alloc[p] / H for p in PROCESSES]
        eff = self.effective_workers(alloc)
        urgent = [k for k in range(len(self.cpts)) if self.cpts[k] > self.t]
        urgent = sorted(urgent, key=lambda k: self.cpts[k])[:1]
        ratios = []
        for p, q in (("pick", self.pick_q), ("pack", self.pack_q), ("ship", self.ship_q)):
            work = sum(q[k] for k in urgent) + 1.0
            ratios.append(min(3.0, eff[p] * NOMINAL_RATES[p] * self.rate_mult[p] / work))
        inb = self.receive_q + self.stow_q + 1.0
        ratios.append(min(3.0, (eff["receive"] * NOMINAL_RATES["receive"] + eff["stow"] * NOMINAL_RATES["stow"]) / inb))
        moved = sum(max(0, alloc[p] - self.prev_alloc.get(p, 0)) for p in PROCESSES) / H
        return np.asarray(shares + ratios + [moved], dtype=np.float64)
