"""Operating regimes. In-distribution (ID) regimes are used for training; out-of-distribution
(OOD) regimes are held out for evaluation only (distribution-shift tests)."""
from __future__ import annotations

import copy

from opsagent.sim.fulfillment import Event, FulfillmentEnv, ScenarioConfig
from opsagent.utils import derive_seed

ID_REGIMES = ("normal", "peak", "carrier_disruption", "labor_shortage")
OOD_REGIMES = ("pack_outage", "peak_plus_outage")


def _cpts(horizon: int) -> tuple[int, ...]:
    """Three CPTs spread across the shift (at least one hour apart, last at end of shift)."""
    if horizon <= 4:
        return tuple(sorted({min(horizon, 3), horizon}))
    a = max(3, round(horizon * 0.4))
    b = max(a + 1, round(horizon * 0.7))
    return tuple(sorted({a, min(b, horizon - 1), horizon}))


def make_scenario(regime: str, horizon: int = 10) -> ScenarioConfig:
    cpts = _cpts(horizon)
    sc = ScenarioConfig(name=regime, horizon=horizon, cpt_hours=cpts)
    mid = max(1, horizon // 3)
    if regime == "normal":
        pass
    elif regime == "peak":
        sc.out_rate *= 1.35
        sc.demand_profile = tuple(1.0 + 0.15 * (i % 3 == 1) for i in range(horizon))
    elif regime == "carrier_disruption":
        # the second CPT is pulled one hour earlier; announced one hour ahead
        target = 1 if len(cpts) > 2 else 0
        sc.events = [Event(kind="cpt_shift", hour=mid, announce_hour=max(0, mid - 1), target=target, value=-1,
                           message=f"Carrier notice: CPT {6 + cpts[target]:02d}:00 pulled 1h earlier "
                                   f"(effective {6 + mid:02d}:00)")]
    elif regime == "labor_shortage":
        sc.absenteeism = 0.22
    elif regime == "pack_outage":
        sc.events = [Event(kind="rate_outage", hour=mid, announce_hour=mid, target="pack", value=0.5,
                           message=f"Equipment alert: 2 of 4 pack lines down from {6 + mid:02d}:00 (pack rate x0.5)")]
    elif regime == "peak_plus_outage":
        sc.out_rate *= 1.35
        sc.events = [Event(kind="rate_outage", hour=mid, announce_hour=mid, target="pack", value=0.5,
                           message=f"Equipment alert: 2 of 4 pack lines down from {6 + mid:02d}:00 (pack rate x0.5)"),
                     Event(kind="cpt_shift", hour=mid + 1, announce_hour=mid, target=len(cpts) - 1, value=-1,
                           message=f"Carrier notice: final CPT pulled 1h earlier (effective {6 + mid + 1:02d}:00)")]
    else:
        raise ValueError(f"unknown regime {regime!r}")
    return sc


def make_env(regime: str, seed: int, horizon: int = 10) -> FulfillmentEnv:
    return FulfillmentEnv(make_scenario(regime, horizon), seed=seed)


def regime_seed(regime: str, base_seed: int, i: int) -> int:
    """Deterministic, regime-specific episode seed: a hash of ``(base_seed, regime, i)``.

    Historically this was ``base_seed * 1_000_003 + h(regime) * 7919 + i``, which aliases
    across (base_seed, regime, i) triples (different stages / iterations could replay the
    exact same episodes). Disjointness across stages is obtained by passing a stage-specific
    ``base_seed`` (see ``opsagent.utils.stage_seed``).
    """
    return derive_seed("regime", str(regime), int(base_seed), int(i))


def clone_scenario(sc: ScenarioConfig) -> ScenarioConfig:
    return copy.deepcopy(sc)
