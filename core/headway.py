"""Shared Chapter 2/3 inference from completed half-second following intervals.

No vehicle labels, future states, or simulator parameters enter the estimator.
The frozen three-point and earlier thesis configurations remain separate.
"""
from collections import deque
from dataclasses import dataclass
from math import sqrt, isfinite
from typing import Iterable

from .behavior import Belief, Following, desired_gap, group_headways, idm, infer

INTERVAL = .5
WINDOW = 10
DOMAIN = (.65, 2.25)
Observation = tuple[Following, float]


def cruising_speed(state: Following, headway: float, *, reference: float = 30.,
                   limit: float = 35., braking: float = 2.) -> float:
    """IDM speed closest to the reference compatible with near-steady motion."""
    if state.speed == 0:
        return reference
    a = idm(state, headway, reference, braking=braking)
    target = max(-.18, min(.18, a))
    ratio = (state.speed/reference)**4 + (a-target)/1.5
    return state.speed / max((state.speed/limit)**4, ratio)**.25


def cruise_fraction(state: Following) -> float:
    """Continuously limit the cruise correction at lower speeds and in close following.

    The two terms are dimensionless terms of IDM. Even the longest hypothesis
    must have enough room for the full correction. No scene identifier is used.
    """
    desired = desired_gap(state, DOMAIN[1])
    deficit = max(0., .5-(state.speed/30.)**4) + max(0., (desired/state.gap)**2-1.)
    return max(0., 1.-deficit/.25)


@dataclass(frozen=True)
class HeadwayModel:
    prior: Belief
    speed: float | tuple[float, ...]
    sigma: float
    correct_speed: bool = True
    use_variation: bool = True
    braking: tuple[float, ...] | None = None
    variation_weight: float = 1.
    cruise_reference: float = 30.
    cruise_limit: float = 35.

    def __post_init__(self):
        if len(self.speeds) != len(self.prior.headways) or len(self.brakes) != len(self.prior.headways):
            raise ValueError("Expected one speed and braking coefficient per hypothesis")
        if not all(isfinite(x) and x > 0 for x in (*self.speeds, *self.brakes, self.sigma,
                                                  self.variation_weight, self.cruise_reference, self.cruise_limit)):
            raise ValueError("Expected finite positive likelihood coefficients")
        if self.cruise_limit < self.cruise_reference:
            raise ValueError("Cruise limit below reference")

    @property
    def speeds(self) -> tuple[float, ...]:
        return self.speed if isinstance(self.speed, tuple) else (self.speed,)*len(self.prior.headways)

    @property
    def brakes(self) -> tuple[float, ...]:
        return self.braking if self.braking is not None else (2.,)*len(self.prior.headways)

    def free_speeds(self, state: Following) -> tuple[float, ...]:
        # Interpolate the free-driving term of IDM, which is proportional to 1/v0^4.
        weight = cruise_fraction(state) if self.correct_speed else 0.
        if weight == 0:
            return self.speeds
        result = []
        for h, speed, b in zip(self.prior.headways, self.speeds, self.brakes, strict=True):
            cruise = cruising_speed(state, h, reference=self.cruise_reference,
                                    limit=self.cruise_limit, braking=b)
            result.append(((1-weight)/speed**4 + weight/cruise**4)**(-.25))
        return tuple(result)

    def error_scale(self, observations: tuple[Observation, ...]) -> float:
        if not self.use_variation:
            return self.sigma
        if len(observations) < 2:
            # No acceleration difference yet. Use the fixed control's error scale.
            return 1.15
        changes = sum((b[1]-a[1])**2 for a,b in zip(observations, observations[1:]))
        return sqrt(self.sigma**2 + self.variation_weight*changes/(len(observations)-1))

    def estimate(self, history: Iterable[Observation]) -> Belief:
        window = tuple(deque(history, maxlen=WINDOW))
        if not window:
            return self.prior
        # The last start state still belongs to the original leader at a cut-in.
        return infer(window, self.prior, self.error_scale(window),
                     free_speeds=self.free_speeds(window[-1][0]), braking=self.braking)

    def classes(self, history: Iterable[Observation]) -> Belief:
        return group_headways(self.estimate(history))


# The six points are inference hypotheses, not the three response representatives.
SHARED = HeadwayModel(
    Belief((.70, .90, 1.10, 1.45, 1.85, 2.05), (.15, .15, .175, .175, .175, .175)),
    speed=40., sigma=.35,
)

# Only the prior and likelihood parameters change. Neither the physical driver nor the
# conditional trajectory rollout receives these fitted coefficients.
RECALIBRATED_MODEL = HeadwayModel(
    prior=Belief(SHARED.prior.headways, tuple(w/47 for w in (4, 3, 7, 11, 11, 11))),
    speed=(30., 32., 40., 40., 30., 30.),
    braking=(1.5, 5., 6., 2., 2., 2.5),
    sigma=.10, variation_weight=1.7, cruise_reference=29.5, cruise_limit=32.,
)

# Frozen before evaluating the joint Chapter 2–5 study. These coefficients
# describe the observation model only. They never control simulated vehicles.
THESIS_MODEL = HeadwayModel(
    prior=Belief(SHARED.prior.headways, tuple(w/71 for w in (4, 2, 5, 18, 19, 23))),
    speed=(28., 32., 42., 42., 28., 26.),
    braking=(1.5, 6., 6., 1.5, 1., 2.),
    sigma=.05, variation_weight=1.8, cruise_reference=30., cruise_limit=32.,
)
