"""Finite Bayesian filter for effective IDM desired time headway (SI units)."""
from bisect import bisect_left
from dataclasses import dataclass
from math import exp, isclose, isfinite, log, sqrt
from typing import Iterable


@dataclass(frozen=True)
class Following:
    speed: float
    lead_speed: float
    gap: float

    def __post_init__(self):
        if (not all(map(isfinite, (self.speed, self.lead_speed, self.gap)))
                or min(self.speed, self.lead_speed) < 0 or self.gap <= 0):
            raise ValueError("Expected nonnegative speeds and positive net gap")


def desired_gap(state: Following, headway: float, *, braking: float = 2.) -> float:
    if not isfinite(braking) or braking <= 0:
        raise ValueError("Expected a finite positive IDM braking coefficient")
    v = state.speed
    return 2 + max(0., v * headway + v * (v - state.lead_speed) / (2 * sqrt(1.5 * braking)))


def idm(state: Following, headway: float, free_speed: float = 30., *, braking: float = 2.) -> float:
    """Behavioral acceleration, independent of the planner's RSS constraints."""
    desired = desired_gap(state, headway, braking=braking)
    return max(-5., 1.5 * (1 - (state.speed / free_speed) ** 4 - (desired / state.gap) ** 2))


@dataclass(frozen=True)
class Belief:
    headways: tuple[float, ...] = (0.7, 1.3, 2.)
    weights: tuple[float, ...] = (1/3, 1/3, 1/3)

    def __post_init__(self):
        if (len(self.headways) != len(self.weights) or not self.weights
                or any(not isfinite(x) or x <= 0 for x in self.headways)
                or any(not isfinite(p) or p < 0 for p in self.weights)
                or not isclose(sum(self.weights), 1.)):
            raise ValueError("Invalid headway distribution")

    @property
    def mean(self):
        return sum(h * p for h, p in self.items())

    @property
    def std(self):
        return sqrt(sum(p * (h - self.mean)**2 for h, p in self.items()))

    def items(self):
        return zip(self.headways, self.weights)


def headway_boundaries(centers: tuple[float, ...]) -> tuple[float, ...]:
    """Midpoints between ordered representatives of the reporting classes."""
    if (not centers or any(not isfinite(t) or t <= 0 for t in centers)
            or any(a >= b for a, b in zip(centers, centers[1:]))):
        raise ValueError("Expected strictly increasing positive headways")
    return tuple((a+b)/2 for a, b in zip(centers, centers[1:]))


def group_headways(belief: Belief, centers: tuple[float, ...] = Belief().headways) -> Belief:
    """Sum all probability mass in each class before any coverage selection.

    An exact midpoint belongs to the shorter class. This preserves class
    probabilities, not the original distribution's mean or conditional speeds.
    """
    edges = headway_boundaries(centers)
    weights = [0.] * len(centers)
    for headway, probability in belief.items():
        weights[bisect_left(edges, headway)] += probability
    return Belief(centers, tuple(weights))


def infer(history: Iterable[tuple[Following, float]], prior: Belief = Belief(),
          sigma: float = 1.5, *, free_speeds: tuple[float, ...] | None = None,
          braking: tuple[float, ...] | None = None) -> Belief:
    """Each pair contains a past state and its subsequently observed mean acceleration."""
    if not isfinite(sigma) or sigma <= 0:
        raise ValueError("Invalid acceleration noise")
    if free_speeds is None:
        free_speeds = (30.,)*len(prior.headways)
    if len(free_speeds) != len(prior.headways) or any(
            v <= 0 or not isfinite(v) for v in free_speeds):
        raise ValueError("One positive free speed per hypothesis required")
    if braking is None:
        braking = (2.,)*len(prior.headways)
    if len(braking) != len(prior.headways) or any(
            b <= 0 or not isfinite(b) for b in braking):
        raise ValueError("One positive IDM braking coefficient per hypothesis required")
    scores = [log(p) if p else -float("inf") for p in prior.weights]
    for state, observed in history:
        if not isfinite(observed):
            raise ValueError("Invalid observation")
        for i, h in enumerate(prior.headways):
            expected = idm(state, h, free_speeds[i], braking=braking[i])
            scores[i] -= 0.5 * ((observed - expected) / sigma)**2
    top = max(scores)
    # Numerical underflow must not silently remove a hypothesis from hard checks.
    masses = [max(1e-300, exp(s - top)) if p else 0. for s, p in zip(scores, prior.weights)]
    return Belief(prior.headways, tuple(m / sum(masses) for m in masses))


def credible_belief(belief: Belief, coverage: float = .85) -> Belief:
    """Smallest descending-mass prefix. Stable ties follow the input grid."""
    if not 0 < coverage <= 1:
        raise ValueError("Coverage must be in (0, 1]")
    selected = []
    total = 0.
    for h, p in sorted(belief.items(), key=lambda pair: -pair[1]):
        if p == 0:
            break
        selected.append((h, p))
        total += p
        if coverage < 1 and total >= coverage:
            break
    return Belief(tuple(h for h, _ in selected), tuple(p/total for _, p in selected))
