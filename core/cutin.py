"""Continuous longitudinal response to a candidate cut-in, independent of the simulator."""
from dataclasses import dataclass
from math import isfinite

from .behavior import Following

HORIZON = 1.6


@dataclass(frozen=True)
class ResponseFit:
    bias: float
    persistence: float
    speed_weight: float
    gap_weight: float
    delay: float

    def __post_init__(self):
        if (not all(isfinite(x) for x in (self.bias, self.persistence, self.speed_weight,
                                         self.gap_weight, self.delay))
                or min(self.speed_weight, self.gap_weight, self.delay) < 0
                or not 0 <= self.persistence <= 1 or self.delay >= HORIZON):
            raise ValueError("Invalid response fit")

    def command(self, state: Following, headway: float, history_accel: float, lead_accel=0.):
        """Minimize a strictly convex quadratic over a bounded acceleration after delay.

        Loss = (a - a_free)^2 + wv * (delta_v - d*a)^2 + wg * (spacing_error - k*a)^2.
        Desired spacing is a soft behavioral preference, never a safety certificate.
        """
        d = HORIZON - self.delay
        k = .5*d*d + headway*d
        relative = state.lead_speed - state.speed
        delta_v = relative + lead_accel*HORIZON
        spacing = (state.gap + relative*HORIZON + .5*lead_accel*HORIZON**2
                   - 2. - headway*state.speed)
        free = self.bias + self.persistence*history_accel
        optimum = ((free + self.speed_weight*d*delta_v + self.gap_weight*k*spacing)
                   / (1 + self.speed_weight*d*d + self.gap_weight*k*k))
        return min(2., max(-4., -state.speed/d, optimum))

    def speed(self, state, belief, history_accel, lead_accel=0.):
        return state.speed + (HORIZON-self.delay)*sum(
            p*self.command(state, h, history_accel, lead_accel) for h, p in belief.items())
