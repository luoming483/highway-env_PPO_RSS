"""Continuous longitudinal response to a candidate cut-in, independent of the simulator."""
from dataclasses import dataclass
from math import isfinite

from .behavior import Following

HORIZON = 1.6


def sustained_deceleration(earlier: float, previous: float, recent: float) -> float:
    """Only the deceleration common to all three consecutive observations."""
    if not all(map(isfinite, (earlier, previous, recent))):
        raise ValueError("Expected three finite accelerations")
    return min(0., max(earlier, previous, recent))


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

    def command(self, state: Following, headway: float, history_accel: float, lead_accel=0.,
                *, shortfall_only=False, delay_accel=0.):
        """Minimize a strictly convex quadratic over a bounded acceleration after delay.

        Loss = (a - a_free)^2 + wv * (delta_v - d*a)^2 + wg * (spacing_error - k*a)^2.
        With shortfall_only, the last square applies only below the desired gap.
        Desired spacing is a soft behavioral preference, never a safety certificate.
        """
        d = HORIZON - self.delay
        k = .5*d*d + headway*d
        relative = state.lead_speed - state.speed
        # A pre-existing action can continue before the response begins.
        # Its speed change persists for d more seconds after the delay.
        dv = self._delay_change(state.speed, delay_accel)
        delta_v = relative + lead_accel*HORIZON - dv
        spacing = (state.gap + relative*HORIZON + .5*lead_accel*HORIZON**2
                   - 2. - headway*state.speed - (.5*self.delay + d + headway)*dv)
        free = self.bias + self.persistence*history_accel
        optimum = ((free + self.speed_weight*d*delta_v + self.gap_weight*k*spacing)
                   / (1 + self.speed_weight*d*d + self.gap_weight*k*k))
        if shortfall_only:
            # The two quadratic pieces meet with equal slope at k*a = spacing.
            # Extra room must not create an incentive to close the gap.
            no_gap = (free + self.speed_weight*d*delta_v)/(1 + self.speed_weight*d*d)
            optimum = min(no_gap, optimum)
        return self._bounded(state.speed+dv, optimum, d)

    @staticmethod
    def _bounded(speed, acceleration, duration):
        return min(2., max(-4., -speed/duration, acceleration))

    def _delay_change(self, speed, acceleration):
        if not isfinite(acceleration):
            raise ValueError("Invalid acceleration during reaction delay")
        if not acceleration or not self.delay:
            return 0.
        return max(-speed, self.delay*self._bounded(speed, acceleration, self.delay))

    def speed(self, state, belief, history_accel, lead_accel=0., *,
              shortfall_only=False, interaction_scale=1., delay_accel=0.):
        """Scale departure from the rear car's ongoing motion, preserving bounds."""
        if not 0 <= interaction_scale <= 1:
            raise ValueError("Interaction scale must lie in [0, 1]")
        response = sum(p*self.command(state, h, history_accel, lead_accel,
                                      shortfall_only=shortfall_only, delay_accel=delay_accel)
                       for h, p in belief.items())
        initial = state.speed + self._delay_change(state.speed, delay_accel)
        carry = self._bounded(initial, self.persistence*history_accel, HORIZON-self.delay)
        return initial + (HORIZON-self.delay)*(
            interaction_scale*response + (1-interaction_scale)*carry)


# US-101 causal training/development fit from tools.chapter2.causal_cutins.
# The Chapter 3 game uses its command as a preference, not an execution delay.
US101_RESPONSE = ResponseFit(
    bias=.20985628460442576, persistence=.3410954102326947,
    speed_weight=.666478588431901, gap_weight=.01752938106454331, delay=.8,
)
