"""Opt-in research treatments. No controller authority or changes to the safety audit."""
from dataclasses import dataclass
import math

import numpy as np

from .calibrated import Calibrated
from .model import Motion, T, TTC, coast
from core.behavior import Belief


@dataclass(frozen=True)
class Refinement:
    command_scale: float = 1.
    evidence_floor: float = 0.
    uncertainty: float = 0.
    passing: bool = False

    def __post_init__(self):
        if not all(math.isfinite(x) for x in (self.command_scale,self.evidence_floor,self.uncertainty)):
            raise ValueError('Finite parameters required')
        if not 0 <= self.command_scale <= 1 or min(self.evidence_floor,self.uncertainty) < 0:
            raise ValueError('Invalid response scaling, speed floor or forecast uncertainty')
        if self.passing and not self.uncertainty:
            raise ValueError('Set the measurement multiplier for a passing vehicle')

    def leader(self, car):
        """Equivalent displacement error in the current-lane QP, not the physical track.

        Project independent measurement errors through constant-speed motion and
        the TTC inequality. Build up reserve over the next two planning ticks,
        so an instantaneous measurement does not impose an impossible jump.
        """
        nominal = coast(car)
        if not self.uncertainty:
            return nominal
        reserve = self.uncertainty*np.hypot(.5, .3*(T+TTC))*np.minimum(T/1.,1.)
        return Motion(nominal.x-reserve, nominal.v)

    def passed_vehicle(self, forecast):
        """QP displacement margin when a target-lane car will pass before entry."""
        if not self.passing:
            return forecast
        reserve = self.uncertainty*np.hypot(.5, .3*T)*np.minimum(T/.6,1.)
        return Motion(forecast.x-reserve, forecast.v)


def temper(prior, posterior, speeds, floor):
    """Power likelihood based on observed speed variation above a resolution floor."""
    if not floor:
        return posterior
    if len(speeds) < 2:
        return prior
    variance = float(np.var(speeds, ddof=1))
    if variance <= floor**2:
        return prior
    power = 1.-floor**2/variance
    mass = [a**(1.-power)*b**power for a,b in zip(prior.weights,posterior.weights)]
    return Belief(prior.headways, tuple(v/sum(mass) for v in mass))


class TemperedModel(Calibrated):
    def __init__(self, mode, calibration, floor):
        super().__init__(mode, calibration)
        self.floor = floor

    def observe(self, t, scene):
        old_shift = self.max_shift
        super().observe(t, scene)
        if self.method == 'continuous':
            self.belief = temper(self.prior, self.belief, [s.speed for _,s in self.history], self.floor)
            self.max_shift = max(old_shift, abs(self.belief.mean-self.prior.mean))
