"""Shared continuous-headway cases. Defaults reproduce the original 600 cases."""
from math import sin

import numpy as np

from core.behavior import Following, idm


def synthetic(count=600, seed=2620, *, linear=False):
    """Same initial conditions, lead motion and noise for both following laws."""
    if linear:
        from simulation.planning.model import Car, LENGTH
        from simulation.planning.robustness import linear_following
    rng = np.random.default_rng(seed)
    for _ in range(count):
        h, free = rng.uniform(.65, 2.25), rng.uniform(28., 34.)
        v, gap, phase = rng.uniform(19, 26), rng.uniform(20, 46), rng.uniform(0, 6)
        history = []
        for i in range(192):
            lead = 23.+2.*sin(phase+.04*min(i, 160))
            s = Following(v, lead, gap)
            if i == 160:
                current = s
            if i < 160 and i%10 == 0:
                start = s
            if linear:
                a = linear_following(Car(0., v), Car(gap+LENGTH, lead), h, free)
            else:
                a = idm(s, h, free)
            gap += (lead-v)*.05-.5*a*.05**2
            v += a*.05
            if i < 160 and i%10 == 9:
                history.append((start, (v-start.speed)/.5, rng.normal()))
        yield h, current, v, history
