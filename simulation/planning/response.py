"""Deterministic candidate-conditioned follower and a matched-cost GA reference."""
from functools import lru_cache
from typing import NamedTuple

import numpy as np

from .model import DT, GAP, T, TARGET, TTC, Motion, coast


class Response(NamedTuple):
    path: Motion
    acceleration: np.ndarray
    cost: float


def grid(a, slope):
    return np.array(np.meshgrid(a, slope)).reshape(2, -1).T


COARSE = grid(np.linspace(-4., 2., 17), np.linspace(-.8, .8, 11))
LOCAL = grid(np.linspace(-.375, .375, 7), np.linspace(-.16, .16, 7))


@lru_cache(maxsize=len(T))
def _basis(onset):
    age = T[:-1] - T[onset]
    active = age >= 0
    # Response lasts at most four seconds, then the car coasts.
    basis = np.stack((np.ones_like(age), age)) * (active & (age < 4.))
    dv = np.column_stack((np.zeros(2), np.cumsum(basis*DT, axis=1)))
    dx = np.column_stack((np.zeros(2), np.cumsum(dv[:, :-1]*DT + .5*basis*DT**2, axis=1)))
    return basis, dv, dx


def follower(car, ego, box, *, rng=None, headway=1.3, onset_s=None, command=None):
    occupied = box.active(TARGET)
    # An adjacent vehicle already ahead cannot be asked to yield as the follower.
    if car.s >= ego.x[0] or not occupied.any():
        return Response(coast(car), np.zeros(len(T)-1), 0.)
    # No response before the lateral motion becomes observable.
    visible = np.flatnonzero((np.abs(box.y - box.y[0]) > .02) | occupied)
    onset = visible[0] if onset_s is None else int(np.clip(np.ceil(onset_s/DT), 0, len(T)-1))
    if onset == len(T)-1 or car.s + car.v*T[onset] >= ego.x[onset]:
        return Response(coast(car), np.zeros(len(T)-1), 0.)
    basis, dv, dx = _basis(onset)
    indices = np.flatnonzero(occupied)
    # Evaluate only feasible actions and only the overlapping slice. Keep the
    # physical bounds and penalties identical for GA and grid refinement.
    region = slice(indices[0], indices[-1]+1) if indices[-1]-indices[0]+1 == len(indices) else indices
    pos, speed, extent = ego.x[region], ego.v[region], box.dx[region]
    free = car.s + car.v*T
    endpoints = basis[:, [onset, np.flatnonzero(basis[0])[-1]]]

    def evaluate(z):
        ends = z @ endpoints
        use = np.all((ends >= -4.) & (ends <= 2.), axis=1)
        actions = z[use]
        a = actions @ basis
        change = actions @ dv
        v = change[:, region] + car.v
        delta = free[region] + actions @ dx[:, region] - pos
        ahead = delta >= 0
        gap = np.abs(delta) - extent
        closing = np.where(ahead, speed-v, v-speed)
        risk = np.maximum(0., (np.maximum(GAP, TTC*closing) - gap).max(axis=1))
        preference = np.maximum(0., headway*v - gap)
        loss = (20*risk**2 + 1000*ahead.any(axis=1)
                + .01*np.mean(preference**2, axis=1)
                + np.mean(a*a, axis=1) + .2*actions[:, 1]**2
                + .04*np.mean(change**2, axis=1))
        if command is not None:
            loss += .35*(actions[:, 0]-command)**2
        loss[((change < -car.v) | (change > 35.-car.v)).any(axis=1)] = np.inf
        result = np.full(len(z), np.inf)
        result[use] = loss
        return result

    def best(pop):
        costs = evaluate(pop)
        i = costs.argmin()
        z = pop[i]
        return z, Response(Motion(free+z@dx, car.v+z@dv), z@basis, float(costs[i]))

    if rng is not None:
        # Same fitness and physical bounds. Only the numerical search differs.
        pop = rng.uniform([-4, -.8], [2, .8], size=(24, 2))
        pop[0] = 0
        for _ in range(20):
            scores = evaluate(pop)
            ids = rng.integers(0, len(pop), size=(44, 3))
            parents = pop[ids[np.arange(44), np.argmin(scores[ids], axis=1)]]
            mix = rng.random((22, 1))
            children = mix*parents[:22] + (1-mix)*parents[22:]
            children += rng.normal(0, [.3, .08], children.shape)*(rng.random(children.shape) < .3)
            pop = np.vstack((pop[scores.argsort()[:2]], np.clip(children, [-4, -.8], [2, .8])))
        return best(pop)[1]
    z, result = best(np.vstack(([0., 0.], COARSE)))
    for scale in (1., 1/3):
        refined = np.clip(z + scale*LOCAL, [-4, -.8], [2, .8])
        z, result = best(np.vstack((z, refined)))
    return result
