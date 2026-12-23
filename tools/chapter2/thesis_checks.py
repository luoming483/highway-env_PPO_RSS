"""Paired Chapter 2 checks only. No fitting or changes to the online filter."""
from dataclasses import replace

import numpy as np
import pandas as pd

from adapters.ngsim import FT
from core.behavior import Belief, Following, idm
from core.dynamics import propagate
from tools.chapter2 import headway_grid as grid
from tools.chapter2.confidence import CALIBRATED
from tools.chapter2.fetch_us101 import acquire
from tools.chapter2.validate_confidence import settings, diagnostics

OUT = grid.ROOT / "runs/chapter2_thesis"


def variants(configs):
    """Replace one parameter block, matching old/new points by within-class rank."""
    old = configs["six"].prior
    new = CALIBRATED.prior
    return dict(
        calibrated=CALIBRATED,
        old_grid=replace(CALIBRATED, prior=Belief(old.headways, new.weights)),
        old_prior=replace(CALIBRATED, prior=Belief(new.headways, old.weights)),
        old_sigma=replace(CALIBRATED, sigma=.75),
        common_speed=replace(CALIBRATED, free_speeds=None),
        cap34=replace(CALIBRATED, free_speeds=tuple(min(v, 34.) for v in CALIBRATED.free_speeds)),
        six=configs["six"], original=configs["original"],
    )


def paired_study(configs):
    results = []
    for law in ("idm", "linear"):
        # A new seed. All lengths use trailing subsets of exactly the same noisy observations.
        truth, full = grid.sample_data(4000, 121904, linear=law == "linear", duration=8)
        for seconds in (1, 2, 3, 5, 8):
            histories = [w[-2*seconds:] for w in full]
            for name, cfg in configs.items():
                if seconds != 5 and name != "calibrated":
                    continue
                # Explicit 8 s comparison outside the 5 s online window.
                weights = grid.posterior(histories, **cfg.arguments())
                scored = grid.classification(truth, weights, cfg.prior)
                results.append(dict(law=law, model=name, seconds=seconds, **diagnostics(scored)))
    pd.DataFrame(results).to_csv(OUT/"paired.csv", index=False)


def path(state, h):
    """Original follow rollout, recording position and speed at each step."""
    x, v, u = 0., state.speed, state.lead_speed
    trace = []
    for k in range(8):
        gap = max(.01, state.gap + u*k*.2 - x)
        a = idm(Following(v, u, gap), h)
        x, v = propagate(x, v, a, .2, 40.)
        trace.append((x, v))
    return trace


def observed_path(rows):
    # Offline position labels only. The same last smoothed position anchors all methods.
    source = list(acquire().values())[-1]
    raw = pd.read_csv(source, usecols=["Vehicle_ID", "Frame_ID", "Local_Y"])
    positions = raw.set_index(["Vehicle_ID", "Frame_ID"]).Local_Y
    if not positions.index.is_unique:
        raise ValueError("Nonunique vehicle-frame key")
    points = np.column_stack([
        positions.reindex(pd.MultiIndex.from_arrays([rows.vehicle, rows.frame+offset])).to_numpy()
        for offset in range(0, 17, 2)])
    if not np.isfinite(points).all():
        raise ValueError("Incomplete position labels")
    return (points[:, 1:]-points[:, :1])*FT


def stable_check(configs):
    rows, states, histories = grid.load_windows("test")
    targets = observed_path(rows)
    initial = np.array([s.speed for s in states])
    time = np.arange(1, 9)*.2
    cache = {}
    results = []

    def record(name, positions, speed):
        errors = abs(positions-targets)
        metrics = pd.DataFrame(dict(
            speed_mae=abs(speed-rows.observed), position_mae=errors[:, -1],
            mean_position_mae=errors.mean(axis=1),
            mean_acceleration_mae=abs((speed-initial)/1.6-(rows.observed-initial)/1.6)))
        per_vehicle = metrics.groupby(rows.vehicle).mean()
        results.append(dict(model=name, windows=len(rows), vehicles=len(per_vehicle),
                            **per_vehicle.mean().to_dict()))

    record("cv", initial[:, None]*time, initial)
    for name in ("original", "six", "calibrated"):
        cfg = configs[name]
        for h in cfg.prior.headways:
            if h not in cache:
                cache[h] = np.array([path(s, h) for s in states])
        curves = np.stack([cache[h] for h in cfg.prior.headways], axis=1)
        weights = grid.posterior(histories, **cfg.arguments())
        alternatives = {name: weights}
        if name == "calibrated":
            alternatives.update(prior=np.broadcast_to(cfg.prior.weights, weights.shape),
                                map_point=np.eye(len(cfg.prior.weights))[weights.argmax(axis=1)])
        for method, probs in alternatives.items():
            prediction = (curves * probs[:, :, None, None]).sum(axis=1)
            record(method, prediction[:, :, 0], prediction[:, -1, 1])
    pd.DataFrame(results).to_csv(OUT/"stable.csv", index=False)


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    configs = variants(settings())
    paired_study(configs)
    stable_check(configs)


if __name__ == "__main__":
    main()
