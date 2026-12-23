"""Same-event Chapter 2 cut-in controls. Run after validate_confidence.

Bosch HEE and its derived event data: Geiger & Straehle (AAAI 2021),
https://github.com/boschresearch/hee_dataset, CC BY-SA 4.0.
"""
import hashlib
import json

import numpy as np
import pandas as pd

from adapters import hee, ngsim
from core.behavior import Belief, group_headways
from core.cutin import HORIZON, ResponseFit
from tools.chapter2 import headway_grid as grid
from tools.chapter2.confidence import CALIBRATED


DEST = grid.ROOT / "runs/chapter2_thesis"
METHODS = ("fixed", "prior", "map_point", "map_class", "mean", "full")
METRICS = ("speed", "displacement", "mean_accel")
GAPS = ("le_1", "gt_1_le_1.65", "gt_1.65")
MOTION = ("closing", "not_closing")


def point(headway):
    return Belief((headway,), (1.,))


def controls(posterior):
    """MAP ties go to the earliest point/class. Class representatives are frozen."""
    if posterior.headways != CALIBRATED.prior.headways:
        raise ValueError("Expected the calibrated six-point posterior")
    grouped = group_headways(posterior)
    return dict(fixed=point(1.3), prior=CALIBRATED.prior,
                map_point=point(posterior.headways[np.argmax(posterior.weights)]),
                map_class=point(grouped.headways[np.argmax(grouped.weights)]),
                mean=point(posterior.mean), full=posterior)


def predict_event(fit, state, history, recent, lead_accel, scale):
    """Only crossing-time information. Do not pass event labels to this function."""
    if len(history) != CALIBRATED.window or state.speed <= 0.:
        raise ValueError("Expect five seconds of history and positive rear speed")
    posterior = CALIBRATED.estimate(history)
    gap_time = state.gap / state.speed
    relative = state.speed - state.lead_speed
    record = dict(gap=state.gap, rear_speed=state.speed, lead_speed=state.lead_speed,
                  recent=recent, lead_accel=lead_accel, scale=scale,
                  gap_time=gap_time, relative_speed=relative,
                  gap_group=GAPS[int(grid.categories(gap_time))],
                  motion="closing" if relative > 0. else "not_closing")

    def forecast(belief):
        return fit.speed(state, belief, recent, lead_accel, shortfall_only=True,
                         interaction_scale=scale)

    speeds = [forecast(point(t)) for t in posterior.headways]
    record["conditional_speed_range"] = max(speeds) - min(speeds)
    # For a fixed response vector, the change in its weighted average is bounded
    # by its range times the total variation distance between the two weights.
    record["tv"] = .5 * sum(abs(p-q) for p, q in zip(
        posterior.weights, CALIBRATED.prior.weights, strict=True))
    record["speed_bound"] = record["tv"] * record["conditional_speed_range"]
    for i, (prob, speed) in enumerate(zip(posterior.weights, speeds, strict=True)):
        record[f"p{i}"], record[f"speed{i}"] = prob, speed
    for name, belief in controls(posterior).items():
        speed = forecast(belief)
        dv = speed - state.speed
        record[name + "_headway"] = belief.mean
        record[name + "_speed"] = speed
        # ResponseFit coasts during the delay, then uses constant acceleration.
        record[name + "_displacement"] = state.speed * HORIZON + .5 * (HORIZON-fit.delay) * dv
        record[name + "_mean_accel"] = dv / HORIZON
    record["speed_shift"] = abs(record["full_speed"]-record["prior_speed"])
    if record["speed_shift"] > record["speed_bound"] + 1.e-9:
        raise ValueError("Posterior effect exceeds the fixed-response bound")
    return record


def observed_distance(rows, positions, fps):
    """Label-only extraction. Reconstruct trailing target speed to check alignment."""
    if not positions.index.is_unique:
        raise ValueError("Duplicate vehicle-frame label")
    if not np.isclose(fps * HORIZON, round(fps * HORIZON)):
        raise ValueError("Non-integral horizon")

    def at(offset):
        keys = pd.MultiIndex.from_arrays((rows.vehicle, rows.frame + offset))
        values = positions.loc[keys].to_numpy()
        if not np.isfinite(values).all():
            raise ValueError("Non-finite trajectory label")
        return values

    stop = round(fps * HORIZON)
    end = at(stop)
    # HEE is sampled at 25 Hz, so a half-second spans 12.5 frames.
    start = .5 * (at(stop - fps//2) + at(stop - (fps+1)//2))
    np.testing.assert_allclose(2. * (end-start), rows.observed, rtol=0., atol=1.e-8)
    return end - at(0)


def distances(source, rows):
    if source == "us101":
        path = grid.acquire()["0820_0835"]
        tracks = pd.read_csv(path, usecols=["Vehicle_ID", "Frame_ID", "Local_Y"])
        pos = tracks.set_index(["Vehicle_ID", "Frame_ID"]).Local_Y * ngsim.FT
        # Smoothed f itself uses later raw samples. It is strictly a label here.
        return observed_distance(rows, pos, 10)
    if source != "hee":
        raise ValueError(source)
    directory = grid.ROOT / "data/raw/hee"
    if hashlib.sha256((directory/"map.kml").read_bytes()).hexdigest() != grid.MAP_SHA:
        raise ValueError("Unexpected HEE map")
    result = pd.Series(index=rows.index, dtype=float)
    for video, tracks in hee.records(directory):
        subset = rows[rows.video == video]
        if not subset.empty:
            tracks = tracks[tracks.objectid.isin(subset.vehicle)]
            pos = tracks.set_index(["objectid", "frameid"]).s
            result.loc[subset.index] = observed_distance(subset, pos, hee.FPS)
    if result.isna().any():
        raise ValueError("Missing HEE labels")
    return result.to_numpy()


def events(source, fit):
    rows, states, histories = grid.cutin_data("cutin" if source == "us101" else source)
    predictions = [predict_event(fit, *args) for args in
                   zip(states, histories, rows.recent, rows.lead_accel, rows.scale, strict=True)]
    data = rows[["video", *grid.KEYS]].assign(source=source)
    data = pd.concat([data, pd.DataFrame(predictions, index=rows.index)], axis=1)
    data["observed_speed"] = rows.observed
    data["observed_displacement"] = distances(source, rows)
    # A speed-change proxy. This metric rescales the terminal speed error by 1/H.
    data["observed_mean_accel"] = (rows.observed - data.rear_speed) / HORIZON
    return data


def paired_mae(errors, clusters, *, equal_clusters, seed=261219, draws=10000):
    """Paired cluster bootstrap. US-101 gives equal weight to rear vehicles,
    HEE gives equal weight to events while resampling whole videos.
    """
    if not errors.index.equals(clusters.index) or clusters.isna().any() or errors.empty:
        raise ValueError("Missing or misaligned clusters")
    if not np.isfinite(errors.to_numpy()).all():
        raise ValueError("Non-finite errors")
    grouped = errors.groupby(clusters, sort=True)
    if equal_clusters:
        sums = grouped.mean().to_numpy()
        counts = np.ones(len(sums))
    else:
        sums = grouped.sum().to_numpy()
        counts = grouped.size().to_numpy()
    estimates = sums.sum(axis=0) / counts.sum()
    full = errors.columns.get_loc("full")
    diffs = sums[:, [full]] - sums
    if len(counts) > 1:
        rng = np.random.default_rng(seed)
        # Draw cluster frequencies once per group for all paired comparisons.
        weights = rng.multinomial(len(counts), np.full(len(counts), 1./len(counts)), size=draws)
        samples = (weights @ diffs) / (weights @ counts)[:, None]
        low, high = np.quantile(samples, [.025, .975], axis=0)
    else:
        low = high = np.full(len(estimates), np.nan)
    return pd.DataFrame(dict(model=errors.columns, mae=estimates, full_mae=estimates[full],
                             delta_full_minus_model=estimates[full]-estimates, low=low, high=high,
                             events=len(errors), clusters=len(counts)))


def strata(data):
    """Predefined marginal and joint strata use measured net time gap only."""
    for gap in ("all", *GAPS):
        part = data if gap == "all" else data[data.gap_group == gap]
        for motion in ("all", *MOTION):
            group = part if motion == "all" else part[part.motion == motion]
            if len(group):
                yield gap, motion, group


def summary(data):
    tables = []
    for source, rows in data.groupby("source", sort=False):
        unit = "vehicle" if source == "us101" else "video"
        for gap, motion, group in strata(rows):
            for metric in METRICS:
                errors = pd.DataFrame({m: (group[m+"_"+metric]-group["observed_"+metric]).abs()
                                       for m in METHODS})
                table = paired_mae(errors, group[unit], equal_clusters=unit == "vehicle")
                tables.append(table.assign(source=source, gap_group=gap, motion=motion, metric=metric,
                                           cluster_unit=unit,
                                           median_tv=group.tv.median(),
                                           median_speed_range=group.conditional_speed_range.median(),
                                           median_speed_bound=group.speed_bound.median(),
                                           median_speed_shift=group.speed_shift.median(),
                                           invariant_events=int((group.conditional_speed_range < 1.e-9).sum())))
    return pd.concat(tables, ignore_index=True)


def main():
    params = json.loads((grid.OUT/"us101/causal_fit.json").read_text(encoding="utf8"))
    if params["revision"] != grid.REVISION or params["horizon"] != HORIZON:
        raise ValueError("Unexpected response calibration")
    fit = ResponseFit(**params["fit"])
    data = pd.concat([events(source, fit) for source in ("us101", "hee")], ignore_index=True)
    table = summary(data)
    overall = table[(table.gap_group == "all") & (table.motion == "all")]
    saved = pd.read_csv(grid.ROOT / "runs/chapter2_confidence/cutins.csv")
    ref = saved[(saved.model == "calibrated") & (saved.subset == "all")].set_index("source")
    check = overall[(overall.metric == "speed") & (overall.model == "full")].set_index("source")
    np.testing.assert_array_equal(check.events, ref.loc[check.index].events)
    np.testing.assert_allclose(check.mae, ref.loc[check.index].mae, rtol=0., atol=1.e-10)
    DEST.mkdir(exist_ok=True, parents=True)
    data.to_csv(DEST / "cutin_events.csv", index=False)
    table.to_csv(DEST / "cutin_summary.csv", index=False)
    print(overall[overall.metric == "speed"].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
