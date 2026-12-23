"""Recompute the data behind the Chapter 2 Word figures without changing a fit.

Run python -m tools.thesis.chapter2_results after tools.thesis.joint. Then run
tools/thesis/chapter2_document.py with the bundled Word document runtime and
tools/thesis/render_chapter2.ps1 -DocumentPython <that Python executable>.

The Bosch HEE event derivatives use the same CC BY-SA 4.0 terms as the
source archive. See https://github.com/boschresearch/hee_dataset.
"""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from adapters.ngsim import FT
from core.behavior import Belief, group_headways, idm
from core.cutin import HORIZON, US101_RESPONSE
from core.headway import SHARED
from tools.chapter2 import headway_grid as grid
from tools.chapter2.thesis_checks import observed_path, path
from tools.chapter2.unified_validation import archived_model
from tools.thesis.chapter2_plots import plot_calibration, plot_following, plot_example, plot_cutin

ROOT = grid.ROOT
OUT = ROOT/"runs/thesis_chapter2_sync"
T = np.arange(9)*.2
LAWS = ("idm", "linear")


def file_hash(source):
    return sha256(source.read_bytes()).hexdigest()


def read_experiment(directory, label):
    profile = json.loads((directory/"profile.json").read_text(encoding="utf-8"))
    model = archived_model(profile["previous" if label == "shared" else "selected"])
    if model.prior.headways != SHARED.prior.headways or (label == "shared" and model != SHARED):
        raise ValueError("Expected the joint six-node estimator")
    if label == "thesis":
        from core.headway import THESIS_MODEL
        if model != THESIS_MODEL or profile["selected"] != profile["development"][profile["winner"]]:
            raise ValueError("Thesis profile differs from the shared chapter implementation")
        ranked = pd.read_csv(directory/"ranking.csv")
        best = ranked.loc[ranked.eligible].sort_values(["mean_brier", "worst_ece"]).iloc[0]
        if len(ranked) != 10 or best.model != profile["winner"]:
            raise ValueError("Recheck the development study before describing selection")
    def load(name):
        data = pd.read_csv(directory/f"holdout_{name}.csv")
        data = data[data.model == label]
        if set(data.law) != set(LAWS):
            raise ValueError(f"Incomplete {name} results for {label}")
        return data
    summary = load("summary").set_index("law").loc[list(LAWS)]
    bins = load("bins")
    if (len(summary) != 2 or not (summary.samples == 24000).all()
            or profile["window"] != 10 or profile["interval"] != .5):
        raise ValueError("Unexpected holdout composition")
    for law, row in summary.iterrows():
        part = bins[bins.law == law]
        if part["count"].sum() != row.samples:
            raise ValueError("Calibration bins do not cover the held-out cases")
        np.testing.assert_allclose(
            np.average([part.accuracy, abs(part.confidence-part.accuracy)], axis=1, weights=part["count"]),
            [row.accuracy, row.calibration_error], atol=1e-10, rtol=0)
    return model, summary, bins


def update_example(model, history, out):
    """Use the very same raw event as the fixed original Fig. 2.5."""
    s, a = history[0]
    speeds = model.free_speeds(s)
    estimated = np.array([idm(s, h, u, braking=b) for h, u, b in
                          zip(model.prior.headways, speeds, model.brakes, strict=True)])
    sigma = model.error_scale(history[:1])
    likelihood = np.exp(-.5*((a-estimated)/sigma)**2)
    masses = likelihood*np.array(model.prior.weights)
    expected = masses/masses.sum()
    np.testing.assert_allclose(expected, model.estimate(history[:1]).weights, atol=1.e-13, rtol=0)
    first = pd.DataFrame(dict(headway=model.prior.headways, prior=model.prior.weights, estimate=estimated,
                              observation=a, likelihood=likelihood, posterior=expected))
    first.to_csv(out/"first_update.csv", index=False)
    series = []
    for i in range(len(history)+1):
        raw = model.estimate(history[:i])
        speed = history[i-1][0].speed+.5*history[i-1][1] if i else s.speed
        series.append([i*.5, speed, *group_headways(raw).weights, raw.mean])
    online = pd.DataFrame(series, columns=["t", "speed", "short", "middle", "long", "mean"])
    online.to_csv(out/"online.csv", index=False)
    plot_example(first, online, out)
    return dict(first=first.to_dict("records"), sigma=sigma, denominator=masses.sum(), state=asdict(s),
                online=online.to_dict("records"))


def following(model, out):
    """Use the same observed positions and equal per-car weights as the main study."""
    rows, states, histories = grid.load_windows("test")
    positions = observed_path(rows)
    post = np.array([model.estimate(h).weights for h in histories])
    curves = np.array([[path(s, h) for h in model.prior.headways] for s in states])
    probabilities = post.reshape(-1, 3, 2).sum(axis=2)
    weights = post.reshape(-1, 3, 2)/probabilities[:, :, None]
    grouped = np.einsum("nhi,nhit->nht", weights, curves[:, :, :, 0].reshape(-1, 3, 2, 8))
    full = np.einsum("nh,nhij->nij", post, curves)
    prior = np.einsum("h,nhij->nij", model.prior.weights, curves)
    np.testing.assert_allclose(np.einsum("nh,nht->nt", probabilities, grouped), full[:, :, 0],
                               rtol=0, atol=1.e-11)
    # A median spread and a median error avoid showcasing a selected best fit.
    i = np.argsort(np.ptp(grouped[:, :, -1], axis=1), kind="stable")[len(rows)//2]
    j = np.argsort(abs(full[:, -1, 0]-positions[:, -1]), kind="stable")[len(rows)//2]
    compare = pd.DataFrame(dict(t=T, measured=np.r_[0, positions[j]],
                                posterior=np.r_[0, full[j, :, 0]], prior=np.r_[0, prior[j, :, 0]]))
    compare.to_csv(out/"median_error.csv", index=False)
    show = pd.DataFrame(dict(t=T, measured=np.r_[0, positions[i]], posterior=np.r_[0, full[i, :, 0]],
                             **{name: np.r_[0, y] for name,y in zip(grid.LABELS, grouped[i], strict=True)}))
    show.to_csv(out/"median_spread.csv", index=False)
    errors = pd.DataFrame(dict(t=T))
    result = dict(samples=len(rows), vehicles=int(rows.vehicle.nunique()), probabilities=probabilities[i].tolist(),
                  spread=show.iloc[-1].to_dict(), row_spread=int(i), row_error=int(j))
    for key, pred in (("prior",prior), ("posterior",full)):
        errors[key] = np.r_[0, pd.DataFrame(abs(pred[:, :, 0]-positions)).groupby(rows.vehicle).mean().mean()]
        result[key] = dict(displacement=errors[key].iloc[-1],
                           speed=abs(pred[:, -1, 1]-rows.observed).groupby(rows.vehicle).mean().mean())
    errors.to_csv(out/"trajectory_errors.csv", index=False)
    plot_following(show, compare, errors, out)
    return result


def cutins(model, out):
    """Same causal cut-in response fit, predicted with prior and posterior weights."""
    fit = US101_RESPONSE
    original = json.loads((grid.OUT/"us101/causal_fit.json").read_text(encoding="utf8"))["fit"]
    if original != asdict(fit):
        raise ValueError("Unexpected response fit")
    result, frames = {}, []
    for source in ("cutin", "hee"):
        rows, states, histories = grid.cutin_data(source)
        estimates = [model.estimate(h) for h in histories]
        points = [Belief((h,), (1.,)) for h in model.prior.headways]
        cases = []
        for s, post, r in zip(states, estimates, rows.itertuples(), strict=True):
            def forecast(belief):
                return fit.speed(s, belief, r.recent, r.lead_accel, shortfall_only=True,
                                 interaction_scale=r.scale)
            speeds = [forecast(point) for point in points]
            prediction = forecast(post)
            np.testing.assert_allclose(prediction, np.dot(post.weights, speeds), rtol=0., atol=1.e-10)
            cases.append(dict(source=source, vehicle=r.vehicle, frame=r.frame, video=r.video,
                              target=r.target, posterior=prediction, prior=forecast(model.prior),
                              spread=np.ptp(speeds), gap_time=s.gap/s.speed))
        data = pd.DataFrame(cases)
        frames.append(data)
        result[source] = dict(samples=len(data), videos=int(data.video.nunique()),
                              kmin=rows.scale.min(), kmax=rows.scale.max())
        for name in ("prior", "posterior"):
            err = abs(data[name]-data.target)
            result[source][name] = (err.groupby(data.vehicle).mean() if source == "cutin" else err).mean()
        if source != "cutin":
            continue
        # Rear, lead, crossing time in the archived US-101 source for Fig. 2.5.
        i, = rows.index[(rows.vehicle == 59) & (rows.leader == 57) & (rows.frame == 760)]
        example = update_example(model, histories[i], out)
        raw = pd.read_csv(grid.acquire()["0820_0835"], usecols=["Vehicle_ID", "Frame_ID", "Local_Y"])
        y = raw.loc[raw.Vehicle_ID == rows.at[i,"vehicle"]].set_index("Frame_ID").Local_Y
        frame = int(rows.at[i, "frame"])
        observed = (y.loc[frame+np.arange(17)].to_numpy()-y.at[frame])*FT
        time = np.arange(17)*.1
        speed = states[i].speed
        acceleration = (data.at[i, "posterior"]-speed)/(HORIZON-fit.delay)
        predicted = speed*time+.5*acceleration*np.maximum(0., time-fit.delay)**2
        track = pd.DataFrame(dict(t=time, measured=observed, predicted=predicted, delta=observed-predicted))
        track.to_csv(out/"cutin_track.csv", index=False)
        result["displacement_error"] = track.delta.iloc[-1]
    combined = pd.concat(frames, ignore_index=True)
    combined["group"] = grid.categories(combined.gap_time)
    combined.to_csv(out/"events.csv", index=False)
    bins = combined.groupby(["source", "group"]).spread.agg(["mean", "size"]).reset_index()
    bins.to_csv(out/"cutin_groups.csv", index=False)
    result["groups"] = bins.to_dict("records")
    plot_cutin(track, bins, fit.delay, out)
    return result, example


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, default=ROOT/"runs/thesis_joint")
    parser.add_argument("--model", choices=("thesis","shared","calibrated"), default="thesis")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    model, summary, bins = read_experiment(args.experiment, args.model)
    files = ("profile.json","holdout_summary.csv","holdout_bins.csv")
    if args.model == "thesis":
        files += ("ranking.csv",)
    result = dict(label=args.model, model=asdict(model), speeds=model.speeds, brakes=model.brakes,
                  inputs={str((args.experiment/f).resolve()):file_hash(args.experiment/f) for f in files},
                  synthetic=summary.to_dict("index"))
    plot_calibration(summary, bins, out)
    result["following"] = following(model, out)
    result["cutins"], result["example"] = cutins(model, out)
    if (result["following"]["samples"],result["following"]["vehicles"],
            result["cutins"]["cutin"]["samples"],result["cutins"]["hee"]["samples"],
            result["cutins"]["hee"]["videos"]) != (10019,1257,198,366,15):
        raise ValueError("Check manuscript sample counts against the changed real-data cohort")
    for name in ("following","cutins"):
        frame_path = args.experiment/(name+".csv")
        if not frame_path.exists():
            if args.model == "thesis":
                raise FileNotFoundError(f"Await complete thesis replay before release: {frame_path}")
            continue
        reference = pd.read_csv(frame_path)
        if len(reference[reference.model == args.model]) != 2:
            raise ValueError(f"Missing {name} evidence for selected model")
        for r in reference.itertuples():
            if r.model not in (args.model, args.model+"_prior"):
                continue
            weight = "posterior" if r.model == args.model else "prior"
            if name == "following":
                value = result[name][weight][r.metric]
            else:
                value = result[name]["cutin" if r.source == "us101" else "hee"][weight]
            np.testing.assert_allclose(r.mae, value, rtol=0., atol=1.e-10)
        result["inputs"][str(frame_path.resolve())] = file_hash(frame_path)
    result["images"] = {f"fig{i}.png":file_hash(out/f"fig{i}.png") for i in range(7,14)}
    (out/"results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False),
                                    encoding="utf8")
    print(out/"results.json")


if __name__ == "__main__":
    main()
