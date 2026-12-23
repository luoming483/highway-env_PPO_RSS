"""Second-chapter response ablation with fixed styles and the original quadratic fit.

HEE derived observations: Geiger & Straehle (AAAI 2021), CC BY-SA 4.0.
Run after causal_cutins and highway_response. No controller parameters are written.
"""
import json

import numpy as np
import pandas as pd

from adapters.ngsim import COLUMNS, after_boundary, cut_ins
from core.behavior import Belief, Following
from core.cutin import ResponseFit, HORIZON
from tools.chapter2.calibrate_cutins import inputs
from tools.chapter2.causal_cutins import OUT, ROOT, KEYS, compare as vehicle_compare
from tools.chapter2.fetch_us101 import acquire, REVISION
from tools.chapter2.highway_response import ID, PROBS, STRICT_RESPONSES, compare, speed_control
from tools.extension.hee_scale import fit_scale

DEST = ROOT/"runs/chapter2_style"
ONE_SIDED = ["gap_"+key for key in PROBS]
RECENT = ["recent_"+key for key in PROBS]
FINAL = ["style_"+key for key in PROBS]


def us_replay(fit, prior, sigma):
    """Same event labels and posterior as the original time-cutoff experiment."""
    files = list(acquire().values())
    boundary = pd.read_csv(files[1], usecols=["Global_Time"]).Global_Time.max()
    raw = after_boundary(pd.read_csv(files[2], usecols=COLUMNS), boundary)
    windows = list(cut_ins(raw, causal=True))
    rows = []
    for w, (state, belief, accel) in zip(windows, inputs(windows, prior, sigma), strict=True):
        # Last history state is at f-11. Current speed uses displacement up to f-5.
        recent = (state.speed-w.history[-1][0].speed)/.6
        rows.append(dict(vehicle=w.vehicle, leader=w.leader, frame=w.frame, target=w.target_speed,
                         base=fit.speed(state, belief, accel),
                         gap_only=fit.speed(state, belief, accel, shortfall_only=True),
                         recent_only=fit.speed(state, belief, recent),
                         revised=fit.speed(state, belief, recent, shortfall_only=True),
                         fixed_prior=fit.speed(state, prior, recent, shortfall_only=True)))
    df = pd.DataFrame(rows)
    old = pd.read_csv(OUT/"us101/replay.csv")
    a, b = (frame.set_index(KEYS).sort_index() for frame in (df, old))
    pd.testing.assert_index_equal(a.index, b.index)
    np.testing.assert_allclose(a[["target","base"]], b[["target","posterior"]], atol=1e-8, rtol=0.)
    df.to_csv(DEST/"us101_replay.csv", index=False)
    summary = list(vehicle_compare(df, "replay", ["base","gap_only","recent_only","revised","fixed_prior"], "base"))
    pd.DataFrame(summary).to_csv(DEST/"us101_summary.csv", index=False)
    print(pd.DataFrame(summary).round(5).to_string(index=False), flush=True)


def conditional(frame, fit, prior):
    """Each call uses only information at or before the declared cut-in frame."""
    rows = frame.copy()
    hypotheses = [Belief((h,), (1.,)) for h in prior.headways]
    if prior.headways != (.7, 1.3, 2.):
        raise ValueError("Unexpected grid in the frozen feature file")
    for names, fresh, shortfall in ((STRICT_RESPONSES, False, False), (ONE_SIDED, False, True),
                                    (RECENT, True, False), (FINAL, True, True)):
        values = []
        for r in rows.itertuples():
            state = Following(r.cv, r.lead_speed, r.gap)
            # The preceding HEE speed is centred 13.5 frames earlier, at 25 Hz.
            acceleration = r.recent/.54 if fresh else r.accel
            values.append([fit.speed(state, h, acceleration, shortfall_only=shortfall)
                           for h in hypotheses])
        if names == STRICT_RESPONSES:
            np.testing.assert_allclose(rows[names], values, rtol=0., atol=1.e-8)
        rows[names] = values
    rows["carry"] = [fit.speed(Following(r.cv, r.lead_speed, r.gap), prior, r.recent/.54,
                               shortfall_only=True, interaction_scale=0.) for r in rows.itertuples()]
    return rows


def leave_video_out(rows, prior):
    """Calibrate one number per variant, using only the other videos."""
    if (rows.video.nunique() < 2 or rows.length.nunique() != 1 or rows[ID].isna().any().any()
            or rows.duplicated(["video", "rear"]).any()):
        raise ValueError("Expected distinct rear vehicles in multiple videos and one assumed length")
    probs = rows[PROBS].to_numpy()
    if not np.isfinite(probs).all() or (probs < 0).any() or not np.allclose(probs.sum(1), 1., rtol=0., atol=1e-9):
        raise ValueError("Invalid style weights")
    variants = {"base": (STRICT_RESPONSES, "cv"), "gap_only": (ONE_SIDED, "cv"),
                "recent_only": (RECENT, "cv"), "gap_recent": (FINAL, "cv"),
                "recent_carry": (RECENT, "carry"), "revised": (FINAL, "carry")}
    outputs, folds = [], []
    for video in sorted(rows.video.unique()):
        held = rows.video.eq(video).to_numpy()
        train = rows.loc[~held]
        test = rows.loc[held, ID+["cv", "target", "lead_speed", "gap", "recent", "carry"]+PROBS].copy()
        fold = dict(video=video, length=test.length.iloc[0], n_train=len(train), n_test=len(test),
                    train_videos="|".join(map(str, sorted(train.video.unique()))))
        for name, (columns, anchor) in variants.items():
            change = (rows[columns].to_numpy()*probs).sum(1)-rows[anchor].to_numpy()
            scale = fit_scale(change[~held], (train.target-train[anchor]).to_numpy())
            fold[name] = scale
            test[name] = test[anchor]+scale*change[held]
        for name in ("base", "recent_carry", "revised"):
            columns, anchor = variants[name]
            scale = fold[name]
            center = test[anchor].to_numpy()[:, None]
            speeds = center+scale*(rows.loc[held, columns].to_numpy()-center)
            test[[name+"_"+key for key in PROBS]] = speeds
            if name == "revised":
                test["fixed_prior"] = speeds @ np.asarray(prior.weights)
                test["population"] = test.carry+scale*(speed_control(train, rows.loc[held], columns)-test.carry)
                np.testing.assert_allclose((speeds*probs[held]).sum(1), test.revised, atol=1e-9, rtol=0.)
        folds.append(fold)
        outputs.append(test)
    return pd.concat(outputs).sort_index(), folds


def diagnostics(group, subset, model):
    speed = group.cv
    slow = group.target-speed < -.5
    direction = group[model] < speed
    strong = group[model]-speed < -.5
    result = dict(length=group.length.iloc[0], subset=subset, model=model, events=len(group),
                  actual_slow=slow.sum(), direction_hits=(slow & direction).sum(),
                  other_negative=(~slow & direction).sum(), strong_hits=(slow & strong).sum(),
                  other_strong=(~slow & strong).sum())
    if model in ("base", "recent_carry", "revised"):
        v = group[[model+"_"+key for key in PROBS]].to_numpy()
        result.update(reversals=(np.diff(v, axis=1) > 1e-9).any(axis=1).sum(),
                      tied=(np.ptp(v, axis=1) < 1e-9).sum(),
                      slow_unreachable=(slow & (v.min(axis=1) >= speed-.5)).sum())
    return result


def main():
    DEST.mkdir(exist_ok=True, parents=True)
    params = json.loads((OUT/"us101/causal_fit.json").read_text(encoding="utf8"))
    if params["revision"] != REVISION or params["horizon"] != HORIZON:
        raise ValueError("Unexpected calibration source or horizon")
    fit = ResponseFit(**params["fit"])
    prior = Belief(**{k: tuple(v) for k, v in params["prior"].items()})
    us_replay(fit, prior, params["sigma"])
    data = pd.read_csv(OUT/"hee/predictions.csv")
    if not data.length.eq(4.8).any():
        raise ValueError("Missing nominal HEE cohort")
    frames, logs, stats, signals = [], [], [], []
    for length, frame in data.groupby("length"):
        prepared = conditional(frame, fit, prior)
        rows, folds = leave_video_out(prepared, prior)
        np.testing.assert_allclose(rows.base, frame.loc[rows.index, "corrected"], atol=1.e-8, rtol=0.)
        frames.append(rows)
        logs.extend(folds)
        speed = rows[rows.cv.between(25.5, 29.5)]
        for label, sample in (("all", rows), ("speed", speed),
                              ("slow", speed[speed.target-speed.cv < -.5]),
                              ("fast", speed[speed.target-speed.cv > .5])):
            for name in ("base", "gap_only", "recent_only", "gap_recent", "recent_carry", "revised"):
                stats.append(compare(sample, label, name, "base"))
                if label in ("all", "speed"):
                    signals.append(diagnostics(sample, label, name))
            for reference in ("fixed_prior", "population", "recent_carry", "gap_recent"):
                stats.append(compare(sample, label, "revised", reference))
        if length == 4.8:
            nominal = prepared
    pd.concat(frames).to_csv(DEST/"hee_predictions.csv", index=False)
    pd.DataFrame(logs).to_csv(DEST/"hee_folds.csv", index=False)
    summary, events = pd.DataFrame(stats), pd.DataFrame(signals)
    summary.to_csv(DEST/"hee_summary.csv", index=False)
    events.to_csv(DEST/"hee_signals.csv", index=False)
    # All-video fit for offline use only, never used for any held-out prediction.
    anchor = nominal.carry.to_numpy()
    change = (nominal[FINAL].to_numpy()*nominal[PROBS].to_numpy()).sum(1)-anchor
    export = {key: params[key] for key in ("revision", "fit", "prior", "sigma", "horizon")}
    export.update(source="HEE", assumed_length=4.8, events=len(nominal), recent_interval_s=.54,
                  speed_kwargs=dict(shortfall_only=True,
                                    interaction_scale=fit_scale(change, nominal.target.to_numpy()-anchor)),
                  use="offline candidate only, full sample, excluded from validation")
    (DEST/"candidate.json").write_text(json.dumps(export, indent=2, allow_nan=False), encoding="utf8")
    print(summary[(summary.length == 4.8) & (summary.model == "revised") &
                  (summary.reference == "base")].round(5).to_string(index=False))
    print(events[(events.length == 4.8) & (events.subset == "speed")].to_string(index=False))


if __name__ == "__main__":
    main()
