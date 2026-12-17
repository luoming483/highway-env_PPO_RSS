"""Frozen US-101 model evaluated on inferred HEE mainline cut-ins, no refit."""
from pathlib import Path
import hashlib

import numpy as np
import pandas as pd

from adapters.hee import records, paired_rows, extract
from core.behavior import Belief
from core.cutin import ResponseFit
from simulation.planning.calibrated import calibration
from tools.chapter2.calibrate_cutins import inputs, design, predict

ROOT = Path(__file__).resolve().parents[2]
MODELS = ['cv', 'ridge', 'prior', 'posterior']
MAP_SHA = 'dbdc240104dc15a5a5c10a5536a85520aacfa6c46deed735c4b4a67c65e27fb3'


def predictions(video, windows, length, model):
    prior = Belief(**{k: tuple(v) for k, v in model['prior'].items()})
    fit = ResponseFit(**model['fit'])
    x = inputs(windows, prior, model['sigma'])
    if not x:
        return
    post = predict(fit, x)
    fixed = predict(fit, [(s, prior, a) for s, _, a in x])
    ridge = design(x) @ np.array(model['ridge'])
    for i, w in enumerate(windows):
        yield dict(video=video, rear=w.vehicle, leader=w.leader, frame=w.frame,
                   assumed_length=length, gap=w.current.gap, target=w.target_speed,
                   lead_speed=w.current.lead_speed, inferred_headway=x[i][1].mean,
                   cv=w.current.speed, prior=fixed[i], posterior=post[i],
                   ridge=max(0., w.current.speed+ridge[i]))


def summarize(events):
    results = []
    for length, group in events.groupby('assumed_length'):
        for label, df in [('all', group),
                          ('speed_22.975_to_28.656', group[group.cv.between(22.975454, 28.655577)]),
                          ('entry_speed_25.5_to_29.5', group[group.cv.between(25.5, 29.5)])]:
            if df.empty:
                continue
            metrics = df[MODELS].sub(df.target, axis=0).abs().groupby([df.video, df.rear]).mean()
            result = dict(length=length, subset=label, events=len(df), vehicles=len(metrics),
                          videos=df.video.nunique(), v_min=df.cv.min(), v_max=df.cv.max(),
                          **metrics.mean().to_dict())
            for other in MODELS[:-1]:
                delta = (metrics.posterior-metrics[other]).to_numpy()
                draws = np.random.default_rng(20261217).choice(delta, (10000, len(delta))).mean(axis=1)
                result[other+'_delta'] = delta.mean()
                result[other+'_lo'], result[other+'_hi'] = np.quantile(draws, [.025, .975])
            results.append(result)
    return pd.DataFrame(results)


def main():
    raw = ROOT/'data/raw/hee'
    out = ROOT/'runs/extension/hee'
    out.mkdir(parents=True, exist_ok=True)
    if hashlib.sha256((raw/'map.kml').read_bytes()).hexdigest() != MAP_SHA:
        raise ValueError("Unexpected HEE lane map")
    rows, qa = [], []
    model = calibration()
    for video, df in records(raw):
        tracks = df.sort_values(['objectid', 'frameid'])
        dist = tracks.s.diff(25)
        valid = (tracks.objectid.diff(25) == 0) & (tracks.frameid.diff(25) == 25) & (dist > 10.)
        ratio = (tracks.speed[valid]/3.6*25/dist[valid]).median()
        if not 24 < ratio < 26:
            raise ValueError(f"Unexpected frame / speed scale for video {video}: {ratio}")
        paired = paired_rows(df)
        qa.append(dict(video=video, rows=len(df), vehicles=df.objectid.nunique(), inferred_hz=ratio))
        for length in (4., 4.8, 6.):
            windows = list(extract(paired, length))
            rows.extend(predictions(video, windows, length, model))
        print(video, len(df), round(ratio, 3), len(rows), flush=True)
    events = pd.DataFrame(rows)
    if events.empty:
        raise ValueError("No usable HEE events")
    events.to_csv(out/'events.csv', index=False)
    pd.DataFrame(qa).to_csv(out/'checks.csv', index=False)
    summary = summarize(events)
    summary.to_csv(out/'summary.csv', index=False)
    print(summary.round(4).to_string(index=False))


if __name__ == '__main__':
    main()
