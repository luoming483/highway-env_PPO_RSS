"""Exploratory response calibration. Hold out every HEE video in turn."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'runs/extension/hee'


def fit_scale(change, observed):
    """Minimise absolute error of predicted speed changes with 0 <= scale <= 1."""
    valid = np.abs(change) > 1.e-9
    weight = np.abs(change[valid])
    if not len(weight):
        return 0.
    ratio = observed[valid]/change[valid]
    order = np.argsort(ratio)
    middle = np.searchsorted(np.cumsum(weight[order]), .5*weight.sum())
    return float(np.clip(ratio[order[middle]], 0., 1.))


def cross_validate(data):
    if data.video.nunique() < 2 or data.assumed_length.nunique() != 1:
        raise ValueError('Use at least two videos and one assumed length')
    rows = data.copy()
    for name in ('posterior', 'prior', 'ridge'):
        change = (rows[name]-rows.cv).to_numpy()
        observed = (rows.target-rows.cv).to_numpy()
        for vid in rows.video.unique():
            test = (rows.video == vid).to_numpy()
            scale = fit_scale(change[~test], observed[~test])
            rows.loc[test, 'scale_'+name] = scale
            rows.loc[test, 'adjusted_'+name] = rows.cv[test] + scale*change[test]
    return rows


def compare(group, label):
    # Resample entire videos, retaining paired errors and event weights.
    models = ['cv','posterior','prior','ridge','adjusted_posterior','adjusted_prior','adjusted_ridge']
    errors = group[models].sub(group.target, axis=0).abs()
    by_video = errors.groupby(group.video).sum()
    counts = group.groupby('video').size().reindex(by_video.index).to_numpy()
    draws = np.random.default_rng(20261217).integers(len(counts), size=(10000,len(counts)))
    n = counts[draws].sum(axis=1)
    result = []
    for model in models:
        delta = (by_video.adjusted_posterior-by_video[model]).to_numpy()
        lo, hi = np.quantile(delta[draws].sum(axis=1)/n, [.025, .975])
        result.append(dict(subset=label, events=len(group), videos=len(counts), model=model,
                           mae=errors[model].mean(), difference=delta.sum()/len(group), lo=lo, hi=hi))
    return result


def main():
    events = pd.read_csv(OUT/'events.csv')
    rows = cross_validate(events[events.assumed_length == 4.8])
    rows.to_csv(OUT/'by_video_predictions.csv', index=False)
    results = compare(rows, 'all') + compare(rows[rows.cv.between(25.5, 29.5)], 'entry_speed')
    table = pd.DataFrame(results)
    table.to_csv(OUT/'by_video.csv', index=False)
    print(table.round(4).to_string(index=False))


if __name__ == '__main__':
    main()
