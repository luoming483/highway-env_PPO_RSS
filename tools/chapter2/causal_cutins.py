"""Re-estimate US-101 cut-in responses under a crossing-time information cutoff."""
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import pandas as pd

from adapters.ngsim import COLUMNS, after_boundary, cut_ins
from core.behavior import Belief
from core.cutin import ResponseFit, HORIZON
from tools.chapter2.fetch_us101 import acquire, REVISION
from tools.chapter2.calibrate_cutins import inputs, calibrate, predict, design

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/"runs/chapter2_response"
KEYS = ["vehicle", "leader", "frame"]


def source_model():
    data = json.loads((ROOT/"simulation/planning/us101_calibration.json").read_text(encoding="utf8"))
    if data["revision"] != REVISION or data["horizon"] != HORIZON:
        raise ValueError("Frozen model and US-101 archive do not match")
    return data


def records(df, params, causal):
    prior = Belief(**{k: tuple(v) for k,v in params["prior"].items()})
    windows = list(cut_ins(df, causal=causal))
    samples = inputs(windows, prior, params["sigma"])
    cases = pd.DataFrame([dict(vehicle=w.vehicle, leader=w.leader, frame=w.frame,
                               target=w.target_speed, cv=s.speed, lead_speed=s.lead_speed,
                               gap=s.gap, headway=b.mean, accel=a)
                          for w, (s,b,a) in zip(windows, samples)])
    cases["frozen"] = predict(ResponseFit(**params["fit"]), samples)
    return samples, cases


def compare(rows, group, models, reference):
    errors = rows[models].sub(rows.target, axis=0)
    vehicle = errors.abs().groupby(rows.vehicle).mean()
    rng = np.random.default_rng(20261218)
    draws = rng.integers(len(vehicle), size=(10000, len(vehicle)))
    for name in models:
        delta = (vehicle[name]-vehicle[reference]).to_numpy()
        low, high = np.quantile(delta[draws].mean(axis=1), [.025, .975])
        yield dict(group=group, model=name, reference=reference, events=len(rows),
                   vehicles=len(vehicle), mae=vehicle[name].mean(), rmse=np.sqrt((errors[name]**2).mean()),
                   delta=delta.mean(), low=low, high=high)


def main():
    path = OUT/"us101"
    path.mkdir(exist_ok=True, parents=True)
    frozen = source_model()
    prior = Belief(**{k: tuple(v) for k,v in frozen["prior"].items()})
    end = -1
    batches = []
    for period, file in acquire().items():
        raw = pd.read_csv(file, usecols=COLUMNS)
        data = after_boundary(raw, end)
        end = int(raw.Global_Time.max())
        samples, rows = records(data, frozen, True)
        _, old = records(data, frozen, False)
        rows = rows.merge(old[KEYS+["frozen","cv"]].rename(columns={"frozen":"offline","cv":"offline_cv"}),
                          how="left", on=KEYS, sort=False, validate="one_to_one")
        print(period, "offline", len(old), "causal", len(rows), "paired", rows.offline.count(), flush=True)
        batches.append((samples, rows, old))
        del raw, data
    train, dev, test = batches
    fit, delay_scores = calibrate(*[(x, df.target.to_numpy()) for x, df, _ in (train, dev)])
    x = design(train[0])
    y = (train[1].target-train[1].cv).to_numpy()
    ridge = np.linalg.solve(x.T@x+np.diag([0.,1.,1.,1.,1.,1.]), x.T@y)
    params = dict(revision=REVISION, horizon=HORIZON, fit=asdict(fit), prior=frozen["prior"],
                  sigma=frozen["sigma"], ridge=ridge.tolist(), dev_mae_by_delay=delay_scores,
                  last_smoothed_frame=-5, extrapolation_s=.5)
    (path/"causal_fit.json").write_text(json.dumps(params, indent=2, allow_nan=False), encoding="utf8")
    ledger = []
    for label, (samples, rows, old) in zip(("train", "development", "replay"), batches):
        rows["prior"] = predict(fit, [(s,prior,a) for s,_,a in samples])
        rows["posterior"] = predict(fit, samples)
        rows["ridge"] = np.maximum(0., rows.cv+design(samples)@ridge)
        rows.to_csv(path/f"{label}.csv", index=False)
        differences = old[KEYS].merge(rows[KEYS], how="outer", on=KEYS, indicator=True)
        ledger.append(differences.assign(period=label))
        archived = ROOT/f"runs/chapter2/data/cutin_{label}.csv"
        if archived.is_file():
            ref = pd.read_csv(archived).set_index(KEYS).sort_index()
            replay = old.set_index(KEYS).sort_index()
            pd.testing.assert_index_equal(replay.index, ref.index)
            np.testing.assert_allclose(replay[["target","cv","frozen"]],
                                       ref[["observed","cv","continuous"]], rtol=0., atol=1e-8)
    pd.concat(ledger).to_csv(path/"event_alignment.csv", index=False)
    replay = test[1]
    summary = list(compare(replay, "causal", ["cv","frozen","ridge","prior","posterior"], "cv"))
    summary += list(compare(replay, "style", ["prior","posterior"], "prior"))
    summary += list(compare(replay.dropna(subset=["offline"]), "common_events",
                            ["offline_cv","offline","cv","frozen","posterior"], "offline"))
    summary = pd.DataFrame(summary)
    summary.to_csv(path/"summary.csv", index=False)
    print(summary.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
