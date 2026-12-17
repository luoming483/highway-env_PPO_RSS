"""Fit on the first US-101 period, select delay on the second, replay the previously seen third."""
import json
from dataclasses import asdict
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from adapters.ngsim import COLUMNS, after_boundary, cut_ins
from core.behavior import Belief, infer
from core.cutin import ResponseFit, HORIZON
from tools.chapter2.fetch_us101 import acquire, REVISION
from tools.chapter2.run_behavior_validation import crossing_predictions

OUT = ROOT / "runs/chapter2/data"


def inputs(windows, prior, sigma):
    return [(w.current, infer(w.history, prior, sigma),
             float(np.mean([a for _, a in w.history[-3:]]))) for w in windows]


def predict(fit, samples):
    return np.array([fit.speed(*s) for s in samples])


def calibrate(train, validation):
    x, y = train
    candidates = []
    for delay in (0., .4, .8):
        def residual(z):
            return predict(ResponseFit(*z, delay), x) - y
        result = least_squares(residual, [0., .25, .1, .01],
                               bounds=([-2., 0., 0., 0.], [2., 1., 5., 5.]), loss="soft_l1")
        if not result.success:
            raise RuntimeError(result.message)
        fit = ResponseFit(*result.x, delay)
        error = np.abs(predict(fit, validation[0])-validation[1]).mean()
        candidates.append((error, fit))
    return min(candidates, key=lambda pair: pair[0])[1], {f.delay: err for err, f in candidates}


def design(samples):
    # Same coasting cut-in vehicle and observable information as the game model.
    return np.array([[1., s.speed/25, (s.lead_speed-s.speed)/5, s.gap/25, b.mean, a]
                     for s, b, a in samples])


def report(rows):
    methods = ["cv", "fixed_game", "posterior_game", "conditional_idm", "ridge", "prior", "continuous"]
    errors = rows[methods].sub(rows.observed, axis=0)
    per_vehicle = errors.abs().groupby(rows.vehicle).mean()
    rng = np.random.default_rng(2026)
    intervals = {}
    for baseline in ("cv", "prior", "posterior_game", "ridge"):
        delta = (per_vehicle.continuous - per_vehicle[baseline]).to_numpy()
        draws = rng.choice(delta, (5000, len(delta))).mean(axis=1)
        intervals[baseline] = np.quantile(draws, [.025, .975]).tolist()
    return dict(n=len(rows), vehicles=len(per_vehicle), mae=per_vehicle.mean().to_dict(),
                rmse=(errors.pow(2).mean()**.5).to_dict(), paired_mae_delta_ci95=intervals)


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    source = OUT/"behavior.json"
    if not source.exists():
        raise SystemExit("Run python -m tools.chapter2.run_behavior_validation first")
    base = json.loads(source.read_text(encoding="utf8"))
    if base["revision"] != REVISION:
        raise ValueError("Behavior prior is from a different dataset revision")
    prior = Belief(**{k: tuple(v) for k, v in base["prior"].items()})
    sigma = base["sigma"]
    end = -1
    splits = []
    for path in acquire().values():
        df = after_boundary(pd.read_csv(path, usecols=COLUMNS), end)
        end = int(df.Global_Time.max())
        windows = list(cut_ins(df))
        x = inputs(windows, prior, sigma)
        y = np.array([w.target_speed for w in windows])
        splits.append((x, y, windows))
    train, dev, replay = splits
    fit, scores = calibrate(train[:2], dev[:2])
    design_train = design(train[0])
    delta = train[1] - np.array([s.speed for s, _, _ in train[0]])
    ridge = np.linalg.solve(design_train.T@design_train + np.diag([0., 1., 1., 1., 1., 1.]),
                            design_train.T@delta)
    result = dict(revision=REVISION, fit=asdict(fit), prior=asdict(prior), sigma=sigma,
                  ridge=ridge.tolist(), dev_mae_by_delay=scores, horizon=HORIZON)
    for name, (x, y, windows) in zip(("train", "development", "replay"), splits):
        df = pd.DataFrame(crossing_predictions(windows, prior, sigma))
        df["ridge"] = np.maximum(0., df.cv + design(x) @ ridge)
        df["prior"] = predict(fit, [(s, prior, a) for s, _, a in x])
        df["continuous"] = predict(fit, x)
        df.to_csv(OUT/f"cutin_{name}.csv", index=False)
        result[name] = report(df)
    rendered = json.dumps(result, indent=2, allow_nan=False)
    (OUT/"cutin.json").write_text(rendered+"\n", encoding="utf8")
    print(rendered)


if __name__ == "__main__":
    main()
