"""Temporal US-101 holdout for effective time-headway estimation."""
import csv
import json
import sys
from dataclasses import asdict
from pathlib import Path
from statistics import fmean

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from adapters.ngsim import COLUMNS, after_boundary, extract, cut_ins
from core.behavior import Belief, Following, idm, infer
from core.dynamics import propagate
from core.interaction import InteractionGame
from core.types import VehicleState, LaneSnapshot
from tools.chapter2.fetch_us101 import acquire, REVISION

OUT = ROOT / "runs/chapter2/data"


def predict(state, h):
    """1.6 s forward rollout from the last available state. Leader coasts."""
    x, v = 0., state.speed
    for k in range(8):
        gap = state.gap + state.lead_speed * k * 0.2 - x
        a = idm(Following(v, state.lead_speed, max(0.01, gap)), h)
        x, v = propagate(x, v, a, 0.2, 40.)
    return v


def predictions(windows, prior, sigma):
    for w in windows:
        posterior = infer(w.history, prior, sigma)
        speeds = [predict(w.current, h) for h in prior.headways]
        yield dict(vehicle=w.vehicle, leader=w.leader, frame=w.frame, observed=w.target_speed,
                   headway=posterior.mean, headway_std=posterior.std,
                   **{f"p_{h}": p for h, p in posterior.items()},
                   cv=w.current.speed, fixed=predict(w.current, prior.mean),
                   prior=sum(p * v for p, v in zip(prior.weights, speeds)),
                   posterior=sum(p * v for p, v in zip(posterior.weights, speeds)))


def crossing_predictions(windows, prior, sigma):
    models = [InteractionGame(name, prior, sigma) for name in
              ("cv", "conditional_idm", "fixed_game", "prior_game", "posterior_game")]
    for w in windows:
        posterior = infer(w.history, prior, sigma)
        state = w.current
        # Reconstruct the measured net gap in the center-coordinate convention.
        rear = VehicleState(0., state.speed)
        ego = VehicleState(state.gap + rear.length, state.lead_speed)
        lane = LaneSnapshot(True, rear=rear)
        row = dict(vehicle=w.vehicle, leader=w.leader, frame=w.frame, observed=w.target_speed,
                   headway=posterior.mean, headway_std=posterior.std)
        for model in models:
            mass = model.responses(ego, lane, 0., posterior)
            row[model.mode] = sum(p * propagate(0., state.speed, a, 1.6, model.config.speed_limit)[1]
                                  for a, p in mass.items())
        yield row


def evaluate(rows, methods=("cv", "fixed", "prior", "posterior")):
    df = pd.DataFrame(rows)
    errors = df[list(methods)].sub(df.observed, axis=0)
    mae = errors.abs().groupby(df.vehicle).mean()
    delta = (mae[methods[-1]] - mae[methods[-2]]).to_numpy()
    rng = np.random.default_rng(2026)
    draws = [rng.choice(delta, len(delta)).mean() for _ in range(2000)]
    return dict(windows=len(df), vehicles=len(mae), vehicle_mae=mae.mean().to_dict(),
                window_rmse=(errors.pow(2).mean()**0.5).to_dict(),
                posterior_minus_prior_mae_ci95=np.quantile(draws, [0.025, 0.975]).tolist())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    report = dict(revision=REVISION, splits={})
    end = -1
    for role, (period, path) in zip(("calibration", "development", "test"), acquire().items(), strict=True):
        raw = pd.read_csv(path, usecols=COLUMNS)
        df = after_boundary(raw, end)
        end = int(raw.Global_Time.max())
        windows = list(extract(df))
        if not windows:
            raise ValueError(f"No stable pairs in {path}")
        report["splits"][role] = dict(period=period, raw_rows=len(raw), rows=len(df), windows=len(windows),
                                      vehicles=len({w.vehicle for w in windows}),
                                      global_ms=[int(df.Global_Time.min()), int(df.Global_Time.max())])
        if role == "calibration":
            # One soft count per training window. Keep the grid fixed across all splits.
            counts = np.mean([infer(w.history).weights for w in windows], axis=0)
            prior = Belief(weights=tuple(counts))
            report["prior"] = asdict(prior)
        elif role == "development":
            scores = {}
            for sigma in (0.75, 1.5, 3., 6.):
                rows = predictions(windows, prior, sigma)
                scores[sigma] = fmean(abs(r["posterior"] - r["observed"]) for r in rows)
            sigma = min(scores, key=scores.get)
            report.update(development_window_mae=scores, sigma=sigma)
        else:
            rows = list(predictions(windows, prior, sigma))
            report["test"] = evaluate(rows)
            crossings = list(crossing_predictions(cut_ins(df), prior, sigma))
            report["cut_ins"] = evaluate(crossings, ("cv", "conditional_idm", "fixed_game",
                                                    "prior_game", "posterior_game"))
            for name, data in (("holdout", rows), ("cut_ins", crossings)):
                with (OUT / f"{name}.csv").open("w", newline="", encoding="utf8") as f:
                    writer = csv.DictWriter(f, fieldnames=data[0])
                    writer.writeheader()
                    writer.writerows(data)
    rendered = json.dumps(report, indent=2, allow_nan=False)
    (OUT / "behavior.json").write_text(rendered + "\n", encoding="utf8")
    print(rendered)


if __name__ == "__main__":
    main()
