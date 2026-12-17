"""Run paired highway trials and deterministic diagnostic experiments."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from simulation.planning.calibrated import calibration
from simulation.planning.highway import (METHODS, HISTORY, FIXED, OURS, V0, initialize,
                                   run, warmup, driver, history_motion, cruise_speed)
from simulation.planning.model import DT, T, LENGTH, Lateral, Scene, STAY, motion, envelope
from simulation.planning.world import advance, FIELDS
from simulation.planning.response import follower
from core.types import Maneuver

OUT = ROOT / "runs/chapter3"


# Gap, terminal rear speed and continuous headway. Intersect speeds with
# the common cruising band so all four regimes share the same entry checks.
REGIMES = (
    ((13., 21.), (25.5, 27.8), (1.25, 2.20)),
    ((16., 24.), (27.5, 29.8), (1.35, 2.25)),
    ((11., 19.), (26., 29.5), (.65, .92)),
    ((12., 26.), (25., 29.8), (.65, 2.25)),
)


def cases(n, start):
    for family, (gaps, speeds, styles) in enumerate(REGIMES):
        for j in range(n):
            seed = start+family*10000+j
            rng = np.random.default_rng(seed)
            rv = rng.uniform(max(25.5, speeds[0]), min(29.5, speeds[1]))
            gap = rng.uniform(*gaps)
            slow = rng.uniform(16.5, 19.5)
            fast = rng.uniform(max(29.5, rv+1.9), 31.5)
            spacing = rng.uniform(58., 62.) + 5*max(0., rv-28.)
            yield family+1, seed, rv, gap, slow, fast, spacing, rng.uniform(*styles)


def trial(job):
    case, method = job
    family, seed, rv, gap, slow, fast, spacing, h = case
    history = warmup(*case[2:])
    scene = history[-1][1]
    result, rows = run(history, h, method, calibration())
    return dict(regime=family, seed=seed, rv_start=history[0][1].adjacent.v,
                spacing_start=history[0][1].front.s-history[0][1].adjacent.s-LENGTH,
                gap0=gap, slow=slow, fast=fast, spacing=spacing,
                style=h, rv0=scene.adjacent.v, ra0=scene.adjacent.a,
                free_speed=cruise_speed(scene.adjacent, scene.front, h), front0=scene.front.s, **result), rows


def controlled(gap, dv, h):
    """Match all four terminal positions and speeds across latent styles."""
    return warmup(V0+dv, gap, 18., 30., 60., h)


def phase(job):
    gap, dv, h = job
    hist = controlled(gap, dv, h)
    row = dict(gap=gap, dv=dv, style=h, rv_start=hist[0][1].adjacent.v)
    for method in (HISTORY, FIXED, OURS):
        game = initialize(hist, method, calibration())
        d, plans = game.plan(hist[-1][1], 0.)
        row[method] = 0 if d.maneuver == Maneuver.KEEP else -plans[d.maneuver].order
    return row


def benchmark():
    records = []
    y, dy, _ = Lateral(0.).at(T)
    for i in range(100):
        hist = warmup(25.5+i%5, 10+i%20, 18., 31., 60., 1.3)
        scene = hist[-1][1]
        ego = motion(scene.ego, np.array([.5, .5, 0., 0.]))
        box = envelope(y, dy, ego.v)
        row = dict(case=i)
        for method, rng in (("grid", None), ("ga", np.random.default_rng(110+i))):
            t = perf_counter_ns()
            answer = follower(scene.adjacent, ego, box, rng=rng, onset_s=.4, command=-.5)
            row[method+"_ms"] = (perf_counter_ns()-t)/1e6
            row[method+"_cost"] = answer.cost
        records.append(row)
    return pd.DataFrame(records)


def diagnostic(out):
    for tag, h in (("short", .75), ("long", 1.6)):
        hist = controlled(13., 3.1, h)
        for m in (FIXED, OURS):
            d, rows = run(hist, h, m, calibration())
            print(tag, d, flush=True)
            pd.DataFrame(rows, columns=FIELDS).to_csv(out/f"{tag}_{m}.csv", index=False)
    hist = warmup(28., 18., 18., 30., 60., 1.4)
    game = initialize(hist, HISTORY, calibration())
    template = hist[-1][1]
    pred = history_motion(template.adjacent, template.front, game.model.belief, game.history_free_speed)
    free = cruise_speed(template.adjacent, template.front, 1.4)
    records = []
    for label, path, a in (("keep", STAY, 0.), ("now", Lateral(0.), 0.), ("delay", Lateral(2.), 1.5)):
        scene = template
        for k, t in enumerate(T):
            e, r, f, c = scene
            records.append(dict(action=label, t=t, v=r.v, gap=e.s-r.s-LENGTH,
                                history_v=pred.v[k], history_gap=e.s-pred.x[k]-LENGTH))
            ra = driver(scene, path.at(t)[0], 0. if path == STAY else t, 1.4, free)
            scene = Scene(advance(e, a if t < 2. else 0., DT), advance(r, ra, DT),
                          advance(f, 0., DT), advance(c, 0., DT))
    pd.DataFrame(records).to_csv(out/"counterfactual.csv", index=False)


def scan(out, pool):
    jobs = [(g, dv, h) for h in (.75, 1.6) for dv in np.linspace(2.8, 3.3, 11)
            for g in range(7, 26)]
    pd.DataFrame(pool.map(phase, jobs)).to_csv(out/"phase.csv", index=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dev", action="store_true")
    p.add_argument("--workers", type=int, default=10)
    args = p.parse_args()
    out = OUT/"dev" if args.dev else OUT
    data = out/"data"
    data.mkdir(exist_ok=True, parents=True)
    (out/"traces").mkdir(exist_ok=True)
    n, start = (8, 3000) if args.dev else (40, 50000)
    jobs = [(case, m) for case in cases(n, start) for m in METHODS]
    records = []
    with ProcessPoolExecutor(args.workers) as pool:
        for record, rows in pool.map(trial, jobs):
            records.append(record)
            pd.DataFrame(rows, columns=FIELDS).to_csv(out/"traces"/f"{record['seed']}_{record['method']}.csv", index=False)
            if len(records)%120 == 0:
                print(len(records), flush=True)
        df = pd.DataFrame(records)
        df.to_csv(data/"metrics.csv", index=False)
        print(df.groupby("method")[["completed","aborts","safe","braking","speed"]].mean(), flush=True)
        print(df.loc[~df.safe | df.status.ne("finished")].to_string(), flush=True)
        if not args.dev:
            scan(data, pool)
    diagnostic(data)
    if not args.dev:
        benchmark().to_csv(data/"benchmark.csv", index=False)
    if not df.safe.all() or not df.status.eq("finished").all():
        raise SystemExit("Safety or completion failure")


if __name__ == "__main__":
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    main()
