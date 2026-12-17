"""Matched Chapter 3 interventions with independent 2.5 ms trajectory audits."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from simulation.planning.calibrated import calibration
from simulation.planning.highway import PRIOR, OURS, run
from simulation.planning.model import GAP, TTC
from simulation.planning.robustness import CONDITIONS, Trial
from simulation.planning.world import measure
from tools.chapter3.run_experiment import cases

ROOT = Path(__file__).resolve().parents[2]


def evaluate(case):
    regime, seed, rv, gap, slow, fast, spacing, h = case
    results = []
    initial = None
    for name, config in CONDITIONS.items():
        history = Trial(seed, config, rv).history(case[2:])
        state = np.asarray(history[-1][1])[:, :2]
        if initial is None:
            initial = state
        np.testing.assert_allclose(state, initial, atol=1e-6, rtol=0)
        for method in (PRIOR, OURS):
            trial = Trial(seed, config, rv)
            result, rows = run(history, h, method, calibration(), experiment=trial)
            trace = np.array(rows)
            if name == 'reference' and seed < 90000:
                frozen = ROOT/'runs/chapter3/traces'/f'{seed}_{method}.csv'
                np.testing.assert_allclose(trace, pd.read_csv(frozen).values, rtol=0, atol=1e-8)
            audit = measure(rows, subdivisions=20)
            finished = result['status'] == 'finished'
            results.append(dict(regime=regime, seed=seed, condition=name, method=method,
                                history_speed_span=np.ptp([s.adjacent.v for t,s in history]),
                                true_headway=h, initial_headway=result['headway0'],
                                headway_error=abs(h-result['headway0']), status=result['status'],
                                finished=finished, completed=finished and result['completed'],
                                order=result['order'], aborts=result['aborts'],
                                time=result['time'], speed=result['speed'] if finished else None,
                                braking=result['braking'] if finished else None,
                                min_gap=audit.gap, min_ttc=audit.ttc, collision=audit.collision,
                                gap_violation=audit.gap < GAP, ttc_violation=audit.ttc < TTC,
                                safe_finish=finished and audit.safe))
    return results


def summary(df):
    by = ['condition', 'method']
    assert not df.duplicated(by+['seed']).any()
    totals = df.groupby(by, sort=False).agg(
        runs=('seed', 'size'), finished=('finished', 'sum'), completed=('completed', 'sum'),
        safe_finish=('safe_finish', 'sum'), collisions=('collision', 'sum'),
        gap_violations=('gap_violation', 'sum'), ttc_violations=('ttc_violation', 'sum'),
        min_gap=('min_gap', 'min'), min_ttc=('min_ttc', 'min'),
        headway_mae=('headway_error', 'mean'), speed_finishers=('speed', 'mean'),
        braking_finishers=('braking', 'mean'), aborts=('aborts', 'sum'))
    out = []
    for name, group in df.groupby('condition', sort=False):
        a = group[group.method == OURS].set_index('seed').sort_index()
        b = group[group.method == PRIOR].set_index('seed').sort_index()
        assert a.index.equals(b.index)
        valid = a.finished & b.finished
        metrics = dict(condition=name, pairs=len(a), both_finished=int(valid.sum()),
                       changed_order=int((valid & (a.order != b.order)).sum()))
        for metric in ('safe_finish', 'speed', 'braking'):
            diff = (a[metric].astype(float)-b[metric].astype(float)).dropna().to_numpy()
            if len(diff):
                draws = np.random.default_rng(20261217).choice(diff, (10000, len(diff))).mean(axis=1)
                metrics[metric+'_delta'] = diff.mean()
                metrics[metric+'_low'], metrics[metric+'_high'] = np.quantile(draws, [.025, .975])
        out.append(metrics)
    return totals, pd.DataFrame(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--per-regime', type=int, default=40, choices=range(1, 41))
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--holdout', action='store_true', help='Use fresh scene seeds starting at 90000')
    args = parser.parse_args()
    start = 90000 if args.holdout else 50000
    out = ROOT/'runs/extension'/f'paired_{start}_{args.per_regime}'
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        df = pd.DataFrame(r for pair in pool.map(evaluate, cases(args.per_regime, start)) for r in pair)
    assert len(df) == 4*args.per_regime*len(CONDITIONS)*2
    totals, paired = summary(df)
    df.to_csv(out/'trials.csv', index=False)
    totals.to_csv(out/'summary.csv')
    paired.to_csv(out/'paired.csv', index=False)
    print(totals.round(4).to_string())


if __name__ == '__main__':
    main()
