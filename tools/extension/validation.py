"""Paired refit-free holdout, failure replay and prespecified stress cases."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from simulation.planning.highway import OURS, PRIOR, run
from simulation.planning.calibrated import calibration
from simulation.planning.model import audit, GAP, TTC
from simulation.planning.refinement import Refinement
from simulation.planning.robustness import CONDITIONS, Trial
from simulation.planning.world import audit_inputs
from tools.chapter3.run_experiment import cases
from tools.extension.hee_scale import fit_scale

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'runs/robust_v2'
CONFIGS = dict(CONDITIONS, lead_brake=replace(CONDITIONS['filtered_delay'], lead_brake=True))
GUARD = Refinement(uncertainty=2.5)
DUAL = replace(GUARD, passing=True)
FLOOR = .30


def transfer_scale():
    data = pd.read_csv(ROOT/'runs/extension/hee/events.csv')
    data = data[data.assumed_length == 4.8]
    if data.empty or data.video.nunique() < 2:
        raise ValueError("Missing HEE observations")
    return fit_scale((data.posterior-data.cv).to_numpy(), (data.target-data.cv).to_numpy())


def settings(scale):
    return {'original': None, 'guard': GUARD, 'dual': DUAL, 'tempered': Refinement(evidence_floor=FLOOR),
            'scaled': Refinement(command_scale=scale),
            'combined': Refinement(command_scale=scale, evidence_floor=FLOOR, uncertainty=GUARD.uncertainty)}


def protocol():
    for env in ('reference', 'linear', 'signal_off'):
        for method in (PRIOR, OURS):
            yield env, method, 'original'
        for variant in ('tempered', 'scaled'):
            yield env, OURS, variant
    for env in ('filtered', 'filtered_delay', 'lead_brake'):
        for method in (PRIOR, OURS):
            for variant in ('original','guard'):
                yield env, method, variant
        yield env, OURS, 'combined'
    for env in ('noise', 'noise_delay'):
        for variant in ('original','guard'):
            yield env, OURS, variant


def confirmation():
    for env in ('noise','noise_delay','filtered','filtered_delay','lead_brake'):
        for variant in ('original','guard','dual'):
            yield env, OURS, variant
        if env in ('filtered','filtered_delay','lead_brake'):
            for variant in ('original','dual'):
                yield env, PRIOR, variant


def evaluate(job):
    case, conditions, scale = job
    regime, seed, rv, *_, h = case
    treatment = settings(scale)
    histories = {}
    results = []
    for name, method, version in conditions:
        experiment = Trial(seed, CONFIGS[name], rv)
        linear = experiment.config.linear_history
        if linear not in histories:
            histories[linear] = experiment.history(case[2:])
        result, rows = run(histories[linear], h, method, calibration(), experiment=experiment,
                           refinement=treatment[version])
        ego, box, neighbours = audit_inputs(rows, subdivisions=20)
        check = audit(ego, box, neighbours)
        cause = ''
        if check.ttc < TTC:
            individual = [audit(ego, box, [pair]).ttc for pair in neighbours]
            cause = ('adjacent','front','current')[int(np.argmin(individual))]
        finished = result['status']=='finished'
        results.append(dict(seed=seed,regime=regime,condition=name,method=method,variant=version,
                            status=result['status'],order=result['order'],finished=finished,
                            completed=finished and result['completed'],safe_finish=finished and check.safe,
                            min_ttc=check.ttc, min_gap=check.gap, collision=check.collision,
                            ttc_violation=check.ttc<TTC, gap_violation=check.gap<GAP, ttc_actor=cause,
                            aborts=result['aborts'], headway_error=abs(h-result['headway0']),
                            speed=result['speed'] if finished else None,
                            braking=result['braking'] if finished else None,
                            jerk=result['jerk'] if finished else None))
    return results


def jobs(mode, scale, n):
    if mode == 'replay':
        old = pd.read_csv(ROOT/'runs/extension/handout/failures.csv')
        pool = {c[1]: c for start in (50000,90000) for c in cases(40,start)}
        for seed, group in old.groupby('seed'):
            arms = [(r.condition,r.method,v) for r in group.itertuples() for v in ('original','guard')]
            yield pool[seed], arms, scale
    elif mode == 'confirmation':
        for case in cases(n,170000):
            yield case, list(confirmation()), scale
    elif mode == 'recheck':
        for case in cases(n,130000):
            yield case, [(a,b,c) for a,b,c in confirmation() if c=='dual'], scale
    else:
        arms = list(protocol())
        for case in cases(n,130000):
            yield case, arms, scale


def check_replay(data):
    old = pd.read_csv(ROOT/'runs/extension/handout/failures.csv')
    keys = ['seed','method','condition']
    a = data[data.variant=='original'].set_index(keys).sort_index()
    b = old.set_index(keys).sort_index()
    pd.testing.assert_index_equal(a.index,b.index)
    pd.testing.assert_frame_equal(a[['status','order','aborts']], b[['status','order','aborts']])
    np.testing.assert_allclose(a[['min_gap','min_ttc']],b[['min_gap','min_ttc']],rtol=0,atol=1e-8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--per-regime',type=int,choices=range(1,41),default=40)
    modes = parser.add_mutually_exclusive_group()
    for name in ('replay','confirmation','recheck'):
        modes.add_argument('--'+name,action='store_const',const=name,dest='mode')
    args = parser.parse_args()
    mode = args.mode or 'holdout'
    output = OUT/('replay' if mode=='replay' else f'{mode}_{args.per_regime}')
    output.mkdir(exist_ok=True, parents=True)
    scale = transfer_scale()
    todo = list(jobs(mode,scale,args.per_regime))
    print('HEE scale',scale, 'trials', sum(len(c[1]) for c in todo),flush=True)
    results = []
    with ProcessPoolExecutor(args.workers) as pool:
        for i, rows in enumerate(pool.map(evaluate,todo),1):
            results.extend(rows)
            if i%20 == 0:
                print(i,len(results),flush=True)
    df = pd.DataFrame(results)
    groups = ['condition','method','variant']
    if df.duplicated(groups+['seed']).any():
        raise ValueError('Duplicate experimental unit')
    if mode=='replay':
        check_replay(df)
    else:
        if not (df.groupby(groups).size() == args.per_regime*4).all():
            raise ValueError('Incomplete holdout')
    df.to_csv(output/'trials.csv',index=False)
    df[~df.safe_finish].to_csv(output/'failures.csv',index=False)
    summary = df.groupby(groups,sort=False).agg(
        trials=('seed','size'), finished=('finished','sum'), completed=('completed','sum'),
        passed=('safe_finish','sum'),ttc=('ttc_violation','sum'),gap=('gap_violation','sum'),
        collisions=('collision','sum'),min_ttc=('min_ttc','min'),aborts=('aborts','sum'),
        headway_mae=('headway_error','mean'), speed=('speed','mean'),braking=('braking','mean'))
    summary.to_csv(output/'summary.csv')
    print(summary.round(4).to_string())


if __name__ == '__main__':
    main()
