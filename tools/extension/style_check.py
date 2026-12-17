"""HEE leave-one-video-out checks of speed-change prediction and style information."""
import hashlib

import numpy as np
import pandas as pd

from adapters.hee import records, paired_rows, extract
from core.behavior import Belief
from core.cutin import ResponseFit
from simulation.planning.calibrated import calibration
from simulation.planning.refinement import temper
from tools.chapter2.calibrate_cutins import inputs
from tools.extension.hee_scale import fit_scale
from tools.extension.hee_transfer import MAP_SHA
from tools.extension.validation import FLOOR, ROOT, OUT


def features():
    directory = ROOT/'data/raw/hee'
    if hashlib.sha256((directory/'map.kml').read_bytes()).hexdigest() != MAP_SHA:
        raise ValueError('Unexpected HEE map revision')
    model = calibration()
    prior = Belief(**{k:tuple(v) for k,v in model['prior'].items()})
    fit = ResponseFit(**model['fit'])
    for video, rows in records(directory):
        paired = paired_rows(rows)
        for length in (4.,4.8,6.):
            windows = list(extract(paired,length))
            for w, (state,post,acc) in zip(windows,inputs(windows,prior,model['sigma'])):
                # Reconstruct the 11 past speed samples without the crossing speed.
                speeds = [s.speed for s,_ in w.history]
                speeds.append(speeds[-1]+.5*w.history[-1][1])
                adjusted = temper(prior,post,speeds,FLOOR)
                yield dict(video=video, rear=w.vehicle, leader=w.leader, frame=w.frame,
                           assumed_length=length, accel=acc, variation=np.std(speeds, ddof=1),
                           tempered_headway=adjusted.mean,tempered=fit.speed(state,adjusted,acc))


def predict_fold(train, test, columns):
    """Fit speed change, keeping both scaling statistics and intercept inside the fold."""
    x = train[columns].to_numpy()
    avg, sd = x.mean(axis=0), x.std(axis=0)
    sd[sd < 1.e-8] = 1.
    x = (x-avg)/sd
    y = (train.target-train.cv).to_numpy()
    weights = np.linalg.solve(x.T@x+np.eye(x.shape[1]), x.T@(y-y.mean()))
    return np.maximum(0.,test.cv.to_numpy()+y.mean()+(test[columns].to_numpy()-avg)/sd@weights)


def validate(data):
    if data.video.nunique()<2 or data.assumed_length.nunique()!=1:
        raise ValueError('Expected multiple recordings with one assumed length')
    result = data.copy()
    result['relative_speed'] = data.lead_speed-data.cv
    columns = ['cv','relative_speed','gap','accel']
    for vid in data.video.unique():
        mask = data.video == vid
        train,test = result[~mask], result[mask]
        for name in ('posterior','prior','tempered'):
            change = train[name]-train.cv
            k = fit_scale(change.to_numpy(),(train.target-train.cv).to_numpy())
            result.loc[mask,'adjusted_'+name] = test.cv + k*(test[name]-test.cv)
        for label, extra in [('local',[]), ('local_style',['inferred_headway'])]:
            result.loc[mask,label] = predict_fold(train,test,columns+extra)
    return result


def compare(rows, label):
    if rows.duplicated(['video','rear']).any():
        raise ValueError('Repeated events require aggregation by vehicle')
    comparisons = [('posterior','cv'),('adjusted_posterior','cv'),('adjusted_posterior','adjusted_prior'),
                   ('adjusted_tempered','adjusted_posterior'),('local_style','local'),
                   ('adjusted_posterior','local_style')]
    for name, other in comparisons:
        a,b = ((rows[m]-rows.target).abs() for m in (name,other))
        sums = (a-b).groupby(rows.video).agg(['sum','size'])
        draws = np.random.default_rng(20261217).integers(len(sums),size=(10000,len(sums)))
        delta = sums['sum'].to_numpy()[draws].sum(axis=1)/sums['size'].to_numpy()[draws].sum(axis=1)
        lo,hi = np.quantile(delta,[.025,.975])
        yield dict(length=rows.assumed_length.iloc[0],subset=label,events=len(rows),videos=len(sums),
                   model=name,reference=other,mae=a.mean(),reference_mae=b.mean(),delta=(a-b).mean(),
                   low=lo,high=hi,videos_improved=(sums['sum']<0).sum())


def main():
    data = pd.read_csv(ROOT/'runs/extension/hee/events.csv')
    x = pd.DataFrame(features())
    identifiers = ['video','rear','leader','frame','assumed_length']
    rows = data.merge(x,on=identifiers,validate='one_to_one')
    if len(rows)!=len(data) or len(rows)!=len(x):
        raise ValueError('HEE records and frozen predictions differ')
    tables, predictions = [], []
    for _, group in rows.groupby('assumed_length'):
        result = validate(group)
        predictions.append(result)
        for label, subset in [('all',result), ('speed',result[result.cv.between(25.5,29.5)]),
                              ('quiet',result[result.variation<=FLOOR])]:
            if len(subset):
                tables.extend(compare(subset,label))
    directory = OUT/'hee'
    directory.mkdir(parents=True,exist_ok=True)
    pd.concat(predictions).to_csv(directory/'predictions.csv',index=False)
    summary=pd.DataFrame(tables)
    summary.to_csv(directory/'summary.csv',index=False)
    print(summary[summary.length==4.8].round(4).to_string(index=False))


if __name__=='__main__':
    main()
