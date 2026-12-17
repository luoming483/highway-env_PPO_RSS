"""Independently recheck the two deliveries and replay all saved traces at 2.5 ms."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from simulation.planning.highway import METHODS, OURS, ROAD, V0, warmup
from simulation.planning.model import GAP, LENGTH, STAY, TTC
from simulation.planning.world import FIELDS, measure, sample
from tools.journal import Journal
from tools.chapter3.run_experiment import cases


def check_chapter3(out, df):
    trajectories = (out/"figs"/"fig3_3_style_coupled_trajectories.svg").read_text(encoding="utf8")
    labels = ["横向位置 / m", "纵向相对净距 / m", "自车速度 / m·s⁻¹", "后车速度 / m·s⁻¹"]
    assert all(label in trajectories for label in labels)
    boxes = (out/"figs"/"fig3_5_paired_metrics_boxplots.svg").read_text(encoding="utf8")
    assert "Wilcoxon" in boxes and "Holm p =" not in boxes
    table = pd.read_csv(out/"tables"/"table3_5_paired.csv")
    assert set(table.metric) == {"speed","time","braking","jerk","completed","aborts"}
    for metric, family in table.groupby("metric"):
        assert len(family) == 5 and set(family.baseline) == set(METHODS)-{OURS}
        wide = df[metric].unstack().astype(float)
        for row in family.itertuples():
            delta = (wide[OURS]-wide[row.baseline]).to_numpy()
            assert row.reference == OURS and row.n == len(delta) and row.nonzero == np.count_nonzero(delta)
            p = wilcoxon(delta, zero_method="wilcox", alternative="two-sided").pvalue if row.nonzero else 1.
            draws = np.random.default_rng(20261215).choice(delta, (10000,len(delta))).mean(axis=1)
            np.testing.assert_allclose([row.mean,row.low,row.high], [delta.mean(),*np.quantile(draws,[.025,.975])],
                                       atol=1e-12)
            np.testing.assert_allclose(row.p, p, atol=0.)
        prev = 0.
        for k, row in enumerate(family.sort_values("p").itertuples()):
            prev = max(prev, min(1., (5-k)*row.p))
            np.testing.assert_allclose(row.holm, prev, atol=0.)


def main():
    report = {}
    for chapter, count in ((2,5),(3,6)):
        j = Journal(chapter)
        expected = 23 if chapter == 2 else 28
        j.verify(count, expected)
        report[f"chapter{chapter}"] = dict(figures=count, identical_files=expected)

    df = pd.read_csv(j.data/"metrics.csv").set_index(["seed","method"])
    assert df.index.is_unique and len(df) == 960
    check_chapter3(j.out, df)
    gaps, ttcs, collisions = [], [], []
    for family, seed, rv, gap, slow, fast, spacing, h in cases(40,50000):
        history = warmup(rv, gap, slow, fast, spacing, h)
        initial = sample(0., history[-1][1], STAY)
        assert 25.5 <= initial[7] <= 29.5 and abs(initial[8]) < .25
        assert 58 <= initial[9]-initial[6]-LENGTH <= 75
        np.testing.assert_allclose([initial[6],initial[7],initial[9],initial[10],initial[12]],
                                   [-gap-LENGTH,rv,spacing-gap,fast,slow])
        for m in METHODS:
            row = df.loc[(seed,m)]
            assert row.status == "finished" and row.safe and not row.collision
            np.testing.assert_allclose([family,rv,gap,slow,fast,spacing,h],
                                       [row.regime,row.rv0,row.gap0,row.slow,row.fast,row.spacing,row["style"]])
            trace = pd.read_csv(j.out/"traces"/f"{seed}_{m}.csv")[list(FIELDS)].to_numpy()
            np.testing.assert_allclose([row.rv_start,row.ra0],[history[0][1].adjacent.v,initial[8]])
            np.testing.assert_allclose(trace[0], initial)
            np.testing.assert_allclose(trace[0,:3], [0.,0.,V0])
            np.testing.assert_allclose(trace[-1,:2], [row.time,ROAD])
            assert np.diff(trace[:,0]).max() <= .05000001
            assert np.all((trace[:,2] >= 0.) & (trace[:,2] <= 35.))
            audit = measure(trace, subdivisions=20)
            assert audit.safe, (seed,m,audit)
            collisions.append(audit.collision)
            gaps.append(audit.gap)
            ttcs.append(audit.ttc)
    assert len(gaps) == 960 and len(list((j.out/"traces").glob("*.csv"))) == 960
    report.update(traces=len(gaps), interval_ms=2.5, min_gap=min(gaps), min_ttc=min(ttcs),
                  collisions=sum(collisions), gap_violations=sum(x<GAP for x in gaps),
                  ttc_violations=sum(x<TTC for x in ttcs), max_abs_ra0=df.ra0.abs().max())
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
