"""Replay the paired traces, then compare 85% with every alternative by seed."""
from time import perf_counter_ns

import numpy as np
import pandas as pd

from core.behavior import Belief, credible_belief
from simulation.planning.calibrated import calibration
from simulation.planning.highway import ROAD, OURS, initialize, warmup
from simulation.planning.model import GAP, TTC
from simulation.planning.world import measure
from tools.chapter3.coverage_study import BATCHES, FROZEN, OUT, REFERENCE, VARIANTS, intent_label, rule
from tools.chapter3.run_experiment import cases
from tools.journal import holm, paired


def verify_batch(batch, data):
    directory = OUT/batch/"traces"
    expected = {(c[1], name) for c in cases(40, BATCHES[batch]) for name in VARIANTS}
    if (len(data) != len(expected) or set(zip(data.seed, data.variant)) != expected
            or not data.batch.eq(batch).all()):
        raise ValueError("Incomplete or duplicate trial pairs")
    if {f.stem for f in directory.glob("*.npz")} != {f"{s}_{n}" for s, n in expected}:
        raise ValueError("Trace inventory differs from trial design")
    online = data[~data.variant.isin(["prior", "fixed"])]
    if (online.groupby("seed")[["p_short", "p_mid", "p_long"]].nunique() != 1).any().any():
        raise ValueError("Initial online posteriors do not match")
    initial = {}
    times = {k: [] for k in VARIANTS}
    for row in data.itertuples():
        name = row.variant
        file = directory/f"{row.seed}_{name}.npz"
        with np.load(file) as saved:
            trace, ms = saved["trace"], saved["plan_ms"]
            posterior, sizes = saved["posterior"], saved["support_size"]
        if (len(ms) != row.calls or not np.isfinite(ms).all() or min(ms) <= 0 or
                len(sizes) != row.calls or len(posterior) != row.calls or
                not np.all(np.diff(trace[:, 0]) > 0) or not np.isfinite(trace).all()):
            raise ValueError(file)
        times[name].append(ms)
        np.testing.assert_allclose(trace[0], initial.setdefault(row.seed, trace[0]), atol=1e-10, rtol=0.)
        np.testing.assert_allclose(posterior[0], [row.p_short, row.p_mid, row.p_long], atol=1e-12)
        choose = rule(name) or credible_belief
        if name == "fixed":
            expected_sizes = np.ones(len(ms))
        else:
            expected_sizes = [len(choose(Belief(weights=tuple(p))).weights) for p in posterior]
        np.testing.assert_array_equal(sizes, expected_sizes)
        if row.n0 != sizes[0]:
            raise ValueError(file)
        if batch == "original" and name in REFERENCE:
            frozen = FROZEN/"traces"/f"{row.seed}_{REFERENCE[name]}.csv"
            np.testing.assert_allclose(trace, np.loadtxt(frozen, delimiter=",", skiprows=1),
                                       atol=1e-8, rtol=0.)
        audit = measure(trace, subdivisions=20)
        np.testing.assert_allclose([audit.gap, audit.ttc, trace[-1, 0]],
                                   [row.gap, row.ttc, row.time], atol=1e-8, rtol=0.)
        if (row.collision != audit.collision or row.safe != audit.safe or
                row.finished != (row.status == "finished") or
                row.success != (row.finished and row.completed and audit.safe)):
            raise ValueError(file)
        if row.finished:
            np.testing.assert_allclose([trace[-1, 1], row.speed*row.time], ROAD, atol=1e-7, rtol=0.)
    return {k: np.concatenate(t) for k, t in times.items()}


def first_decisions(batch, data):
    """Compare equal inputs serially, excluding warm-up, file access and state-machine execution."""
    observed = data.set_index(["seed", "variant"]).intent
    records = []
    for case in cases(40, BATCHES[batch]):
        seed = case[1]
        history = warmup(*case[2:])
        for i in np.random.default_rng(seed+1).permutation(len(VARIANTS)):
            name = VARIANTS[i]
            game = initialize(history, REFERENCE.get(name, OURS), calibration(), support_rule=rule(name))
            start = perf_counter_ns()
            choice, plans = game.plan(history[-1][1], 0.)
            elapsed = (perf_counter_ns()-start)/1e6
            selected = plans.get(choice.maneuver)
            intent = intent_label(choice.maneuver.name, selected.order if selected else 0,
                                  selected.path.start if selected else None)
            if observed.loc[seed, name] != intent:
                raise ValueError((seed, name, intent))
            records.append(dict(seed=seed, variant=name, intent=intent, ms=elapsed))
    return pd.DataFrame(records)


def summarize(d, ms=None):
    finished = d[d.finished]
    # A discrete set can cover more than the requested probability. A posterior
    # mean is a synthetic point, so it has no comparable retained probability.
    mass = None
    if d.variant.iloc[0].startswith("c") or d.variant.iloc[0] == "map":
        probs = np.sort(d[["p_short", "p_mid", "p_long"]].to_numpy(), axis=1)[:, ::-1]
        mass = np.mean([sum(p[:n]) for p, n in zip(probs, d.n0)])
    result = dict(n=len(d), finished=d.finished.sum(), completed=(d.completed & d.finished).sum(),
                  success=d.success.sum(), collisions=d.collision.sum(), gap_fail=(d.gap<GAP).sum(),
                  ttc_fail=(d.ttc<TTC).sum(), min_gap=d.gap.min(), min_ttc=d.ttc.min(),
                  abort_scenes=(d.aborts>0).sum(), before=(finished.order=="before").sum(),
                  after=(finished.order=="after").sum(), speed=finished.speed.mean(),
                  time=finished.time.mean(), jerk=finished.jerk.mean(), n0=d.n0.mean(), mass0=mass,
                  single=(d.n0==1).sum(), double=(d.n0==2).sum(), triple=(d.n0==3).sum(),
                  first_keep=(d.intent=="keep").sum(), first_before=(d.intent=="before_now").sum(),
                  first_later=(d.intent=="before_later").sum())
    if ms is not None:
        result.update(plan_calls=len(ms), ms_p50=np.median(ms), ms_p95=np.quantile(ms, .95),
                      first_ms_p50=d.first_ms.median(), first_ms_p95=d.first_ms.quantile(.95))
    return result


def paired_tests(data):
    rows, changes = [], []
    ref = data[data.variant=="c85"].set_index("seed").sort_index()
    for name in VARIANTS:
        if name == "c85":
            continue
        alt = data[data.variant==name].set_index("seed").sort_index()
        if not alt.index.equals(ref.index):
            raise ValueError("Unmatched seed")
        both = ref.finished & alt.finished
        changed = ref.intent.ne(alt.intent)
        order_changed = both & ref.order.ne(alt.order)
        for seed in ref.index[changed | order_changed | ref.success.ne(alt.success) |
                              ref.aborts.ne(alt.aborts)]:
            a, b = ref.loc[seed], alt.loc[seed]
            changes.append(dict(seed=seed, comparator=name, ref_intent=a.intent, alt_intent=b.intent,
                                ref_order=a.order, alt_order=b.order, ref_aborts=a.aborts, alt_aborts=b.aborts,
                                ref_success=a.success, alt_success=b.success))
        for metric in ("speed", "time", "jerk", "success", "aborts"):
            delta = ref[metric].astype(float) - alt[metric].astype(float)
            if metric not in ("success", "aborts"):
                delta = delta[both]
            rows.append(dict(comparator=name, metric=metric, intent_changes=changed.sum(),
                             order_changes=order_changed.sum(), to_before=(order_changed & ref.order.eq("before")).sum(),
                             to_after=(order_changed & ref.order.eq("after")).sum(),
                             **paired(delta, signed_rank=True)))
    results = pd.DataFrame(rows)
    return pd.concat([holm(group) for _, group in results.groupby("metric")]), pd.DataFrame(changes)


def main():
    for batch in BATCHES:
        path = OUT/batch
        data = pd.read_csv(path/"trials.csv")
        times = verify_batch(batch, data)
        serial = first_decisions(batch, data)
        summary = pd.DataFrame([dict(variant=k, **summarize(data[data.variant==k], times[k]))
                                for k in VARIANTS])
        grouped = serial.groupby("variant").ms
        summary["serial_p50"] = summary.variant.map(grouped.median())
        summary["serial_p95"] = summary.variant.map(grouped.quantile(.95))
        regimes = pd.DataFrame([dict(regime=r, variant=k, **summarize(g))
                                for (r, k), g in data.groupby(["regime", "variant"])])
        tests, changes = paired_tests(data)
        for name, frame in (("summary", summary), ("regimes", regimes),
                            ("paired", tests), ("changes", changes), ("first_decisions", serial)):
            frame.to_csv(path/f"{name}.csv", index=False)
        print(batch, len(data), "verified", flush=True)
        print(summary[["variant","success","abort_scenes","before","speed","jerk","n0"]].to_string(index=False))


if __name__ == "__main__":
    main()
