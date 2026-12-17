"""Independent preflight, experimental pairing, exact inference and dense replay."""
from concurrent.futures import ProcessPoolExecutor
import json
import re

from tools.chapter4.common import (DATA, OUT, METHODS, SEEDS, SUITES, GRID, DEV, STEPS, BRANCHES, FROZEN,
                           OURS, F, C0, REGIMES, np)
from ppo.multilane_env import weights
from simulation.planning.multilane import (Corridor, make_divergent_case, ROAD, GAP, TTC, DT, CYCLE,
                                    LANES, LENGTH, BASE, DES, make_case, measure, replay, audit)


def preflight():
    from tools.journal import Journal, pymupdf, ET
    reports = {}
    for chapter, n, expected in ((2, 5, 23), (3, 6, 28), (4, 7, 30)):
        j = Journal(chapter)
        for pdf in j.verify(n, expected):
            if chapter == 4:
                with pymupdf.open(pdf) as doc:
                    text = doc[0].get_text()
                    assert all(f[2] == "Type0" for f in doc[0].get_fonts())
                svg = ET.parse(pdf.with_suffix(".svg"))
                text += " ".join("".join(node.itertext()) for node in svg.iter("{http://www.w3.org/2000/svg}text"))
                assert not re.search(r"seed|种子|\b(?:[4567]1\d\d|2701)\b", text, re.I), pdf
        reports[chapter] = dict(figures=n, identical_files=expected)
    return reports


def exact_p(delta):
    """Independent subset-sum dynamic program, with midranks for ties."""
    import pandas as pd
    x = delta[delta != 0]
    ranks = (2*pd.Series(abs(x)).rank()).to_numpy(dtype=int)
    limit = min(ranks[x > 0].sum(), ranks[x < 0].sum())
    counts = np.zeros(limit+1, dtype=object)
    counts[0] = 1
    for rank in ranks:
        counts[rank:] += counts[:-rank]
    return min(1., 2*sum(counts)/2**len(ranks))


def inference(raw):
    import pandas as pd
    df = pd.read_csv(OUT/"tables"/"table4_5_paired_wilcoxon.csv")
    metrics = {"mean_speed", "jerk_rms", "travel_time", "accel_rms", "aborts", "lane_changes", "reward"}
    assert set(df.metric) == metrics and set(df.suite) == {"nominal", "shift"}
    assert len(df) == len(metrics)*10
    for (suite, metric), family in df.groupby(["suite", "metric"]):
        assert len(family) == 5 and set(family.baseline) == set(METHODS)-{OURS}
        wide = raw[raw.suite == suite].groupby(["regime", "key", "method"])[metric].mean().unstack()
        previous = 0.
        for i, row in enumerate(family.sort_values("p").itertuples()):
            x = (wide[OURS]-wide[row.baseline]).to_numpy()
            assert row.reference == OURS and len(x) == row.n and np.count_nonzero(x) == row.nonzero
            assert row.positive == np.count_nonzero(x > 0) and np.isclose(row.median, np.median(x))
            rng = np.random.default_rng(20261215)
            boot = np.concatenate([rng.choice(x, (500, len(x))).mean(axis=1) for _ in range(20)])
            np.testing.assert_allclose([row.mean, row.low, row.high], [x.mean(), *np.percentile(boot, [2.5, 97.5])],
                                       rtol=1e-12, atol=1e-13)
            p = exact_p(x)
            previous = max(previous, min(1., (5-i)*p))
            np.testing.assert_allclose([row.p, row.holm], [p, previous], rtol=1e-12, atol=0.)
    return len(df)


def causal_inference(raw):
    """Check each branch and the three-future block average at the base-seed level."""
    import pandas as pd
    df = pd.read_csv(OUT/"tables"/"table4_6_divergent_causal.csv")
    data = raw[raw.suite == "divergent"]
    metrics = ("mean_speed", "jerk_rms", "travel_time", "accel_rms", "aborts", "lane_changes", "reward")
    assert len(df) == 4*len(metrics)*2
    for branch in (*BRANCHES, "all"):
        part = data if branch == "all" else data[data.regime == branch]
        for metric in metrics:
            wide = part.groupby(["regime", "key", "method"])[metric].mean().groupby(
                ["key", "method"]).mean().unstack()
            family = df[(df.metric == metric) & (df.branch == branch)]
            assert len(family) == 2 and set(family.baseline) == {F, FROZEN}
            previous = 0.
            for i, row in enumerate(family.sort_values("p").itertuples()):
                delta = (wide[OURS]-wide[row.baseline]).to_numpy()
                assert row.n == len(delta) == 30 and row.episodes == (90 if branch == "all" else 30)
                assert row.positive == (delta > 0).sum() and row.nonzero == np.count_nonzero(delta)
                np.testing.assert_allclose([row.ours, row.comparator, row.mean, row.median],
                                           [wide[OURS].mean(), wide[row.baseline].mean(), delta.mean(),
                                            np.median(delta)], atol=1e-12)
                boot = np.random.default_rng(20261215).choice(delta, (10000, 30)).mean(axis=1)
                np.testing.assert_allclose([row.low, row.high], np.percentile(boot, [2.5, 97.5]), atol=1e-12)
                p = exact_p(delta)
                previous = max(previous, min(1., (2-i)*p))
                np.testing.assert_allclose([row.p, row.holm], [p, previous], rtol=1e-12, atol=0.)
    return len(df)


def check_prefix(raw):
    for key in range(7100, 7130):
        worlds = [Corridor(make_divergent_case(key, branch)) for branch in BRANCHES]
        assert all(w.history == worlds[0].history for w in worlds)
        w = worlds[0]
        assert 23. <= w.cars[2].car.s-w.ego.s-LENGTH <= 27.
    groups = raw[raw.suite == "divergent"].groupby(["key", "method", "learner"])
    assert len(groups) == 300
    for _, group in groups:
        prefixes, futures = set(), set()
        for file in group.file:
            with np.load(OUT/"traces"/file) as run:
                tr = run["trace"]
                assert tr[16, 0] == 8.
                # Row 16 holds incoming positions and velocities but also the new
                # traffic commands used strictly after t=8. Compare the states.
                columns = [0, 2, 3, *[k for k in range(11, tr.shape[1]) if (k-11)%4 != 3]]
                prefixes.add(tr[:16].tobytes()+tr[16, columns].tobytes()+run["actions"][:9].tobytes())
                futures.add(tr[17, columns].tobytes())
        assert len(prefixes) == 1 and len(futures) == 3
    return len(groups)


def check_pairing(raw, static_action):
    for _, group in raw.groupby(["suite", "regime", "key"]):
        initial, frozen, online = set(), {}, {}
        for row in group.itertuples():
            with np.load(OUT/"traces"/row.file) as run:
                first, u = run["trace"][0], run["actions"]
            # Exclude chosen accelerations. Compare every measured initial state.
            initial.add(first[[2, 3, 7, *[i for i in range(11, len(first)) if (i-11)%4 != 3]]].tobytes())
            if row.method == OURS:
                online[row.learner] = u[0].tobytes()
                assert (u != u[0]).any()
            elif row.method == FROZEN:
                frozen[row.learner] = u[0].tobytes()
            elif row.method == F:
                assert (u == static_action).all()
            elif row.method == C0:
                assert not u.any()
        assert len(initial) == 1 and online == frozen


def check_run(row):
    with np.load(OUT/"traces"/row["file"]) as run:
        tr, actions = run["trace"], run["actions"]
    assert np.isfinite(tr).all() and np.isfinite(actions).all()
    assert actions.shape == ((len(tr)+1)//2, 3) and abs(actions).max() <= 1.
    np.testing.assert_allclose(weights(actions).sum(axis=1), sum(BASE), atol=1e-14, rtol=0.)
    if row.get("method") == FROZEN:
        assert (actions == actions[0]).all()
    if "grid" in row:
        assert (actions == GRID[row["grid"]]).all()
    assert (tr[:, 0] == np.arange(len(tr))*CYCLE).all() and (tr[:-1, 1] == CYCLE).all()
    assert 0 < tr[-1, 1] <= CYCLE+1e-10 and abs(tr[0, 2]) < 1e-10 and tr[-1, 0] < 48.
    assert (tr[:, 4] >= -3.).all() and (tr[:, 4] <= 2.).all()
    assert np.isin(tr[:, 11::4], LANES).all() and (tr[:, 11::4] == tr[0, 11::4]).all()
    case = (make_divergent_case(row["key"], row["regime"]) if row["suite"] == "divergent" else
            make_case(row["regime"], row["key"], row["suite"] == "shift"))
    leaders = [14+4*c.vid for c in case.traffic if not c.driver]
    assert tr[:, leaders].min() >= -2.2 and tr[:, leaders].max() <= 1.8
    ego, box, others = replay(tr, subdivisions=20)
    for path in [ego, *(p for p, _ in others)]:
        assert path.v.min() >= -1e-8 and path.v.max() <= 35.+1e-8
        for field in path:
            assert np.max(abs(field[1:, 0]-field[:-1, -1])) < 1e-7
    for field in (box.y, box.heading):
        assert np.max(abs(field[1:, 0]-field[:-1, -1])) < 1e-7
    assert abs(ego.x[-1, -1]-ROAD) < 1e-6
    check = audit(ego, box, others)
    assert row["completion"] == 1
    assert (row["collisions"], row["gap_violations"], row["ttc_violations"]) == (
        int(check.collision), int(check.gap < GAP), int(check.ttc < TTC))
    dt, acc = tr[:, 1], tr[:, 4]
    jerk = np.diff(acc, prepend=0.)/CYCLE
    # Reconstruct the physical reward independently. Dense replay contains
    # every 50 ms sample, so a soft penalty is possible only below the buffers.
    v_mid = tr[:, 3] + .5*dt*acc
    reward = dt@((v_mid-DES)/4.-.65*jerk**2-.045*acc**2) + .35*(dt@acc)
    reward -= .005*np.sum(np.diff(actions, axis=0, prepend=np.zeros((1, 3)))**2)
    if check.gap < 8. or check.ttc < 3.2:
        for i in range(0, len(tr), 2):
            step = measure(tr[i:i+2], 1)
            reward -= sum(dt[i:i+2])*(.4*max(0., 8-step.gap)**2 + max(0., 3.2-step.ttc)**2)
    assert np.isclose(reward, row["reward"], rtol=1e-10, atol=1e-10), row["file"]
    computed = [check.gap, check.ttc, dt.sum(), ROAD/dt.sum(), np.sqrt(dt@(jerk**2)/dt.sum()),
                np.sqrt(dt@(acc**2)/dt.sum())]
    saved = [row[k] for k in ("min_gap", "min_ttc", "travel_time", "mean_speed", "jerk_rms", "accel_rms")]
    assert np.allclose(computed, saved, rtol=1e-10, atol=1e-10), row["file"]
    return check


def check_saved_policies(raw):
    """Replay an entire held-out episode per suite and seed with the portable archives."""
    from tools.chapter4.run_eval import actor, rollout
    count = 0
    for key in SEEDS:
        for suite, scenarios in SUITES.items():
            regime, scenario_key = scenarios[0]
            row = raw[(raw.suite == suite) & (raw.method == OURS) & (raw.learner == key)
                      & (raw.regime == regime) & (raw.key == scenario_key)].iloc[0]
            _, trace, actions = rollout(suite, scenarios[0], OURS, actor(key))
            with np.load(OUT/"traces"/row.file) as saved:
                np.testing.assert_array_equal(trace, saved["trace"])
                np.testing.assert_array_equal(actions, saved["actions"])
                for value, name in ((trace, "trace"), (actions, "actions")):
                    assert value.dtype == saved[name].dtype
                    assert value.tobytes() == saved[name].tobytes(), (key, suite, name)
            count += 1
    return count


def pareto_counts(raw, static):
    report = {}
    for suite, grid in static.groupby("suite"):
        points = grid.groupby("grid")[["mean_speed", "jerk_rms"]].mean()
        ours = raw[(raw.suite == suite) & (raw.method == OURS)]
        speed, jerk = ours.mean_speed.mean(), ours.jerk_rms.mean()
        v, j = points.mean_speed, points.jerk_rms
        ahead = (v >= speed) & (j <= jerk) & ((v > speed) | (j < jerk))
        behind = (v <= speed) & (j >= jerk) & ((v < speed) | (j > jerk))
        front = points.sort_values(["jerk_rms", "mean_speed"], ascending=[True, False])
        front = front[front.mean_speed > front.mean_speed.cummax().shift(fill_value=-np.inf)]
        interpolated = np.interp(jerk, front.jerk_rms, front.mean_speed)
        report[suite] = dict(mean_speed=speed, jerk_rms=jerk, dominated_by=points.index[ahead].tolist(),
                             dominates=points.index[behind].tolist(),
                             speed_minus_interpolated_front=speed-interpolated)
    return report


def main():
    import pandas as pd
    report = preflight()
    config = json.loads((DATA/"training.json").read_text())
    assert config["no_seed_selection"] and config["no_checkpoint_selection"]
    assert config["steps"] == [STEPS]*3 and config["seeds"] == list(SEEDS)
    dev = pd.read_csv(DATA/"development.csv")
    assert len(dev) == 28*32 and not dev.duplicated(["grid", "regime", "key"]).any()
    assert set(zip(dev.regime, dev.key)) == set(DEV) and set(dev.grid) == set(range(-1, 27))
    scores = dev.groupby("grid").mean(numeric_only=True)
    safe = scores.query("grid >= 0 and completion == 1 and collisions + gap_violations + ttc_violations == 0")
    assert safe.reward.idxmax() == config["static_index"]
    assert list(GRID[config["static_index"]]) == config["static_action"]
    for key in SEEDS:
        assert (OUT/"models"/f"ppo_{key}.zip").stat().st_size > 0
        curves = pd.read_csv(DATA/f"curve_{key}.csv")
        assert list(curves.steps) == list(range(4096, STEPS+1, 4096))
        assert (curves[list(REGIMES+BRANCHES)] > 0).all().all()
        panel = pd.read_csv(DATA/f"panel_{key}.csv")
        assert set(panel.steps) == set(range(0, STEPS+1, 8192))
        for _, group in panel.groupby("steps"):
            assert sorted(group.regime) == sorted(REGIMES+BRANCHES)
        history = pd.read_csv(DATA/f"dev_{key}.csv")
        assert set(history.steps) == set(range(0, STEPS+1, 8192))
        for _, g in history.groupby("steps"):
            assert len(g) == 32 and set(zip(g.regime, g.key)) == set(DEV)
    raw, static = [pd.read_csv(DATA/name) for name in ("metrics.csv", "grid.csv")]
    assert len(raw) == 2900 and len(static) == 5400
    for suite, scenarios in SUITES.items():
        sub = raw[raw.suite == suite]
        for method in METHODS:
            for learner in SEEDS if method in (FROZEN, OURS) else (-1,):
                group = sub[(sub.method == method) & (sub.learner == learner)]
                assert sorted(zip(group.regime, group.key)) == sorted(scenarios)
        if suite == "divergent":
            continue
        for index in range(len(GRID)):
            group = static[(static.suite == suite) & (static.grid == index)]
            assert sorted(zip(group.regime, group.key)) == sorted(scenarios)
            if index in (0, 26):
                match = sub[sub.method == C0]
                for name in ("mean_speed", "jerk_rms", "lane_changes", "min_gap", "min_ttc"):
                    assert np.array_equal(group[name], match[name]), (suite, index, name)
            if index in (13, config["static_index"]):
                match = sub[sub.method == (C0 if index == 13 else F)]
                for name in ("mean_speed", "jerk_rms", "reward"):
                    assert np.array_equal(group[name], match[name]), (suite, index, name)
    check_pairing(raw, config["static_action"])
    report.update(reproduced_policies=check_saved_policies(raw),
                  pareto=pareto_counts(raw, static), paired_tests=inference(raw),
                  causal_tests=causal_inference(raw), identical_prefixes=check_prefix(raw))
    jobs = raw.to_dict("records")+static.to_dict("records")
    filenames = {j["file"] for j in jobs}
    assert len(filenames) == len(jobs) == 8300
    assert filenames == {p.name for p in (OUT/"traces").glob("*.npz")}
    with ProcessPoolExecutor(max_workers=10) as pool:
        checks = list(pool.map(check_run, jobs, chunksize=12))
    report.update(traces=len(checks), interval_ms=DT*1000/20, min_gap=min(c.gap for c in checks),
                  min_ttc=min(c.ttc for c in checks), collisions=sum(int(c.collision) for c in checks),
                  gap_violations=sum(int(c.gap < GAP) for c in checks),
                  ttc_violations=sum(int(c.ttc < TTC) for c in checks))
    print(json.dumps(report, indent=2))
    assert all(c.safe for c in checks)
    (OUT/"qa"/"verification.json").write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
