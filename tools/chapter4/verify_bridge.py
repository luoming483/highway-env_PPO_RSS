"""Verify the isolated Chapter 4 training archive, solver inputs and paired replays.

python -m tools.chapter4.verify_bridge --profile thesis --policy trained --batch holdout
python -m tools.chapter4.verify_bridge --profile shared --policy archived --batch smoke
"""
import argparse
from dataclasses import asdict
import json

from tools.chapter4.bridge import (
    BASELINES, BRANCHES, C0, F, FROZEN, GRID, METRICS, OURS, QUERY_FIELDS, REGIMES, SEEDS,
    STEPS, actor, calibration, locations, model_hashes, np, policy_config, resolve_profile,
    rollout, suites, weights,
)
from tools.chapter4.common import DEV
from core.behavior import Belief, credible_belief, group_headways
from simulation.planning.multilane import CYCLE, GAP, ROAD, TTC, CorridorLog, measure
import pandas as pd


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_training(root, config):
    data = root/"data"
    grid = pd.read_csv(data/"development.csv")
    expected = {(name, key, index) for name, key in DEV for index in range(-1, len(GRID))}
    require(len(grid) == len(expected) and set(zip(grid.regime, grid.key, grid.grid)) == expected,
            "Incomplete development grid")
    scores = grid.groupby("grid").mean(numeric_only=True)
    candidates = scores.query("grid >= 0 and completion == 1 and collisions + gap_violations + ttc_violations == 0")
    require(config["static_index"] == candidates.reward.idxmax(), "Static action selection differs")
    for seed in SEEDS:
        curves = pd.read_csv(data/f"curve_{seed}.csv")
        np.testing.assert_array_equal(curves.steps, np.arange(4096, STEPS+1, 4096))
        require((curves[list(REGIMES+BRANCHES)] > 0).all().all(), "Unobserved training regime")
        panel = pd.read_csv(data/f"panel_{seed}.csv")
        dev = pd.read_csv(data/f"dev_{seed}.csv")
        points = range(0, STEPS+1, 8192)
        require(len(dev) == len(points)*len(DEV) and len(panel) == len(points)*len(REGIMES+BRANCHES),
                "Unexpected number of validation episodes")
        for step in points:
            part = dev[dev.steps == step]
            require(set(zip(part.regime, part.key)) == set(DEV), "Missing validation cases")
            require(set(panel[panel.steps == step].regime) == set(REGIMES+BRANCHES), "Missing training cases")
    return dict(learners=len(SEEDS), steps=STEPS, grid_episodes=len(grid),
                validation_episodes_per_learner=len(dev), static_index=config["static_index"])


def check_trace(row, trace, actions, plans, queries, estimator, static):
    require(len(trace) > 0 and len(actions) == (len(trace)+1)//2, row.file)
    require(np.isfinite(actions).all() and (abs(actions) <= 1.).all(), row.file)
    require(len(plans) == row.plans and len(queries) == row.response_queries, row.file)
    if row.method == C0:
        np.testing.assert_array_equal(actions, np.zeros_like(actions))
    elif row.method == F:
        np.testing.assert_array_equal(actions, np.tile(GRID[static], (len(actions), 1)))
    elif row.method == FROZEN:
        np.testing.assert_array_equal(actions, np.tile(actions[0], (len(actions), 1)))
    time, first = np.unique(plans[:, 0], return_index=True)
    np.testing.assert_array_equal(time, trace[:, 0])
    np.testing.assert_array_equal(time, np.arange(len(trace))*CYCLE)
    np.testing.assert_allclose(plans[:, 1:], weights(actions)[np.searchsorted(time, plans[:, 0])//2],
                               atol=1.e-12, rtol=0.)
    actual = plans[first, 1:]
    np.testing.assert_allclose(actual.mean(axis=0), [row.speed_weight, row.accel_weight, row.jerk_weight])
    require((abs(np.diff(actual, axis=0)).max(axis=1) > 1.e-8).sum() == row.weight_changes, row.file)
    require(queries.shape == (row.response_queries, len(QUERY_FIELDS)), row.file)
    for query in queries:
        t, vid = query[:2]
        require(t in time and vid == int(vid) and 0 <= vid < (trace.shape[1]-11)//4, row.file)
        state = trace[int(t/CYCLE)]
        require(state[12+4*int(vid)] < state[2], "A car ahead was queried as a follower")
        q = group_headways(Belief(estimator.prior.headways, tuple(query[2:8])))
        kept = dict(credible_belief(q, .85).items())
        np.testing.assert_allclose(query[8:], [kept.get(h, 0.) for h in q.headways], atol=1.e-12, rtol=0.)
    check = measure(trace, subdivisions=20)
    np.testing.assert_allclose([row.min_gap, row.min_ttc], [check.gap, check.ttc], rtol=1.e-10)
    require((row.collisions, row.gap_violations, row.ttc_violations) ==
            (check.collision, check.gap < GAP, check.ttc < TTC), row.file)
    dt, a = trace[:, 1], trace[:, 4]
    end = trace[-1, 2] + dt[-1]*(trace[-1, 3]+.5*dt[-1]*a[-1])
    require(row.completion == (end >= ROAD-1.e-7), row.file)
    np.testing.assert_allclose([row.travel_time, row.mean_speed, row.jerk_rms, row.accel_rms],
                               [dt.sum(), end/dt.sum(), np.sqrt(np.average((np.diff(a, prepend=0.)/CYCLE)**2,
                                                                         weights=dt)),
                                np.sqrt(np.average(a*a, weights=dt))], atol=1.e-10, rtol=0.)


def check_pairing(frame, directory):
    summary = pd.read_csv(directory/"summary.csv").set_index(["suite", "method"])
    require(summary.index.is_unique and len(summary) == frame.suite.nunique()*(len(BASELINES)+1),
            "Incomplete suite summaries")
    for key, trials in frame.groupby(["suite", "method"]):
        result = summary.loc[key]
        require(result.episodes == len(trials) and result.completed == trials.completion.sum(),
                "Incorrect summary completion counts")
        for name in ("collisions", "gap_violations", "ttc_violations", "aborts", "fallbacks",
                     "response_queries", "weight_changes"):
            require(result[name] == trials[name].sum(), f"Unmatched summary count for {name}")
        for name in ("min_gap", "min_ttc"):
            np.testing.assert_allclose(result[name], trials[name].min(), atol=1.e-10)
        for name in (*METRICS[:-1], "speed_weight", "accel_weight", "jerk_weight"):
            np.testing.assert_allclose(result[name], trials[name].mean(), atol=1.e-10)
    metrics = pd.read_csv(directory/"paired.csv").set_index(["suite", "metric", "baseline"])
    expected = len(frame.suite.unique())*len(METRICS)*len(BASELINES)
    require(len(metrics) == expected and metrics.index.is_unique, "Unexpected comparison count")
    for suite, group in frame.groupby("suite"):
        online = group[group.method == OURS]
        for metric in METRICS:
            wide = group.groupby(["regime", "key", "method"])[metric].mean().unstack()
            if suite == "divergent":
                wide = wide.groupby("key").mean()
            for base in BASELINES:
                row = metrics.loc[suite, metric, base]
                delta = (wide[OURS]-wide[base]).to_numpy()
                rng = np.random.default_rng(20261215)
                values = np.concatenate([rng.choice(delta, (500, len(delta))).mean(axis=1) for _ in range(20)])
                np.testing.assert_allclose([row["mean"], row.low, row.high],
                                           [delta.mean(), *np.percentile(values, [2.5, 97.5])], atol=1.e-10)
                require(row.n == len(delta) and row.episodes == len(online) and row.changed_commands ==
                        (online["max_accel_delta_vs_"+base] > 1.e-8).sum(), "Unpaired control comparison")


def verify(key, estimator, policy, batch):
    root, directory = locations(key, policy, batch)
    config = policy_config(root, estimator)
    training = check_training(root, config)
    lock = json.loads((directory/"profile.json").read_text(encoding="utf8"))
    cases = suites(batch)
    expected_policy = "trained_six_point" if policy == "trained" else "archived_three_point"
    require(lock["policy_training"] == expected_policy and lock["static_action"] == config["static_action"] and
            lock["selected"] == json.loads(json.dumps(asdict(estimator))) and
            lock["policy_sha256"] == model_hashes(root) and lock["response"] == calibration()["fit"] and
            lock["static_index"] == config["static_index"] and lock["cases"] == json.loads(json.dumps(cases)),
            "Evaluation differs from locked policy, scenarios or profile")
    frame = pd.read_csv(directory/"metrics.csv")
    expected = {(s, regime, n, m, k) for s, items in cases.items() for regime, n in items
                for m in (*BASELINES, OURS) for k in (SEEDS if m in (FROZEN, OURS) else (-1,))}
    require(len(frame) == len(expected) and set(zip(frame.suite, frame.regime, frame.key,
            frame.method, frame.learner)) == expected, "Missing or duplicate episode")
    reproduced = 0
    for (suite, regime, n), group in frame.groupby(["suite", "regime", "key"]):
        runs = {}
        for row in group.itertuples():
            require(row.file == f"{suite}_{regime}_{n}_{row.method}_{row.learner}.npz", row.file)
            with np.load(directory/"traces"/row.file, allow_pickle=False) as data:
                trace, actions = data["trace"], data["actions"]
                check_trace(row, trace, actions, data["plans"], data["queries"], estimator, config["static_index"])
                runs[row.method, row.learner] = trace, actions
                if row.method == OURS and (regime, n) == cases[suite][0]:
                    log = CorridorLog()
                    _, new, controls = rollout(suite, (regime, n), OURS, actor(row.learner, root),
                                               estimator=estimator, log=log)
                    np.testing.assert_allclose(new, trace, atol=1.e-9, rtol=0.)
                    np.testing.assert_array_equal(controls, actions)
                    np.testing.assert_array_equal(log.plans, data["plans"])
                    reproduced += 1
        for seed in SEEDS:
            trace, actions = runs[OURS, seed]
            np.testing.assert_array_equal(actions[0], runs[FROZEN, seed][1][0])
            record = group[(group.method == OURS) & (group.learner == seed)].iloc[0]
            for base in BASELINES:
                other = runs[base, seed if base == FROZEN else -1][0]
                count = min(len(trace), len(other))
                diff = abs(trace[:count, 4]-other[:count, 4]).max()
                np.testing.assert_allclose(record["max_accel_delta_vs_"+base], diff, atol=1.e-12)
    check_pairing(frame, directory)
    failures = {k: int(frame[k].sum()) for k in ("collisions", "gap_violations", "ttc_violations")}
    failures["unfinished"] = int((frame.completion == 0).sum())
    report = dict(batch=batch, policy=policy, training=training, episodes=len(frame),
                  plans=int(frame.plans.sum()), checked_responses=int(frame.response_queries.sum()),
                  reproduced=reproduced, failures=failures, safety_and_completion=not any(failures.values()))
    (directory/"verification.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", required=True, choices=("smoke", "development", "holdout"))
    parser.add_argument("--profile", default="thesis")
    parser.add_argument("--policy", choices=("archived", "trained"), default="trained")
    args = parser.parse_args()
    print(json.dumps(verify(*resolve_profile(args.profile), args.policy, args.batch), indent=2))


if __name__ == "__main__":
    main()
