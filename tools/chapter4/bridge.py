"""Replay Chapter 4 policies with the same six-point inference used in Chapters 2 and 3.

python -m tools.chapter4.bridge --batch smoke --profile shared --workers 2
python -m tools.chapter4.bridge --batch development --profile calibrated
python -m tools.chapter4.bridge --batch holdout --policy trained --profile thesis

Profiles may be names, a JSON model, or a lock file containing 'selected'.
The archived policies were trained with the original three-point inference.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

from tools.chapter4.common import (BRANCHES, C0, F, FROZEN, GRID, OURS, OUT, REGIMES,
                                   SEEDS, STEPS, np, product, rollout)
from tools.chapter4.run_eval import actor
from core.behavior import credible_belief, group_headways
from core.headway import RECALIBRATED_MODEL, SHARED, THESIS_MODEL
from ppo.multilane_env import weights
from simulation.planning.calibrated import calibration
from simulation.planning.multilane import BASE, GAP, TTC, CorridorLog, measure

DEST = OUT.parent / "chapter4_bridge"
PROFILES = {"shared": SHARED, "calibrated": RECALIBRATED_MODEL}
BASELINES = (C0, F, FROZEN)
METRICS = ("mean_speed", "jerk_rms", "accel_rms", "travel_time", "reward", "lane_changes", "aborts")
QUERY_FIELDS = ("t", "vid", "p1", "p2", "p3", "p4", "p5", "p6", "kept_short", "kept_mid", "kept_long")


def resolve_profile(name):
    if name in PROFILES:
        return name, PROFILES[name]
    if name == "thesis":
        model = THESIS_MODEL
    else:
        from tools.chapter2.unified_validation import archived_model
        data = json.loads(Path(name).read_text(encoding="utf8"))
        model = archived_model(data.get("selected", data))
    if model.prior.headways != SHARED.prior.headways:
        raise ValueError("This study requires the locked six headway points")
    key = sha256(json.dumps(asdict(model), sort_keys=True).encode()).hexdigest()[:12]
    return "profile_"+key, model


def model_hashes(root, seeds=SEEDS):
    return {str(k): sha256((root/"models"/f"ppo_{k}.zip").read_bytes()).hexdigest() for k in seeds}


def locations(key, policy, batch):
    if policy == "archived":
        return OUT, DEST/key/batch
    if policy == "trained":
        return DEST/key/"training", DEST/key/"trained"/batch
    raise ValueError(policy)


def policy_config(root, estimator):
    config = json.loads((root/"data"/"training.json").read_text(encoding="utf8"))
    static = config["static_index"]
    if (config["seeds"] != list(SEEDS) or config["steps"] != [STEPS]*len(SEEDS)
            or not config["no_checkpoint_selection"] or not config["no_seed_selection"]
            or not 0 <= static < len(GRID) or tuple(config["static_action"]) != GRID[static]):
        raise ValueError("Training protocol mismatch")
    if root != OUT and (config["selected"] != json.loads(json.dumps(asdict(estimator)))
                        or config["response"] != calibration()["fit"]
                        or config["policy_sha256"] != model_hashes(root)):
        raise ValueError("The trained actors, estimator or response no longer match the training record")
    return config


def suites(batch):
    if batch == "holdout":
        ranges = (range(8100, 8130), range(9100, 9120), range(10100, 10130))
    elif batch in ("smoke", "development"):
        size = 1 if batch == "smoke" else 8
        ranges = tuple(range(start, start+size) for start in (4100, 4200, 4300))
    else:
        raise ValueError(batch)
    return {"nominal": list(product(REGIMES, ranges[0])),
            "shift": list(product(REGIMES, ranges[1])),
            "divergent": list(product(BRANCHES, ranges[2]))}


def audit_episode(estimator, trace, actions, log):
    """Check every actual solve, including extra solves when a lane change aborts."""
    plans = np.asarray(log.plans)
    time, first, inverse = np.unique(plans[:, 0], return_index=True, return_inverse=True)
    np.testing.assert_array_equal(time, trace[:, 0])
    if len(actions) != (len(trace)+1)//2:
        raise ValueError("A policy step must span two planning cycles except at the finish")
    expected = np.repeat(weights(actions), 2, axis=0)[:len(trace)]
    np.testing.assert_allclose(plans[:, 1:], expected[inverse], rtol=0., atol=1.e-12)
    actual = plans[first, 1:]
    np.testing.assert_allclose(actual.sum(axis=1), sum(BASE), atol=1.e-12, rtol=0.)
    queries = []
    for (t, vid), (raw, kept) in log.responses.items():
        grouped = group_headways(raw)
        if raw.headways != estimator.prior.headways or kept != credible_belief(grouped, .85):
            raise ValueError("The game must group six nodes before retaining response classes")
        retained = dict(kept.items())
        queries.append([t, vid, *raw.weights, *(retained.get(h, 0.) for h in grouped.headways)])
    queries = np.asarray(queries).reshape(-1, len(QUERY_FIELDS))
    check = measure(trace, subdivisions=20)
    stats = dict(min_gap=check.gap, min_ttc=check.ttc, collisions=int(check.collision),
                 gap_violations=int(check.gap < GAP), ttc_violations=int(check.ttc < TTC),
                 plans=len(plans), response_queries=len(queries),
                 weight_changes=int((np.abs(np.diff(actual, axis=0)).max(axis=1) > 1.e-8).sum()),
                 **dict(zip(("speed_weight", "accel_weight", "jerk_weight"), actual.mean(axis=0))))
    return stats, plans, queries


def paired_job(job):
    suite, scenario, estimator, static, directory, root = job
    regime, key = scenario
    rows, runs = [], {}
    # Run each learned policy and its own first-observation control on the same case.
    pairs = [(C0, -1), (F, -1)] + list(product((FROZEN, OURS), SEEDS))
    for method, learner in pairs:
        policy = actor(learner, root) if learner >= 0 else GRID[static] if method == F else None
        log = CorridorLog()
        result, trace, actions = rollout(suite, scenario, method, policy, estimator=estimator, log=log)
        audit, plans, queries = audit_episode(estimator, trace, actions, log)
        result.update(audit)
        if method != OURS and result["weight_changes"]:
            raise ValueError("Weights changed within a fixed-policy episode")
        if method == OURS:
            for base in BASELINES:
                other, controls = runs[base, learner if base == FROZEN else -1]
                np.testing.assert_array_equal(trace[0, 2:4], other[0, 2:4])
                np.testing.assert_array_equal(trace[0, 11:].reshape(-1, 4)[:, :3],
                                              other[0, 11:].reshape(-1, 4)[:, :3])
                if base == FROZEN:
                    np.testing.assert_array_equal(actions[0], controls[0])
                count = min(len(trace), len(other))
                # Compare the commands on common decision times, not interpolated positions.
                diff = abs(trace[:count, 4]-other[:count, 4])
                result["max_accel_delta_vs_"+base] = float(diff.max())
        runs[method, learner] = trace, actions
        file = f"{suite}_{regime}_{key}_{method}_{learner}.npz"
        np.savez_compressed(directory/"traces"/file, trace=trace, actions=actions, plans=plans, queries=queries)
        rows.append(dict(suite=suite, regime=regime, key=key, method=method, learner=learner,
                         file=file, **result))
    return rows


def report(frame, directory):
    from tools.chapter4.make_figures import comparison
    import pandas as pd
    index = ["suite", "regime", "key"]
    if frame.duplicated(index+["method", "learner"]).any():
        raise ValueError("Duplicate policy evaluation")
    grouped = frame.groupby(index+["method"]).size().unstack()
    if not all(grouped[m].eq(len(SEEDS) if m in (FROZEN, OURS) else 1).all()
               for m in (*BASELINES, OURS)):
        raise ValueError("Incomplete paired evaluations")
    summary = frame.groupby(["suite", "method"]).agg(
        episodes=("completion", "size"), completed=("completion", "sum"),
        collisions=("collisions", "sum"), gap_violations=("gap_violations", "sum"),
        ttc_violations=("ttc_violations", "sum"), min_gap=("min_gap", "min"), min_ttc=("min_ttc", "min"),
        aborts=("aborts", "sum"), fallbacks=("fallbacks", "sum"),
        response_queries=("response_queries", "sum"), weight_changes=("weight_changes", "sum"),
        **{k: (k, "mean") for k in (*METRICS[:-1], "speed_weight", "accel_weight", "jerk_weight")})
    summary.to_csv(directory/"summary.csv")
    frame.to_csv(directory/"metrics.csv", index=False)
    # Give every learner equal weight in each initial state. The three possible
    # futures of a common initial state are one block for paired resampling.
    paired = []
    for suite, group in frame.groupby("suite"):
        online = group[group.method == OURS]
        for metric in METRICS:
            wide = group.groupby(["regime", "key", "method"])[metric].mean().unstack()
            if suite == "divergent":
                wide = wide.groupby("key").mean()
            for base in BASELINES:
                stats = comparison(wide, base, metric)
                paired.append(dict(suite=suite, episodes=len(online),
                                   changed_commands=int((online["max_accel_delta_vs_"+base] > 1.e-8).sum()),
                                   **{k: stats[k] for k in ("baseline", "metric", "n", "mean", "low", "high")}))
    pd.DataFrame(paired).to_csv(directory/"paired.csv", index=False)
    print(summary[["episodes", "completed", "collisions", "gap_violations", "ttc_violations",
                   "mean_speed", "jerk_rms", "weight_changes"]].round(5).to_string())


def main():
    import pandas as pd
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", required=True, choices=("smoke", "development", "holdout"))
    parser.add_argument("--profile", default="shared")
    parser.add_argument("--policy", choices=("archived", "trained"), default="archived")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    key, estimator = resolve_profile(args.profile)
    root, directory = locations(key, args.policy, args.batch)
    config = policy_config(root, estimator)
    static = config["static_index"]
    cases = suites(args.batch)
    (directory/"traces").mkdir(exist_ok=True, parents=True)
    profile = dict(selected=asdict(estimator), cases=cases, static_index=static, static_action=GRID[static],
                   policy_training="archived_three_point" if root == OUT else "trained_six_point",
                   response=calibration()["fit"], policy_sha256=model_hashes(root), query_fields=QUERY_FIELDS,
                   plan_fields=("t", "speed_weight", "accel_weight", "jerk_weight"))
    lock = directory/"profile.json"
    content = json.dumps(profile, indent=2)
    if lock.exists() and lock.read_text(encoding="utf8") != content:
        raise ValueError("Existing results belong to another model or set of cases")
    lock.write_text(content, encoding="utf8")
    jobs = [(s, scenario, estimator, static, directory, root) for s, items in cases.items() for scenario in items]
    print(directory, len(jobs), "paired scenarios", flush=True)
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [row for group in pool.map(paired_job, jobs) for row in group]
    report(pd.DataFrame(rows), directory)


if __name__ == "__main__":
    main()
