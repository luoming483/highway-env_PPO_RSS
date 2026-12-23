"""Check saved evidence across Chapters 2–5 without training or driving a simulator.

Run from the repository root with python -m tools.thesis.verify_joint.
Success means that the archived evidence is consistent, not that every trial succeeded.
"""
from bisect import bisect_left
from itertools import combinations, product
import json

import numpy as np
import pandas as pd

from core.behavior import Belief, credible_belief, group_headways
from core.headway import THESIS_MODEL
from ppo.multilane_env import weights
from simulation.planning import highway as hw
from simulation.planning.model import GAP, TTC
from simulation.planning.world import FIELDS, measure
from tools.chapter2.validate_confidence import accepted
from tools.chapter3.run_experiment import cases
from tools.chapter3.unified_study import EDGES, LABELS
from tools.chapter4 import bridge
from tools.chapter4.run_eval import actor
from tools.chapter4.verify_bridge import check_training
from tools.chapter5 import robustness as rb
from tools.thesis import game, joint, support, transfer

OUT = joint.OUT
GRID = THESIS_MODEL.prior.headways


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def require(condition, context):
    if not condition:
        raise ValueError(context)


def close(actual, expected, context, tol=1.e-9):
    np.testing.assert_allclose(actual, expected, rtol=0., atol=tol, err_msg=str(context))


def keys(frame, fields, expected):
    actual = list(frame[fields].itertuples(index=False, name=None))
    expected = list(expected)
    require(len(actual) == len(expected) == len(set(actual)) and set(actual) == set(expected),
            f"Duplicate, missing or unexpected {fields} in {len(actual)} rows")


def compare(path, expected, index):
    """Compare a saved table with independently reconstructed columns, including every key."""
    actual = pd.read_csv(path)
    require(not actual.duplicated(index).any(), path)
    pd.testing.assert_frame_equal(actual[expected.columns].set_index(index).sort_index(),
                                  expected.set_index(index).sort_index(), check_dtype=False,
                                  check_exact=False, rtol=0., atol=1.e-9, obj=str(path))


def calibration():
    require(joint.verified_model() == THESIS_MODEL and GRID == (.7, .9, 1.1, 1.45, 1.85, 2.05),
            "Locked estimator or grid changed")
    result = {}
    for batch, seeds in joint.SEEDS.items():
        models = joint.finalists() if batch == "development" else ("shared", "calibrated", "thesis")
        laws = ("idm", "linear")
        def table(name):
            return pd.read_csv(OUT/f"{batch}_{name}.csv")
        totals, per_seed, bins, sets = map(table, ("summary", "per_seed", "bins", "support"))
        group = ["law", "model"]
        keys(totals, group, product(laws, models))
        keys(per_seed, group+["seed"], product(laws, models, seeds))
        require(per_seed.samples.eq(joint.checks.N).all(), batch)
        for frame in (per_seed, totals):
            require(frame.accepted.eq(frame.apply(accepted, axis=1)).all(), batch)
        fields = ["accuracy", "mean_confidence", "brier", "coverage85", "mean_set_size", "headway_mae"]
        for pair, row in totals.set_index(group).iterrows():
            parts, b, s = (d.groupby(group).get_group(pair) for d in (per_seed, bins, sets))
            require(row.samples == parts.samples.sum() == b["count"].sum() == s["count"].sum(), pair)
            close(row[fields].astype(float), parts[fields].mean(), pair)
            close([row.accuracy, row.mean_confidence, row.calibration_error, row.coverage85, row.mean_set_size],
                  [np.average(v, weights=w) for v, w in (
                      (b.accuracy, b["count"]), (b.confidence, b["count"]),
                      ((b.accuracy-b.confidence).abs(), b["count"]),
                      (s.frequency, s["count"]), (s["size"], s["count"]))], pair)
        if batch == "development":
            ranking = pd.read_csv(OUT/"ranking.csv").set_index("model")
            require(set(ranking.index) == set(models) and ranking.index.is_unique, "Finalists")
            baseline = totals[totals.model == "calibrated"].set_index("law")
            for model, row in ranking.iterrows():
                part = totals[totals.model == model].set_index("law").loc[baseline.index]
                eligible = (part.accepted.all() and (part.short_recall >= baseline.short_recall).all()
                            and row.game_short_recall >= .90 and row.game_accuracy >= .93
                            and row.game_coverage >= .99)
                require(row.eligible == eligible, model)
                close([row.mean_brier, row.worst_ece],
                      [(part.brier.sum()+row.game_brier)/3, part.calibration_error.max()], model)
            winner = ranking[ranking.eligible].sort_values(["mean_brier", "worst_ece"]).index[0]
            require(winner == read(joint.PROFILE)["winner"] and models[winner] == THESIS_MODEL, winner)
            result["winner"] = winner
        else:
            result["holdout"] = totals[totals.model == "thesis"][
                ["law", "samples", *fields, "calibration_error", "short_recall", "short_covered",
                 "accepted"]].to_dict("records")
            result["accepted_seed_law_pairs"] = per_seed[per_seed.model == "thesis"].accepted.sum()
    # Real traffic has no observed style labels. Only the aggregate prediction errors are archived.
    for name, field, sizes in (("following", "metric", {"speed": (10019, 1257), "displacement": (10019, 1257)}),
                               ("cutins", "source", {"us101": (198, 172), "hee": (366, 15)})):
        frame = pd.read_csv(OUT/f"{name}.csv")
        models = ["frozen_three", "paper", "shared", "calibrated", "thesis"]
        if name == "following":
            models += ["shared_prior", "calibrated_prior", "thesis_prior"]
        keys(frame, [field, "model"], product(sizes, models))
        for key, part in frame.groupby(field):
            n, clusters = sizes[key]
            require(part["events" if name == "cutins" else "windows"].eq(n).all()
                    and part["videos" if key == "hee" else "vehicles"].eq(clusters).all(), key)
            close(part.delta, part.mae-part.set_index("model").at["shared", "mae"], key)
            require((part.mae.ge(0) & part.delta.between(part.low, part.high)).all(), key)
        result[name] = [row.dropna().to_dict() for _, row in frame[frame.model == "thesis"].iterrows()]
    return result


def check_trials(data, scenarios):
    """Audit class assignment and the actual support using archived initial probabilities."""
    finished = data.status == "finished"
    safe = ~data.collision & data.gap.ge(GAP) & data.ttc.ge(TTC)
    require(data.finished.eq(finished).all() and data.success.eq(finished & data.completed & safe).all(),
            "Finish or safety flags")
    if "safe_finish" in data:
        require(data.safe_finish.eq(finished & safe).all() and data.early_stop.eq(~finished).all()
                and data.gap_fail.eq(data.gap < GAP).all() and data.ttc_fail.eq(data.ttc < TTC).all(),
                "Robustness safety flags")
    else:
        require(data.safe.eq(safe).all(), "Game safety flags")
    close(data["style"], data.seed.map({k: v[-1] for k, v in scenarios.items()}), "Latent styles")
    for row in data.itertuples():
        grid = Belief().headways if row.method == hw.OURS else GRID
        raw = Belief(grid, tuple(map(float, row.raw_p0.split("|"))))
        grouped = group_headways(raw)
        keep = credible_belief(grouped, .85).headways
        truth = bisect_left(EDGES, row.style)
        predicted = int(np.argmax(grouped.weights))
        require(row.regime == scenarios[row.seed][0] and row.label == LABELS[truth]
                and row.predicted == LABELS[predicted] and row.correct == (truth == predicted)
                and row.covered == (grouped.headways[truth] in keep)
                and row.n0 == len(keep) and tuple(map(float, row.h0.split("|"))) == keep
                and abs(sum(raw.weights)-1.) < 1.e-10 and min(raw.weights) >= 0., row.seed)
        if row.method == hw.THESIS_PRIOR:
            require(raw == THESIS_MODEL.prior, row.seed)
        if hasattr(row, "raw_h0"):
            require(tuple(map(float, row.raw_h0.split("|"))) == grid, row.seed)
            mass = sum(p for h, p in grouped.items() if h in keep)
            close([row.p_short, row.p_mid, row.p_long, row.mass0], [*grouped.weights, mass], row.seed)
        else:
            close(row.confidence, max(grouped.weights), row.seed)


def games(batch):
    scenarios = {case[1]: case for start in joint.STARTS[batch] for case in cases(40, start)}
    prefix = OUT/f"game_{batch}_"
    data = pd.read_csv(f"{prefix}trials.csv")
    keys(data, ["seed", "method"], product(scenarios, game.ESTIMATORS))
    check_trials(data, scenarios)
    matched = data.groupby("seed").finished.transform("all")
    require(data.all_finished.eq(matched).all(), batch)
    summary = data.assign(aborted=data.aborts.gt(0), speed=data.speed.where(matched),
                          jerk=data.jerk.where(matched)).groupby("method").agg(
        n=("seed", "size"), correct=("correct", "sum"), covered=("covered", "sum"), n0=("n0", "mean"),
        finished=("finished", "sum"), success=("success", "sum"), collisions=("collision", "sum"),
        abort_scenes=("aborted", "sum"), min_gap=("gap", "min"), min_ttc=("ttc", "min"),
        pairs=("all_finished", "sum"), speed=("speed", "mean"), jerk=("jerk", "mean")).reset_index()
    compare(f"{prefix}summary.csv", summary, ["method"])
    rows = []
    for baseline, method in combinations(game.ESTIMATORS, 2):
        a, b = (data[data.method == m].set_index("seed").sort_index() for m in (baseline, method))
        both = a.finished & b.finished
        rows.append(pd.DataFrame(dict(baseline=baseline, method=method, both_finished=both,
            intent_change=a.intent != b.intent, order_change=(a.order != b.order).where(both),
            base_correct=a.correct, new_correct=b.correct, base_success=a.success, new_success=b.success,
            delta_speed=(b.speed-a.speed).where(both), delta_jerk=(b.jerk-a.jerk).where(both))).reset_index())
    pairs = pd.concat(rows, ignore_index=True)
    compare(f"{prefix}paired.csv", pairs, ["baseline", "method", "seed"])
    changes = pairs.assign(gain=~pairs.base_correct & pairs.new_correct, loss=pairs.base_correct & ~pairs.new_correct
        ).groupby(["baseline", "method"]).agg(gained=("gain", "sum"), lost=("loss", "sum"),
        intent_changes=("intent_change", "sum"), order_changes=("order_change", "sum")).reset_index()
    compare(f"{prefix}changes.csv", changes, ["baseline", "method"])
    result = dict(scenarios=len(scenarios), trials=len(data), pairs=len(pairs), arms=summary.to_dict("records"),
                  versus_thesis=changes[changes.method == hw.THESIS].to_dict("records"))
    return result, data[data.method == hw.THESIS]


def coverage(reference):
    initial = support.score_support(reference)
    compare(OUT/"coverage_initial.csv", initial, ["threshold", "seed"])
    thresholds = initial.groupby("threshold").agg(n=("seed", "size"), included=("covered", "sum"),
        coverage=("covered", "mean"), mean_size=("count", "mean"), mean_mass=("mass", "mean")).reset_index()
    compare(OUT/"coverage_thresholds.csv", thresholds, ["threshold"])
    data = pd.read_csv(OUT/"coverage_trials.csv")
    keys(data, ["seed", "variant"], product(reference.seed, ("mean", "map", "c85", "c100")))
    ref = reference.set_index("seed")
    require(data.raw_p0.eq(data.seed.map(ref.raw_p0)).all(), "Coverage posterior")
    shared = list(data.columns.intersection(reference.columns))
    pd.testing.assert_frame_equal(data[data.variant == "c85"][shared].set_index("seed").sort_index(),
                                  ref[[k for k in shared if k != "seed"]].sort_index(), check_dtype=False)
    counts = initial.set_index(["seed", "threshold"])["count"]
    require(all(r.n0 == (counts[r.seed, int(r.variant[1:])] if r.variant.startswith("c") else 1)
                for r in data.itertuples()), "Support size")
    matched = data.groupby("seed").finished.transform("all")
    summary = data.assign(speed=data.speed.where(matched), jerk=data.jerk.where(matched), matched=matched,
        change=data.intent != data.seed.map(ref.intent), order_diff=(data.order != data.seed.map(ref.order)) & matched,
        aborted=data.aborts.gt(0)).groupby("variant").agg(
        n=("seed","size"), n0=("n0","mean"), success=("success","sum"), collisions=("collision","sum"),
        abort_scenes=("aborted","sum"), intent_changes=("change","sum"), order_changes=("order_diff","sum"),
        min_gap=("gap","min"), min_ttc=("ttc","min"), paired=("matched","sum"),
        speed=("speed","mean"), jerk=("jerk","mean")).reset_index()
    compare(OUT/"coverage_summary.csv", summary, ["variant"])
    return dict(trials=len(data), thresholds=thresholds.to_dict("records"), arms=summary.to_dict("records"))


def trained(root):
    config = bridge.policy_config(root, THESIS_MODEL)
    folder = root.parent/"trained/holdout"
    lock, audit = (read(folder/name) for name in ("profile.json", "verification.json"))
    suites = bridge.suites("holdout")
    require(lock["policy_training"] == "trained_six_point" and lock["cases"] == json.loads(json.dumps(suites))
            and all(lock[k] == config[k] for k in ("selected", "response", "policy_sha256",
                                                   "static_index", "static_action")), folder)
    require(audit["training"] == check_training(root, config) and audit["policy"] == "trained"
            and audit["batch"] == "holdout" and audit["reproduced"] == 9, "Existing training and replay audit")
    frame = pd.read_csv(folder/"metrics.csv")
    arms = [(bridge.C0, -1), (bridge.F, -1), *product((bridge.FROZEN, bridge.OURS), bridge.SEEDS)]
    keys(frame, ["suite", "regime", "key", "method", "learner"],
         ((s, r, k, m, i) for s in suites for (r, k), (m, i) in product(suites[s], arms)))
    require(frame.file.is_unique and set(frame.file) == {f.name for f in (folder/"traces").glob("*.npz")},
            "Chapter 4 traces")
    require(audit["episodes"] == len(frame) and audit["plans"] == frame.plans.sum()
            and audit["checked_responses"] == frame.response_queries.sum(), folder)
    failures = {k: frame[k].sum() for k in ("collisions", "gap_violations", "ttc_violations")}
    failures["unfinished"] = len(frame)-frame.completion.sum()
    require(audit["failures"] == failures and audit["safety_and_completion"] == (not any(failures.values()))
            and frame.gap_violations.eq(frame.min_gap < GAP).all()
            and frame.ttc_violations.eq(frame.min_ttc < TTC).all(), "Chapter 4 outcomes")
    summary = frame.groupby(["suite", "method"]).agg(
        episodes=("key","size"), completed=("completion","sum"), min_gap=("min_gap","min"),
        min_ttc=("min_ttc","min"), weight_changes=("weight_changes","sum"),
        **{k: (k, "mean") for k in bridge.METRICS[:-1]}).reset_index()
    compare(folder/"summary.csv", summary, ["suite", "method"])
    pairs = []
    for (suite, group), metric in product(frame.groupby("suite"), bridge.METRICS):
        online = group[group.method == bridge.OURS]
        means = group.groupby(["regime", "key", "method"])[metric].mean().unstack()
        if suite == "divergent":
            means = means.groupby("key").mean()
        for base in bridge.BASELINES:
            delta = (means[bridge.OURS]-means[base]).to_numpy()
            draws = np.random.default_rng(20261215).choice(delta, (10000, len(delta))).mean(axis=1)
            lo, hi = np.quantile(draws, [.025, .975])
            pairs.append(dict(suite=suite, baseline=base, metric=metric, episodes=len(online), n=len(delta),
                              changed_commands=online["max_accel_delta_vs_"+base].gt(1.e-8).sum(),
                              mean=delta.mean(), low=lo, high=hi))
    compare(folder/"paired.csv", pd.DataFrame(pairs), ["suite", "baseline", "metric"])
    return dict(existing_audit=audit, actor_sha256=config["policy_sha256"], static_action=config["static_action"],
                cases={s: len(v) for s, v in suites.items()}, comparisons=len(pairs),
                online=summary[summary.method == bridge.OURS].to_dict("records"),
                deltas=[p for p in pairs if p["metric"] in ("mean_speed", "jerk_rms")])


def robustness():
    folder = rb.OUT/hw.THESIS/"holdout_40"
    require(read(folder.parent/"protocol.json") == json.loads(json.dumps(rb.protocol(hw.THESIS))), folder)
    scenarios = {case[1]: case for case in cases(40, rb.STARTS["holdout"])}
    data = pd.read_csv(folder/"trials.csv")
    keys(data, [*rb.KEY, "method"], product(rb.CONDITIONS, rb.VARIANTS, scenarios, (hw.UNIFIED, hw.THESIS)))
    check_trials(data, scenarios)
    require(data.groupby(["seed", "condition", "method"]).raw_p0.nunique().eq(1).all(),
            "Robustness variants with different initial beliefs")
    old, new = (data[data.method == m].set_index(rb.KEY).sort_index() for m in (hw.UNIFIED, hw.THESIS))
    both = old.finished & new.finished
    pairs = pd.DataFrame(dict(both_finished=both, gained=new.safe_finish & ~old.safe_finish,
        lost=old.safe_finish & ~new.safe_finish, intent_changed=old.intent != new.intent,
        order_changed=(old.order != new.order).where(both),
        delta_speed=(new.speed-old.speed).where(both), delta_jerk=(new.jerk-old.jerk).where(both))).reset_index()
    compare(folder/"paired.csv", pairs, rb.KEY)
    for name, mask in (("stops", ~data.finished), ("failures", ~data.success)):
        compare(folder/f"{name}.csv", data[mask], [*rb.KEY, "method"])
    groups = ["condition", "variant", "method"]
    summary = data.groupby(groups).agg(
        trials=("seed","size"), collisions=("collision","sum"), early_stops=("early_stop","sum"),
        min_gap=("gap","min"), min_ttc=("ttc","min"), speed=("speed","mean"), jerk=("jerk","mean"),
        **{k: (k, "sum") for k in ["correct", "covered", "success", "finished", "completed",
                                    "safe_finish", "gap_fail", "ttc_fail"]}).reset_index()
    compare(folder/"summary.csv", summary, groups)
    arms = summary[summary.method == hw.THESIS]
    totals = arms.groupby("variant")[["trials", "success", "early_stops", "gap_fail", "ttc_fail",
                                      "collisions"]].sum().to_dict("index")
    return dict(scenarios=len(scenarios), trials=len(data), pairs=len(pairs), thesis_totals=totals,
                thesis_conditions=arms.to_dict("records"))


def trace(row, folder, root, fixed, physical):
    path = folder/row.folder
    suffix = "_dual" if row.condition == "filtered_delay" else ""
    name = f"{row.seed}_{hw.THESIS}{suffix}"
    file = path/(name+".csv" if physical else "trajectory.csv")
    df = pd.read_csv(file)
    require(tuple(df.columns) == tuple(FIELDS) and df.t.is_monotonic_increasing and
            df.t.is_unique and df.t.iloc[0] == 0 and df.x.iloc[-1] >= hw.ROAD-1.e-6, file)
    check = measure(df.to_numpy(), subdivisions=20)
    close([row.gap, row.ttc, row.speed, row.duration, row.jerk_interval],
          [check.gap, check.ttc, df.x.iloc[-1]/df.t.iloc[-1], df.t.iloc[-1],
           transfer.interval_jerk(df)], file, 1.e-6)
    complete = abs(df.y.iloc[-1]-hw.TARGET) < (.2 if physical else 1.e-6)
    contacts = row.sensor_contact_frames if physical else 0
    require(row.collision == check.collision and row.completed == complete and
            row.safe_finish == (row.status == "finished" and check.safe and not contacts)
            and row.success == (row.safe_finish and complete), file)
    if physical:
        c = pd.read_csv(path/(name+"_control.csv"))
        require(len(c) == row.ticks == len(df)-1 and c.frame.diff().dropna().eq(1).all()
                and c.throttle.between(0,1).all() and c.brake.between(0,1).all()
                and c.steer.abs().max() <= 1, file)
        close(c[["t","y","speed"]], df[["t","y","v"]].iloc[1:], file)
        close([row.rms_y, row.rms_speed, row.max_y],
              [np.sqrt(((c.y-c.ref_y)**2).mean()), np.sqrt(((c.speed-c.ref_speed)**2).mean()),
               (c.y-c.ref_y).abs().max()], file)
    log = read(path/"decisions.json")
    plans, actions = log["decisions"], log["actions"]
    require(row.plans == len(plans) and row.actions == len(actions) == (len(plans)+1)//2
            and row.aborts == sum(p["abort"] for p in plans), path)
    action = fixed if row.mode == "fixed" else np.zeros(3)
    for i, step in enumerate(plans):
        act = actions[i//2]
        raw = Belief(GRID, tuple(step["posterior"]))
        grouped = group_headways(raw)
        close(grouped.weights, step["classes"], path)
        require(credible_belief(grouped, .85).headways == tuple(step["support"])
                and step["t"] == i/2 and act["t"] == i//2 and act["mode"] == row.mode
                and act["learner"] == row.learner, path)
        if i%2 == 0:
            infer = row.mode == "online" or (row.mode == "frozen" and i == 0)
            require(act["inferred"] == infer and len(act["obs"]) == 18, path)
            if infer:
                action = actor(row.learner, root)(np.asarray(act["obs"], dtype=np.float32))
            if act["posterior_used"]:
                close(act["obs"][14], raw.mean/2, path, 1.e-6)
            close(act["action"], action, path, 1.e-6)
            close(act["weights"], weights(act["action"]), path)
        close(step["weights"], act["weights"], path)
    require(row.weight_changes == sum(a["weights"] != b["weights"] for a,b in zip(actions,actions[1:]))
            and row.posterior_inputs == sum(a["inferred"] and a["posterior_used"] for a in actions), path)


def paired_transfer(root):
    protocol = json.loads(json.dumps(transfer.protocol(root)))
    jobs, settings, arms = transfer.conditions("holdout")
    frames, result = [], {}
    for platform in ("numerical", "carla"):
        folder = OUT/platform/"holdout"
        require(read(folder/"verified_protocol.json") == read(folder.parent/"protocol.json") == protocol, folder)
        data = pd.read_csv(folder/"trials.csv")
        keys(data, ["seed","condition","mode","learner"],
             ((j[1],c,m,l) for j,c,(m,l) in product(jobs,settings,arms)))
        require(data.folder.is_unique and data.method.eq(hw.THESIS).all(), folder)
        physical = platform == "carla"
        for row in data.itertuples():
            require(row.folder == f"{row.seed}_{row.condition}_{row.mode}_{row.learner}", row.folder)
            trace(row, folder, root, protocol["static_action"], physical)
        matched = data.groupby(["seed","condition"]).success.transform("all")
        summary = data.assign(v=data.speed.where(matched), j=data.jerk_interval.where(matched)).groupby(
            ["condition","mode"]).agg(trials=("seed","size"), cases=("seed","nunique"), success=("success","sum"),
            collisions=("collision","sum"), aborts=("aborts","sum"), gap_min=("gap","min"), ttc_min=("ttc","min"),
            matched=("v","count"), speed=("v","mean"), jerk=("j","mean"), weight_changes=("weight_changes","sum")
            ).reset_index()
        compare(folder/"summary.csv", summary, ["condition","mode"])
        online = data[data["mode"] == "online"]
        stats = dict(trials=len(data), scenarios=data.seed.nunique(), successes=data.success.sum(),
                     min_gap=data.gap.min(), min_ttc=data.ttc.min(), online_inputs=online.posterior_inputs.sum(),
                     online_changes=online.weight_changes.sum(), abort_trials=data.loc[data.aborts>0,"folder"].tolist(),
                     summary=summary.to_dict("records"))
        if physical:
            stats.update(server=read(folder/"server.json"), contacts=data.sensor_contact_frames.sum(),
                         rms_y=online.rms_y.mean(), rms_speed=online.rms_speed.mean(), max_y=online.max_y.max())
        result[platform] = stats
        frames.append(data.set_index("folder").sort_index())
    diff = frames[0].order != frames[1].order
    result.update(pairs=len(diff), order_changes=diff.index[diff].tolist())
    return result


def main():
    root = transfer.policy_root()
    results = {"calibration":calibration()}
    for batch in ("development", "holdout"):
        results["game_"+batch], reference = games(batch)
    results.update(coverage=coverage(reference), training=trained(root), robustness=robustness(),
                   transfer=paired_transfer(root))
    target = OUT/"verification.json"
    target.write_text(json.dumps(results, ensure_ascii=False, allow_nan=False, indent=2,
                                 default=lambda x:x.item()), encoding="utf8")
    print("Verified", target)


if __name__ == "__main__":
    main()
