"""Matched two-lane trials on the numerical plant and a private CARLA Town04 server.

The same traffic, action bounds, three trained actors and replayed measurement
draws are used in both environments. The CARLA vehicles are controlled by
throttle, brake and steering. Position teleports are never used during scoring.
"""
import argparse
from dataclasses import asdict
import json

import numpy as np
import pandas as pd

from core.behavior import credible_belief, group_headways
from core.headway import THESIS_MODEL
from ppo.multilane_env import weights
from simulation.planning import highway as hw
from simulation.planning.calibrated import calibration
from simulation.planning.model import DT, GAP, TTC
from simulation.planning.robustness import CONDITIONS, Trial
from simulation.planning.world import FIELDS, measure
from tools.chapter3.run_experiment import cases
from tools.chapter4.bridge import DEST, SEEDS, policy_config, resolve_profile
from tools.chapter5.corridor_policy import CorridorPolicy
from tools.extension import carla_trial
from tools.extension.validation import DUAL
from tools.thesis.joint import OUT, PROFILE, verified_model


def conditions(batch):
    # Full-factor holdout. The small demonstration is never pooled with it.
    if batch == "holdout":
        arms = [("base", -1), ("fixed", -1)]
        arms += [(mode, k) for k in SEEDS for mode in ("frozen", "online")]
        return list(cases(2, 2910000)), ("nominal", "filtered_delay"), arms
    if batch == "showcase":
        return [next(c for c in cases(3, 50000) if c[1] == 60002)], ("nominal",), [("online", 0)]
    if batch == "development":
        return [next(cases(1, 50000))], ("nominal", "filtered_delay"), [("fixed", -1), ("online", 0)]
    raise ValueError(batch)


def policy_root():
    key, model = resolve_profile(str(PROFILE))
    if verified_model() != THESIS_MODEL or model != THESIS_MODEL:
        raise ValueError("Chapters 2 to 5 must use the same estimator")
    return DEST/key/"training"


def protocol(root):
    config = policy_config(root, THESIS_MODEL)
    jobs, settings, arms = conditions("holdout")
    return dict(actors=config["policy_sha256"], static_action=config["static_action"],
                model=asdict(THESIS_MODEL), response=config["response"], dt=DT, road_m=hw.ROAD,
                gap=GAP, ttc=TTC, subdivisions=20, conditions=settings,
                filtered_delay=asdict(CONDITIONS["filtered_delay"]), compensation=asdict(DUAL),
                arms=arms, scenarios=jobs)


def interval_jerk(rows):
    """RMS difference of accelerations inferred from complete 0.5 s speed intervals."""
    samples = np.asarray(rows)
    times = np.arange(0, int(np.floor(samples[-1, 0]*2+1e-8))+1)*.5
    if len(times) < 3:
        return np.nan
    speeds = np.interp(times, samples[:, 0], samples[:, 2])
    return float(np.sqrt(np.mean((np.diff(speeds, n=2)/.25)**2)))


def numerical(case, condition, policy, out, logs, events):
    history = hw.warmup(*case[2:])
    delayed = condition == "filtered_delay"
    trial = Trial(case[1], CONDITIONS["filtered_delay"], case[2]) if delayed else None
    result, rows = hw.run(history, case[-1], hw.THESIS, calibration(), experiment=trial,
                          refinement=DUAL if delayed else None, cost_policy=policy,
                          plan_log=logs, events=events)
    check = measure(rows, subdivisions=20)
    pd.DataFrame(rows, columns=FIELDS).to_csv(out/"trajectory.csv", index=False)
    return dict(seed=case[1], method=hw.THESIS, status=result["status"], completed=result["completed"],
                safe_finish=result["status"] == "finished" and check.safe, order=result["order"],
                aborts=result["aborts"], duration=result["time"], speed=result["speed"],
                jerk=result["jerk"], jerk_interval=interval_jerk(rows),
                gap=check.gap, ttc=check.ttc, collision=check.collision)


def log_decisions(logs, events, policy, out):
    if not logs or len(events) != len(logs) or len(policy.records) != (len(logs)+1)//2:
        raise ValueError("Missing planning or policy steps")
    records = []
    for i, (entry, event) in enumerate(zip(logs, events, strict=True)):
        t, belief, support, maneuver, order, onset, elapsed = entry
        act = policy.records[i//2]
        if (belief.headways != THESIS_MODEL.prior.headways or t != i*.5 or act["t"] != i//2 or event["t"] != t
                or support != credible_belief(group_headways(belief), .85)):
            raise ValueError("Disconnected posterior, support or timing")
        np.testing.assert_allclose(act["weights"], weights(act["action"]), rtol=0., atol=1.e-12)
        if act["mode"] != "online" and act["weights"] != policy.records[0]["weights"]:
            raise ValueError("A constant policy changed weights")
        if act["posterior_used"] and i%2 == 0:
            np.testing.assert_allclose(act["obs"][14], belief.mean/2, atol=1e-6, rtol=0)
        records.append(dict(**event, posterior=belief.weights, classes=group_headways(belief).weights,
                            support=support.headways, weights=act["weights"], maneuver=maneuver,
                            order=order, onset=onset, plan_ms=elapsed))
    (out/"decisions.json").write_text(json.dumps(dict(decisions=records, actions=policy.records),
        allow_nan=False, default=lambda x: x.item()), encoding="utf8")
    return dict(plans=len(logs), actions=len(policy.records),
                posterior_available=sum(r["posterior_used"] for r in policy.records),
                posterior_inputs=sum(r["inferred"] and r["posterior_used"] for r in policy.records),
                weight_changes=sum(a["weights"] != b["weights"] for a,b in zip(policy.records, policy.records[1:])),
                first_support=len(logs[0][2].weights), first=logs[0][3],
                plan_ms=np.mean([entry[-1] for entry in logs]))


def report(data, directory, expected):
    if len(data) != expected or data.duplicated(["seed","condition","mode","learner"]).any():
        raise ValueError("Incomplete or repeated transfer trials")
    # Do not average away failures. Only matched complete groups enter trip metrics.
    matched = data.groupby(["seed","condition"]).success.transform("all")
    frame = data.assign(paired_speed=data.speed.where(matched), paired_jerk=data.jerk_interval.where(matched))
    for groups, name in ((["condition","mode"],"summary"), (["condition","mode","learner"],"actors")):
        summary = frame.groupby(groups).agg(
            trials=("seed","size"), cases=("seed","nunique"), finished=("finished","sum"),
            completed=("completed","sum"), safe_finish=("safe_finish","sum"), success=("success","sum"),
            collisions=("collision","sum"), aborts=("aborts","sum"), gap_min=("gap","min"),
            ttc_min=("ttc","min"), matched=("paired_speed","count"), speed=("paired_speed","mean"),
            jerk=("paired_jerk","mean"), weight_changes=("weight_changes","sum"))
        if "sensor_contact_frames" in frame:
            summary["contact_trials"] = frame.assign(contact=frame.sensor_contact_frames > 0).groupby(groups).contact.sum()
        summary.to_csv(directory/f"{name}.csv")
    print(pd.read_csv(directory/"summary.csv").round(4).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", required=True, choices=("development","holdout","showcase"))
    parser.add_argument("--private-port", type=int, help="Only via run_carla.ps1 on a disposable server")
    args = parser.parse_args()
    physical = args.private_port is not None
    if args.batch == "showcase" and not physical:
        parser.error("Showcase requires CARLA and the camera")
    root = policy_root()
    parent = OUT/("carla" if physical else "numerical")
    directory = parent/args.batch
    directory.mkdir(parents=True, exist_ok=True)
    lock = parent/"protocol.json"
    content = json.dumps(protocol(root), indent=2, sort_keys=True)
    if args.batch == "development" and not lock.exists():
        lock.write_text(content, encoding="utf8")
    if not lock.exists() or lock.read_text(encoding="utf8") != content:
        raise ValueError("Run the matching development protocol first")
    jobs, settings, arms = conditions(args.batch)
    rgb = args.batch == "showcase"
    if physical:
        import carla
        client = carla_trial.connect(carla, args.private_port)
        world, road = carla_trial.town04(carla, client)
        carla_trial.configure(world, rgb)
        client.set_timeout(15.)
        (directory/"server.json").write_text(json.dumps(dict(version=client.get_server_version(),
            map=world.get_map().name, dt=world.get_settings().fixed_delta_seconds, rgb=rgb)), encoding="utf8")
    rows = []
    for case in jobs:
        for condition in settings:
            offset = case[1] % len(arms)
            for mode, learner in arms[offset:]+arms[:offset]:
                policy = CorridorPolicy(mode, learner=learner, estimator=THESIS_MODEL, root=root)
                path = directory/f"{case[1]}_{condition}_{mode}_{learner}"
                path.mkdir(exist_ok=True)
                logs, events = [], []
                if physical:
                    variant = "dual" if condition == "filtered_delay" else None
                    result = carla_trial.evaluate(carla, world, road, case, hw.THESIS, path, rgb,
                                                  variant, cost_policy=policy, plan_log=logs, events=events)
                    suffix = "_dual" if variant else ""
                    trace = pd.read_csv(path/f"{case[1]}_{hw.THESIS}{suffix}.csv")
                    result["jerk_interval"] = interval_jerk(trace)
                else:
                    result = numerical(case, condition, policy, path, logs, events)
                result.update(condition=condition, regime=case[0], mode=mode, learner=learner,
                              finished=result["status"] == "finished",
                              success=result["safe_finish"] and result["completed"],
                              folder=path.name, **log_decisions(logs, events, policy, path))
                rows.append(result)
                pd.DataFrame(rows).to_csv(directory/"trials.csv", index=False)
                print(path.name, result["status"], result["success"], flush=True)
    report(pd.DataFrame(rows), directory, len(jobs)*len(settings)*len(arms))
    (directory/"verified_protocol.json").write_text(content, encoding="utf8")


if __name__ == "__main__":
    main()
