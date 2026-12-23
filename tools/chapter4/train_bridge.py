"""Train the unchanged PPO protocol in a separate directory with locked six-point inference.

python -m tools.chapter4.train_bridge --profile shared --smoke
python -m tools.chapter4.train_bridge --profile shared --learners 3 --workers 8
python -m tools.chapter4.bridge --profile shared --policy trained --batch development

Smoke runs exercise one full PPO update and cannot enter final evaluation.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
import json
from time import perf_counter

from tools.chapter4.bridge import DEST, model_hashes, policy_config, resolve_profile
from tools.chapter4.common import DEV, GRID, SEEDS, STEPS
from tools.chapter4.train_rl import benchmark, development, train
from simulation.planning.calibrated import calibration


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", default="shared")
    parser.add_argument("--learners", type=int, choices=(1, 2, 3), default=3,
                        help="Parallel learners. Each always uses four environments.")
    parser.add_argument("--workers", type=int, default=8, help="Workers for the development grid")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    key, estimator = resolve_profile(args.profile)
    root = DEST/key/("training_smoke" if args.smoke else "training")
    data = root/"data"
    data.mkdir(parents=True, exist_ok=True)
    (root/"models").mkdir(exist_ok=True)
    seeds = SEEDS[:1] if args.smoke else SEEDS
    steps = 4096 if args.smoke else STEPS
    profile = dict(selected=asdict(estimator), response=calibration()["fit"], seeds=seeds,
                   development=DEV, steps=[steps]*len(seeds), no_seed_selection=True,
                   no_checkpoint_selection=True)
    lock = root/"profile.json"
    content = json.dumps(profile, indent=2)
    if lock.exists() and lock.read_text(encoding="utf8") != content:
        raise ValueError("A different protocol already exists in this training directory")
    if not args.smoke and (data/"training.json").exists():
        policy_config(root, estimator)
        print("Verified completed training", root)
        return
    lock.write_text(content, encoding="utf8")
    print("Training directory", root, flush=True)
    started = perf_counter()
    profile["ms_per_step"] = benchmark(estimator=estimator)
    if not args.smoke:
        best = development(estimator=estimator, out=root, workers=args.workers)
        profile.update(static_index=best, static_action=GRID[best])
        print("Dev optimum", best, GRID[best], flush=True)
    train_start = perf_counter()
    runner = partial(train, estimator=estimator, out=root, steps=steps)
    with ProcessPoolExecutor(max_workers=min(args.learners, len(seeds))) as pool:
        trained = list(pool.map(runner, seeds))
    if trained != profile["steps"]:
        raise ValueError("Incomplete PPO training")
    profile.update(policy_sha256=model_hashes(root, seeds),
                   training_seconds=perf_counter()-train_start, total_seconds=perf_counter()-started)
    target = data/("smoke.json" if args.smoke else "training.json")
    target.write_text(json.dumps(profile, indent=2), encoding="utf8")
    print(target, "elapsed seconds", round(profile["total_seconds"], 2))


if __name__ == "__main__":
    main()
