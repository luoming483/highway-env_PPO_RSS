"""Deterministic zero-action equivalence, 1000-step invariant checks, and statistical direction tests."""
import hashlib
import json
import numpy as np
from scipy.stats import wilcoxon

from environment import SpeedEfficiencyEnv, action_to_weights, base, physics
from settings import CONFIG, FAIL_PENALTY, OUT, STEP_ORDINARY_COST_BOUND, prepare

EXPECTED_SIMULATE_SHA256 = "27615d8b4dcac0917ce230aaed40c4035e45f46b3c5c1085045dc99bda329463"
EXPECTED_ADAPTER_SHA256 = "dd3cf1f2fca37efbedb0699cbf237b5f57ae56c5ea195c0d1712e7bc89df4bb8"


def check_wilcoxon_direction(diff: np.ndarray) -> tuple[float, int]:
    """Signed-rank direction must use positive vs negative rank sums, never mean sign."""
    nz = diff[np.abs(diff) > 1e-15]
    if len(nz) == 0:
        return 1.0, 0
    abs_d = np.abs(nz)
    ranks = np.argsort(np.argsort(abs_d)) + 1.0
    # handle ties via scipy rankdata
    from scipy.stats import rankdata
    ranks = rankdata(abs_d)
    w_pos = float(np.sum(ranks[nz > 0]))
    w_neg = float(np.sum(ranks[nz < 0]))
    res = wilcoxon(nz, zero_method="wilcox", alternative="two-sided")
    direction = 1 if w_pos > w_neg else (-1 if w_neg > w_pos else 0)
    return float(res.pvalue), direction


def main():
    prepare()
    sim_hash = hashlib.sha256(open(base.__file__, "rb").read()).hexdigest()
    adp_hash = hashlib.sha256(open(physics.__file__, "rb").read()).hexdigest()
    assert sim_hash == EXPECTED_SIMULATE_SHA256, f"Chapter 2 simulate.py modified: {sim_hash}"
    assert adp_hash == EXPECTED_ADAPTER_SHA256, f"Physics adapter modified: {adp_hash}"

    # 1. Action bounds check
    w_zero = action_to_weights([0.0, 0.0, 0.0])
    w_low = action_to_weights([-1.0, -1.0, -1.0])
    w_high = action_to_weights([1.0, 1.0, 1.0])
    assert np.allclose(w_zero, [1.0, 0.15, 0.20])
    assert np.allclose(w_low, [0.5, 0.075, 0.10])
    assert np.allclose(w_high, [2.0, 0.30, 0.40])

    # 2. Zero-action point-by-point equivalence with unmodified physics adapter C0
    ref_env = physics.WeightEnv(training=False)
    new_env = SpeedEfficiencyEnv(training=False)
    equiv_records = []
    try:
        for sc in ["S1", "S2", "S3", "S4"]:
            ref_env.reset(options=dict(scenario=sc, case_seed=2600))
            obs, _ = new_env.reset(options=dict(scenario=sc, case_seed=2600))
            assert obs.shape == (16,) and np.all(np.isfinite(obs))
            while True:
                _, _, e1, t1, _ = ref_env.advance([0.0, 0.0, 0.0], fixed_weights=[1.0, 0.15, 0.20])
                obs, r, done, trunc, _ = new_env.step([0.0, 0.0, 0.0])
                assert not trunc
                assert done == bool(e1 or t1)
                if done:
                    break
            s_ref = np.array([[x["t"], x["s"], x["d"], x["v"], x["a"], x["j"]] for x in ref_env.samples])
            s_new = np.array([[x["t"], x["s"], x["d"], x["v"], x["a"], x["j"]] for x in new_env.samples])
            max_diff = float(np.max(np.abs(s_ref - s_new)))
            assert max_diff == 0.0, f"Zero-action mismatch in {sc}: {max_diff}"
            equiv_records.append(dict(scenario=sc, samples=len(s_new), max_abs_diff=max_diff))

        # 3. 1000-step randomized action invariant check
        rng = np.random.default_rng(20261202)
        obs, _ = new_env.reset()
        max_step_ordinary_cost = 0.0
        for step_idx in range(1000):
            u = rng.uniform(-1.0, 1.0, size=3)
            obs, reward, done, trunc, info = new_env.step(u)
            assert obs.shape == (16,) and obs.dtype == np.float32
            assert np.all(np.isfinite(obs)) and np.all(np.abs(obs) <= 2.0 + 1e-6)
            assert np.isfinite(reward) and not trunc
            rec = new_env.cycle_records[-1]
            w = np.array([rec["w_v"], rec["w_a"], rec["w_j"]])
            assert np.all(w >= np.array([0.5, 0.075, 0.10]) - 1e-9)
            assert np.all(w <= np.array([2.0, 0.30, 0.40]) + 1e-9)
            ordinary_cost = -(
                rec["reward_speed"]
                + rec["reward_time"]
                + rec["reward_accel"]
                + rec["reward_jerk"]
                + rec["reward_safe"]
                + rec["reward_delta"]
            )
            assert ordinary_cost <= STEP_ORDINARY_COST_BOUND + 1e-6
            max_step_ordinary_cost = max(max_step_ordinary_cost, ordinary_cost)
            if done:
                obs, _ = new_env.reset()
    finally:
        ref_env.close()
        new_env.close()

    # 4. Statistical direction regression test (mean positive, rank sum negative)
    synthetic = np.array([10.0, -0.5, -0.6, -0.7, -0.8, -0.9, -1.0, -1.1, -1.2, -1.3])
    assert float(np.mean(synthetic)) > 0.0
    p_val, rank_dir = check_wilcoxon_direction(synthetic)
    assert rank_dir == -1, f"Expected negative rank direction, got {rank_dir}"

    report = dict(
        simulate_sha256_verified=True,
        adapter_sha256_verified=True,
        zero_action_equivalence=equiv_records,
        random_1000_steps_passed=True,
        observed_max_ordinary_cost=max_step_ordinary_cost,
        configured_ordinary_cost_bound=STEP_ORDINARY_COST_BOUND,
        failure_terminal_penalty=FAIL_PENALTY,
        wilcoxon_direction_test_passed=True,
    )
    (OUT / "qa" / "environment_checks.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
