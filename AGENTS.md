# Repository guide

This repository is intentionally game-theory-first.

- `core/` is platform-neutral and must not import Gym, highway-env, ROS, NumPy, Torch, or SB3.
- The game solver owns lateral lane-change decisions.
- `LaneChangeFsm` owns temporal execution, locking, cooldown, and abort behavior.
- Simulator-specific state extraction belongs in `adapters/`.
- PPO is optional and longitudinal-only; never enable lateral PPO actions or add a second lane-change authority.
- Do not reintroduce MoE gating, forced lane-change exploration, or duplicate safety definitions.
- Every behavior change needs a deterministic scenario test and should pass randomized invariants.
- Use `highway-v0` for validation unless a speed-only smoke run explicitly justifies the fast variant.

Validation commands:

```powershell
python -m unittest discover -v
python tools/run_core_validation.py --samples 1000
python tools/run_highway_validation.py
```
