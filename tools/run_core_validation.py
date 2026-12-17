"""Run deterministic scenario checks and randomized invariants."""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.game import StackelbergLaneChange
from simulation.monte_carlo import run_monte_carlo
from simulation.scenarios import validation_scenarios


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--json", type=Path, nargs="?", const=ROOT / "runs/validation/core_validation.json")
    args = parser.parse_args()

    solver = StackelbergLaneChange()
    scenarios = []
    for scenario in validation_scenarios():
        decision = solver.solve(scenario.scene)
        scenarios.append(
            {
                "name": scenario.name,
                "expected": scenario.expected.name,
                "actual": decision.maneuver.name,
                "passed": decision.maneuver == scenario.expected,
                "safe": decision.safe,
                "confidence": decision.confidence,
                "improvement": decision.improvement,
            }
        )
    monte_carlo = run_monte_carlo(args.samples, args.seed)
    result = {
        "scenarios": scenarios,
        "monte_carlo": {**asdict(monte_carlo), "passed": monte_carlo.passed},
        "passed": all(item["passed"] for item in scenarios) and monte_carlo.passed,
    }
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    print(rendered)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(rendered + "\n", encoding="utf-8")
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
