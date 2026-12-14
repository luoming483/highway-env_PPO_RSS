"""Verify the thesis experiment sources byte for byte.

environment.py changed from 5ecaa8c8... to 4046045e... for the three-line
physics_adapter.py relocation. The physics and math are identical.
"""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = {
    "tools/chapter2_experiment/simulate.py": "27615d8b4dcac0917ce230aaed40c4035e45f46b3c5c1085045dc99bda329463",
    "tools/chapter3_speed_efficiency/physics_adapter.py": "dd3cf1f2fca37efbedb0699cbf237b5f57ae56c5ea195c0d1712e7bc89df4bb8",
    "tools/chapter3_speed_efficiency/settings.py": "5e55582297e608057e0592a95a9a625056eed2365feb6b27b47c381114b6c981",
    "tools/chapter3_speed_efficiency/environment.py": "4046045e7033c4d90083ade754d5d604ba0f6387389524ac5e156f7b84eadae5",
    "tools/chapter3_speed_efficiency/check_environment.py": "3c8b3b35c2d01d6785f9e7d5742ab1bcf90e6f21caea1f751863261c27d76ad2",
    "tools/chapter3_speed_efficiency/train.py": "90111c58c8a20fda932069575cc04dce9c515bc28e3d3cbfeca7c5d6ba3e3346",
}


def main() -> int:
    errors = {}
    for name, expected in EXPECTED.items():
        try:
            actual = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        except OSError as exc:
            errors[name] = str(exc)
            continue
        if actual != expected:
            errors[name] = {"expected": expected, "actual": actual}
    print(json.dumps({"passed": not errors, "checked": len(EXPECTED), "errors": errors}))
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
