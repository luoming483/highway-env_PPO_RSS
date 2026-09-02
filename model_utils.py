"""Utilities for locating and validating trained PPO model files."""

from pathlib import Path
from typing import Dict, Iterable, Optional

from config import MODEL_DIR, RUNS_DIR


def resolve_model_path(model_path: Path | str) -> Path:
    """Return an existing model path, accepting paths without ``.zip``."""
    path = Path(model_path).expanduser()
    candidates = [path]
    if path.suffix != ".zip":
        candidates.append(path.with_suffix(".zip"))

    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    raise FileNotFoundError(f"PPO model not found: {path}")


def _model_roots(extra_roots: Optional[Iterable[Path | str]] = None) -> list[Path]:
    roots = [MODEL_DIR]
    if RUNS_DIR.is_dir():
        roots.extend(path / "models" for path in RUNS_DIR.iterdir() if path.is_dir())
    if extra_roots:
        roots.extend(Path(path) for path in extra_roots)
    return roots


def find_model(
    experiment: str = "our_method",
    seed: int = 42,
    extra_roots: Optional[Iterable[Path | str]] = None,
) -> Path:
    """Find the newest matching model across ``results/`` and versioned runs."""
    relative_path = Path(f"{experiment}_seed{seed}") / "final_model.zip"
    roots = _model_roots(extra_roots)
    matches = [root / relative_path for root in roots]
    matches = [path for path in matches if path.is_file()]
    if not matches:
        searched = ", ".join(str(root / relative_path) for root in roots)
        raise FileNotFoundError(
            f"No PPO model for experiment={experiment!r}, seed={seed}. Searched: {searched}"
        )
    return max(matches, key=lambda path: path.stat().st_mtime).resolve()


def find_models(
    experiment: str = "our_method",
    extra_roots: Optional[Iterable[Path | str]] = None,
) -> Dict[int, Path]:
    """Return one coherent model set, preferring completeness then recency."""
    prefix = f"{experiment}_seed"
    model_sets: list[tuple[float, Dict[int, Path]]] = []
    for root in _model_roots(extra_roots):
        if not root.is_dir():
            continue
        found: Dict[int, Path] = {}
        for model_path in root.glob(f"{prefix}*/final_model.zip"):
            suffix = model_path.parent.name.removeprefix(prefix)
            try:
                seed = int(suffix)
            except ValueError:
                continue
            found[seed] = model_path.resolve()
        if found:
            newest = max(path.stat().st_mtime for path in found.values())
            model_sets.append((newest, found))

    if not model_sets:
        return {}
    _, best = max(model_sets, key=lambda item: (len(item[1]), item[0]))
    return dict(sorted(best.items()))
