"""Shared paths, data schema and small helpers."""
from pathlib import Path
from typing import Iterable

EXPECTED_COLUMNS = ["neo_id", "name", "absolute_magnitude", "estimated_diameter_min", "estimated_diameter_max", "orbiting_body", "relative_velocity", "miss_distance", "is_hazardous"]
NUMERIC_COLUMNS = ["absolute_magnitude", "estimated_diameter_min", "estimated_diameter_max", "relative_velocity", "miss_distance"]

def ensure_directories(base: str | Path) -> dict[str, Path]:
    root = Path(base)
    names = ["reports", "metrics", "plots", "models", "benchmarks"]
    paths = {name: root / name for name in names}
    for path in paths.values(): path.mkdir(parents=True, exist_ok=True)
    return paths

def validate_columns(columns: Iterable[str]) -> None:
    missing = sorted(set(EXPECTED_COLUMNS) - set(columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing)}")

def safe_ratio(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else 0.0
