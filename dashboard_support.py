"""Read-only artifact and saved-model helpers for the AstroShield dashboard."""
from __future__ import annotations

import glob
import json
from pathlib import Path
from typing import Any

import pandas as pd
from src.classification import FEATURES as FEATURES

ROOT = Path(__file__).resolve().parent
MODEL_PATHS = {
    "Logistic Regression": "logistic_regression_model",
    "Decision Tree": "decision_tree_model",
    "Random Forest": "random_forest_model",
}
DISPLAY_FEATURES = {
    "absolute_magnitude": "Absolute magnitude",
    "estimated_diameter_min": "Minimum diameter (km)",
    "estimated_diameter_max": "Maximum diameter (km)",
    "relative_velocity": "Relative velocity (km/h)",
    "miss_distance": "Miss distance (km)",
}


def read_json(relative_path: str) -> dict[str, Any] | None:
    path = ROOT / relative_path
    if not path.is_file():
        return None
    try:
        with path.open("r", encoding="utf-8") as handle:
            value = json.load(handle)
        return value if isinstance(value, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def artifact_exists(relative_path: str) -> bool:
    return (ROOT / relative_path).exists()


def read_cluster_sample(sample_rows: int = 9000, random_state: int = 42) -> pd.DataFrame:
    """Load existing cluster assignment CSV parts and take a stable plot sample."""
    folder = ROOT / "outputs" / "models" / "cluster_assignments_csv"
    paths = sorted(glob.glob(str(folder / "part-*.csv")))
    if not paths:
        return pd.DataFrame()
    required = ["absolute_magnitude", "relative_velocity", "miss_distance", "prediction"]
    frames = [pd.read_csv(path, usecols=lambda c: c in required) for path in paths]
    frame = pd.concat(frames, ignore_index=True)
    if not set(required).issubset(frame.columns):
        return pd.DataFrame()
    frame = frame.dropna(subset=required)
    if len(frame) > sample_rows:
        frame = frame.sample(n=sample_rows, random_state=random_state)
    frame["prediction"] = frame["prediction"].astype(int).astype(str)
    return frame.reset_index(drop=True)


def create_dashboard_spark(hadoop_home: str = ""):
    """Create a Spark session; the Streamlit entrypoint caches this resource."""
    del hadoop_home  # Included in Streamlit's cache key; Spark reads the process environment.
    from src.config import load_config
    from src.spark_session import create_spark_session

    cfg = load_config(ROOT / "config" / "config.yaml")
    return create_spark_session(cfg.driver_memory, cfg.spark_master, cfg.shuffle_partitions)


def load_saved_classifier(spark, display_name: str):
    """Load one existing model into an already initialized Spark session."""
    from pyspark.ml import PipelineModel

    if display_name not in MODEL_PATHS:
        raise KeyError(f"Unknown saved classifier: {display_name}")
    path = ROOT / "outputs" / "models" / MODEL_PATHS[display_name]
    if not (path / "metadata").is_dir():
        raise FileNotFoundError(f"Saved {display_name} model is missing at {path}")
    return PipelineModel.load(str(path))


def score_saved_models(spark, models: dict[str, Any], values: dict[str, float]):
    """Score all saved pipelines in one Spark action using their unchanged stages."""
    from pyspark.sql import functions as F
    from pyspark.ml.functions import vector_to_array
    from pyspark.sql.types import DoubleType, StructField, StructType

    schema = StructType([StructField(name, DoubleType(), nullable=False) for name in FEATURES])
    row = tuple(float(values[name]) for name in FEATURES)
    working = spark.createDataFrame([row], schema=schema)
    retained = list(FEATURES)
    columns = {}
    # Keep the five raw input columns and append uniquely named outputs at each
    # stage. Spark evaluates the combined lazy plan once at the final .first().
    for index, (name, model) in enumerate(models.items()):
        prediction_col = f"_astro_prediction_{index}"
        score_col = f"_astro_hazardous_score_{index}"
        transformed = model.transform(working)
        working = transformed.select(
            *[F.col(column) for column in retained],
            F.col("prediction").alias(prediction_col),
            vector_to_array(F.col("probability"))[1].alias(score_col),
        )
        retained.extend([prediction_col, score_col])
        columns[name] = (prediction_col, score_col)
    result_row = working.first()
    results = {}
    for name, (prediction_col, score_col) in columns.items():
        results[name] = {
            "prediction": int(result_row[prediction_col]),
            "hazardous_score": float(result_row[score_col]),
        }
    return results


def explain_classifier(display_name: str, pipeline) -> dict[str, Any]:
    """Extract genuine global coefficient/importance values from a saved pipeline."""
    try:
        estimator = pipeline.stages[-1]
        if display_name == "Logistic Regression":
            values = estimator.coefficients.toArray().tolist()
            if len(values) != len(FEATURES):
                raise ValueError(f"Expected {len(FEATURES)} coefficients, got {len(values)}")
            items = [
                {
                    "feature": feature,
                    "value": float(value),
                    "magnitude": abs(float(value)),
                    "direction": (
                        "toward hazardous" if value > 0 else
                        "away from hazardous" if value < 0 else "no linear direction"
                    ),
                }
                for feature, value in zip(FEATURES, values)
            ]
            items.sort(key=lambda item: item["magnitude"], reverse=True)
            return {
                "available": True,
                "kind": "signed_coefficient",
                "items": items,
                "description": (
                    "Signed logistic-regression coefficients: positive values move the model's "
                    "log-odds toward hazardous; negative values move them away, holding other "
                    "features fixed. Coefficient magnitudes use the original feature units and "
                    "are scale-sensitive because the training pipeline does not standardize them."
                ),
            }

        importance_vector = estimator.featureImportances
        values = importance_vector.toArray().tolist()
        if len(values) != len(FEATURES):
            raise ValueError(f"Expected {len(FEATURES)} importances, got {len(values)}")
        items = [
            {"feature": feature, "value": float(value), "magnitude": float(value), "direction": None}
            for feature, value in zip(FEATURES, values)
        ]
        items.sort(key=lambda item: item["magnitude"], reverse=True)
        kind = "tree_impurity_importance" if display_name == "Decision Tree" else "forest_impurity_importance"
        estimator_label = "Decision Tree" if display_name == "Decision Tree" else "Random Forest"
        return {
            "available": True,
            "kind": kind,
            "items": items,
            "description": (
                f"{estimator_label} feature importance aggregates impurity reduction from "
                "the fitted tree splits. It ranks global model reliance; it has no signed "
                "direction and is not a per-observation causal explanation."
            ),
        }
    except Exception as exc:
        return {
            "available": False,
            "kind": "unavailable",
            "items": [],
            "description": f"Saved model did not expose a usable feature explanation ({type(exc).__name__}: {exc}).",
        }


def feature_influence(models: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Return model-specific explanations, retaining explicit unavailable states."""
    return {name: explain_classifier(name, model) for name, model in models.items()}
