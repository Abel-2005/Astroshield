"""Asteroid diameter regression with leakage-safe features."""
from pathlib import Path
from typing import Any
import json
import pandas as pd
from pyspark.ml import Pipeline
from pyspark.ml.regression import LinearRegression, RandomForestRegressor
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.sql import DataFrame

FEATURES = ["absolute_magnitude", "relative_velocity", "miss_distance"]
TARGET = "estimated_diameter_max"

def run_regression(df: DataFrame, output_dir: str | Path, seed: int = 42, train_ratio: float = .8, params: dict[str, Any] | None = None, model_dir: str | Path | None = None) -> dict[str, Any]:
    p = params or {}; out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    model_root = Path(model_dir) if model_dir else out / "models"
    model_root.mkdir(parents=True, exist_ok=True)
    assembler = VectorAssembler(inputCols=FEATURES, outputCol="features")
    train, test = df.randomSplit([train_ratio, 1-train_ratio], seed=seed)
    results, sample_predictions, artifact_warnings = {}, {}, []
    estimators = {"Linear Regression": LinearRegression(maxIter=int(p.get("linear_max_iter", 50)), labelCol=TARGET, featuresCol="features"),
        "Random Forest": RandomForestRegressor(numTrees=int(p.get("forest_trees", 30)), maxDepth=int(p.get("forest_max_depth", 8)), seed=seed, labelCol=TARGET, featuresCol="features")}
    for name, estimator in estimators.items():
        model = Pipeline(stages=[assembler, estimator]).fit(train)
        pred = model.transform(test).select(TARGET, "prediction").cache()
        results[name] = {key: float(RegressionEvaluator(labelCol=TARGET, predictionCol="prediction", metricName=metric).evaluate(pred)) for key, metric in [("r2", "r2"), ("mae", "mae"), ("rmse", "rmse")]}
        sample_predictions[name] = [{"actual": float(r[TARGET]), "predicted": float(r.prediction)} for r in pred.limit(5000).collect()]
        try:
            model.write().overwrite().save(str(model_root / (name.lower().replace(" ", "_") + "_regression_model")))
        except Exception as exc:
            artifact_warnings.append(f"Could not save {name} model: {type(exc).__name__}: {exc}")
        pred.unpersist()
    pd.DataFrame.from_dict(results, orient="index").rename_axis("model").to_csv(out / "regression_metrics.csv")
    (out / "regression_metrics.json").write_text(json.dumps({"metrics": results, "predictions": sample_predictions}, indent=2), encoding="utf-8")
    return {"metrics": results, "predictions": sample_predictions, "artifact_warnings": artifact_warnings}
