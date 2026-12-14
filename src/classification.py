"""Binary hazard classification with MLlib and class-sensitive metrics."""
from pathlib import Path
from typing import Any
import json
import logging
import pandas as pd
from pyspark.ml import Pipeline
from pyspark.ml.classification import LogisticRegression, DecisionTreeClassifier, RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import VectorAssembler
from pyspark.sql import DataFrame, functions as F
from .utils import safe_ratio

FEATURES = ["absolute_magnitude", "estimated_diameter_min", "estimated_diameter_max", "relative_velocity", "miss_distance"]
LOG = logging.getLogger(__name__)

def _metrics(pred: DataFrame) -> tuple[dict[str, float], list[list[int]]]:
    rows = pred.select("label", "prediction").groupBy("label", "prediction").count().collect()
    cm = [[0, 0], [0, 0]]
    for row in rows:
        actual, guess = int(row.label), int(row.prediction)
        if actual in (0, 1) and guess in (0, 1): cm[actual][guess] = int(row["count"])
    tn, fp, fn, tp = cm[0][0], cm[0][1], cm[1][0], cm[1][1]
    precision, recall = safe_ratio(tp, tp+fp), safe_ratio(tp, tp+fn)
    accuracy = safe_ratio(tp+tn, tp+tn+fp+fn)
    try: auc = float(BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderROC").evaluate(pred))
    except Exception: auc = float("nan")
    return {"accuracy": accuracy, "precision": precision, "recall": recall, "f1": safe_ratio(2*precision*recall, precision+recall), "roc_auc": auc,
            "true_positive": tp, "true_negative": tn, "false_positive": fp, "false_negative": fn}, cm

def run_classification(df: DataFrame, output_dir: str | Path, seed: int = 42, train_ratio: float = .8, params: dict[str, Any] | None = None, model_dir: str | Path | None = None) -> dict[str, Any]:
    p = params or {}; out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    model_root = Path(model_dir) if model_dir else out / "models"
    model_root.mkdir(parents=True, exist_ok=True)
    assembler = VectorAssembler(inputCols=FEATURES, outputCol="features", handleInvalid="error")
    train, test = df.randomSplit([train_ratio, 1-train_ratio], seed=seed)
    train, test = train.cache(), test.cache(); train.count(); test.count()
    estimators = {
        "Logistic Regression": LogisticRegression(maxIter=int(p.get("logistic_max_iter", 30)), labelCol="label", featuresCol="features"),
        "Decision Tree": DecisionTreeClassifier(maxDepth=int(p.get("tree_max_depth", 6)), labelCol="label", featuresCol="features", seed=seed),
        "Random Forest": RandomForestClassifier(numTrees=int(p.get("forest_trees", 30)), maxDepth=int(p.get("forest_max_depth", 6)), labelCol="label", featuresCol="features", seed=seed),
    }
    results, matrices, artifact_warnings = {}, {}, []
    for name, estimator in estimators.items():
        model = Pipeline(stages=[assembler, estimator]).fit(train)
        pred = model.transform(test).cache()
        results[name], matrices[name] = _metrics(pred)
        try:
            model.write().overwrite().save(str(model_root / (name.lower().replace(" ", "_") + "_model")))
        except Exception as exc:
            warning=f"Could not save {name} model: {type(exc).__name__}: {exc}"
            artifact_warnings.append(warning)
            LOG.warning(warning)
        pred.unpersist()
    train.unpersist(); test.unpersist()
    pd.DataFrame.from_dict(results, orient="index").rename_axis("model").to_csv(out / "classification_metrics.csv")
    (out / "classification_metrics.json").write_text(json.dumps({"metrics": results, "confusion_matrices": matrices}, indent=2, allow_nan=True), encoding="utf-8")
    return {"metrics": results, "confusion_matrices": matrices, "artifact_warnings": artifact_warnings}
