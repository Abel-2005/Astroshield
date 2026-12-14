"""K-Means grouping of standardized astrodynamic attributes."""
from pathlib import Path
from typing import Any
import json
import pandas as pd
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.sql import DataFrame, functions as F

FEATURES = ["absolute_magnitude", "relative_velocity", "miss_distance"]

def run_clustering(df: DataFrame, output_dir: str | Path, k: int = 3, seed: int = 42, max_iter: int = 50, artifact_dir: str | Path | None = None) -> dict[str, Any]:
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    artifacts = Path(artifact_dir) if artifact_dir else out / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    pipe = Pipeline(stages=[VectorAssembler(inputCols=FEATURES, outputCol="raw_features"), StandardScaler(inputCol="raw_features", outputCol="features", withMean=True, withStd=True), KMeans(k=k, seed=seed, maxIter=max_iter)])
    model = pipe.fit(df); assigned = model.transform(df).cache()
    silhouette = float(ClusteringEvaluator(featuresCol="features", predictionCol="prediction", metricName="silhouette").evaluate(assigned))
    profile = assigned.groupBy("prediction").agg(F.count("*").alias("population"), *[F.avg(c).alias(f"average_{c}") for c in FEATURES]).orderBy("prediction")
    profile_rows = [{k: (int(v) if k in ("prediction", "population") else float(v)) for k,v in row.asDict().items()} for row in profile.collect()]
    result = {"k": k, "seed": seed, "silhouette": silhouette, "profiles": profile_rows, "interpretation": "Clusters are statistical groupings of astrodynamic attributes, not scientifically established asteroid classes."}
    warnings = []
    for description, write in [
        ("cluster profiles", lambda: profile.write.mode("overwrite").option("header", True).csv(str(artifacts / "cluster_profiles_csv"))),
        ("cluster assignments", lambda: assigned.select("neo_id", "name", *FEATURES, "prediction").write.mode("overwrite").option("header", True).csv(str(artifacts / "cluster_assignments_csv"))),
        ("K-Means model", lambda: model.write().overwrite().save(str(artifacts / "kmeans_model"))),
    ]:
        try:
            write()
        except Exception as exc:
            warnings.append(f"Could not save {description}: {type(exc).__name__}: {exc}")
    result["artifact_warnings"] = warnings
    (out / "clustering_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    assigned.unpersist()
    return result
