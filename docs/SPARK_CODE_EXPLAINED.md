# AstroShield Spark Code Explained

> Generated from the repository source present on 2026-12-01. This is a source extraction for viva study, not a rewritten implementation. Code blocks preserve source text; line ranges refer to repository files. Spark-only source files are included in full, except dashboard.py where only the Spark integration ranges are extracted. No code was run or models retrained for this document.

## Spark coverage summary

| Spark concept | Implemented? | Source file | Purpose |
|---|---|---|---|
| Local SparkSession lifecycle | Yes | `src/spark_session.py`; `src/main.py` | Start, configure, log, and stop Spark. |
| `local[*]` execution | Yes | `src/spark_session.py`; `src/config.py` | Use all local cores; non-local master is rejected. |
| Driver memory / shuffle partitions | Yes | `src/spark_session.py`; `src/config.py` | Configure driver memory and SQL shuffle partition count. |
| Spark version / parallelism | Yes | `src/spark_session.py`; `src/main.py` | Log and report runtime version/default parallelism. |
| CSV ingestion / inferred schema | Yes | `src/data_loader.py` | Read headered CSV and infer types. |
| Explicit CSV schema | Not found | not applicable | Production reader uses `inferSchema=True`; benchmark reread reuses `df.schema`. |
| DataFrame audit and cleaning | Yes | `src/data_audit.py`; `src/data_cleaning.py` | Audit quality, deduplicate, cast, validate, label, filter. |
| Classification models | Yes | `src/classification.py` | Logistic Regression, Decision Tree, Random Forest. |
| Regression models | Yes | `src/regression.py` | Linear Regression and Random Forest Regressor. |
| Feature assembly | Yes | classification, regression, clustering modules | Build MLlib feature vectors with VectorAssembler. |
| Feature standardization | Yes | `src/clustering.py` | StandardScaler for clustering inputs only. |
| K-Means / silhouette / profiles | Yes | `src/clustering.py` | Cluster, score separation, aggregate profiles. |
| Custom centroid initialization | Not found | not applicable | KMeans does not set `initMode`/initial centers; Spark default is used. |
| CSV and Parquet storage / Snappy | Yes | `src/storage_benchmark.py`; `src/spark_session.py`; `src/main.py` | Compare IO; configure Snappy and export cleaned Parquet. |
| Model save/load | Yes | model modules; `dashboard_support.py` | Save fitted PipelineModels and load classifiers. |
| Class weighting / over- and undersampling | Yes, experiment | `outputs/experiments/class_imbalance/run_experiment.py` | Compare training-only imbalance treatments. |
| Grouped train/validation/test split | Yes, experiments | class imbalance and grouped validation scripts | Keep each `neo_id` in one deterministic partition. |
| Threshold analysis / ROC-AUC / PR-AUC | Yes, experiments | experiment scripts | Compare thresholds and evaluate score ranking. |
| MulticlassClassificationEvaluator | Not found | not applicable | Classification is binary; confusion metrics are calculated with DataFrame aggregations. |
| RegressionEvaluator | Yes | `src/regression.py` | Compute R?, MAE, RMSE. |
| Repartition/coalesce | Not found | not applicable | No explicit DataFrame repartitioning found. |
| Caching | Yes | classification, clustering, experiments | Cache repeatedly used DataFrames and unpersist afterward. |
| Lazy evaluation | Yes, by Spark semantics | transformations followed by actions throughout | Transformations build plans; actions such as count/collect/first/evaluate/write execute them. |
| Unit-test Spark sessions | Yes, test-only | `tests/test_data_audit.py`; `tests/test_data_cleaning.py` | Exercise the production helpers with local test DataFrames. |

## How to use this codebook

Each code listing names its source and line range. Listings are grouped by the requested viva topics. Where a file is listed again in a later topic, the code is not duplicated; the later entry points back to its first listing. Explanations state the file role, execution effect, key parameters, and sample viva questions.

## A. Spark initialization and configuration

### `src/spark_session.py` (lines 1-52)

**Extraction:** SparkSession.builder, local[*] guard, driver memory, SQL shuffle partitions, Snappy Parquet codec, UI setting, log level, runtime version/default parallelism, Windows Hadoop check, stop.

```python
"""Create and stop the local Spark session."""
import logging
import os
from pathlib import Path
from pyspark.sql import SparkSession

LOG = logging.getLogger(__name__)
APP_NAME = "AstroShield-NEO-Analytics"

def configure_windows_hadoop() -> Path | None:
    """Use an existing Hadoop Windows installation when available.

    Spark can start without winutils, but Hadoop-backed filesystem operations may
    fail later. Leave Spark usable and explain the missing prerequisite clearly.
    """
    if os.name != "nt":
        return None
    home_value = os.environ.get("HADOOP_HOME") or os.environ.get("hadoop.home.dir")
    if not home_value:
        LOG.warning(
            "HADOOP_HOME is not set. Spark can run, but local filesystem writes "
            "(including Parquet and saved ML models) may need a Hadoop Windows "
            "installation whose bin directory contains winutils.exe."
        )
        return None
    home = Path(home_value).expanduser().resolve()
    winutils = home / "bin" / "winutils.exe"
    if not winutils.is_file():
        LOG.warning("HADOOP_HOME=%s does not contain bin/winutils.exe; Hadoop-backed writes may fail.", home)
        return None
    os.environ["HADOOP_HOME"] = str(home)
    os.environ["hadoop.home.dir"] = str(home)
    LOG.info("Using Windows Hadoop support from %s", home)
    return home

def create_spark_session(driver_memory: str = "4g", master: str = "local[*]", shuffle_partitions: int = 8) -> SparkSession:
    if master != "local[*]": raise ValueError("AstroShield runs in local multi-core mode (local[*])")
    try:
        configure_windows_hadoop()
        spark = (SparkSession.builder.appName(APP_NAME).master(master)
                 .config("spark.driver.memory", driver_memory)
                 .config("spark.sql.shuffle.partitions", str(shuffle_partitions))
                 .config("spark.sql.parquet.compression.codec", "snappy")
                 .config("spark.ui.enabled", "false").getOrCreate())
        spark.sparkContext.setLogLevel("WARN")
        LOG.info("Spark %s | app=%s | parallelism=%s", spark.version, APP_NAME, spark.sparkContext.defaultParallelism)
        return spark
    except Exception as exc:
        raise RuntimeError(f"Spark initialization failed. Check Java and PySpark installation: {exc}") from exc

def stop_spark_session(spark: SparkSession | None) -> None:
    if spark is not None: spark.stop()
```

**What it does and why AstroShield uses it:** Creates the shared application session, restricts the master to local multi-core mode, sets driver memory, shuffle partitions and Snappy, disables the UI, sets log verbosity, logs version/parallelism, and safely stops the session. Windows Hadoop checking is a prerequisite diagnostic for filesystem writes.

**Important lines and execution behavior:** Key viva points: `getOrCreate()` reuses an active session; `local[*]` uses available local cores; shuffle partitions affect SQL shuffle tasks; default parallelism is reported, not manually assigned.

**Viva questions:** Viva: What is SparkSession? What does `local[*]` mean? Why can Spark start while Hadoop-backed writes later fail?

### `src/config.py` (lines 1-43)

**Extraction:** Defaults and YAML validation for local[*], memory, shuffle partitions, train ratio, and compression.

```python
"""Configuration loading and validation."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import yaml

@dataclass
class AppConfig:
    dataset_path: str = "data/raw/nearest-earth-objects(1910-2024).csv"
    spark_master: str = "local[*]"
    driver_memory: str = "4g"
    shuffle_partitions: int = 8
    seed: int = 42
    train_ratio: float = 0.8
    output_dir: str = "outputs"
    parquet_compression: str = "snappy"
    classification: dict[str, Any] | None = None
    regression: dict[str, Any] | None = None
    clustering: dict[str, Any] | None = None

def load_config(path: str | Path | None = None) -> AppConfig:
    """Load YAML config, with sensible defaults when the file is omitted."""
    config_path = Path(path) if path else Path(__file__).resolve().parents[1] / "config" / "config.yaml"
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
    raw = raw or {}
    spark = raw.get("spark", {})
    cfg = AppConfig(
        dataset_path=str(raw.get("dataset_path", "data/raw/nearest-earth-objects(1910-2024).csv")),
        spark_master=str(spark.get("master", "local[*]")),
        driver_memory=str(spark.get("driver_memory", "4g")),
        shuffle_partitions=int(spark.get("shuffle_partitions", 8)),
        seed=int(raw.get("seed", 42)), train_ratio=float(raw.get("train_ratio", 0.8)),
        output_dir=str(raw.get("output_dir", "outputs")),
        parquet_compression=str(raw.get("parquet_compression", "snappy")),
        classification=raw.get("classification", {}), regression=raw.get("regression", {}),
        clustering=raw.get("clustering", {}),
    )
    if not 0 < cfg.train_ratio < 1:
        raise ValueError("train_ratio must be between 0 and 1")
    if cfg.spark_master != "local[*]":
        raise ValueError("This academic project is configured for local[*] execution")
    return cfg
```

**What it does and why AstroShield uses it:** Defines defaults and loads YAML into a typed AppConfig, then rejects invalid train ratios and non-local master settings.

**Important lines and execution behavior:** `shuffle_partitions=8` is a SQL shuffle setting; `parquet_compression` is passed to the benchmark; these values are configuration inputs rather than transformations.

**Viva questions:** Viva: Why centralize settings? What validation prevents invalid train/test proportions?

### `src/main.py` (lines 1-77)

**Extraction:** Pipeline calls that initialize, report, and stop Spark.

```python
"""AstroShield command-line pipeline."""
from __future__ import annotations
import argparse, json, logging
from pathlib import Path
from datetime import datetime, timezone
from .config import load_config
from .spark_session import create_spark_session, stop_spark_session
from .data_loader import load_dataset
from .data_audit import audit_dataframe
from .data_cleaning import clean_data
from .classification import run_classification
from .regression import run_regression
from .clustering import run_clustering
from .storage_benchmark import run_storage_benchmark
from .visualization import generate_plots
from .reporting import write_reports
from .utils import ensure_directories

STAGES=["audit","cleaning","classification","regression","clustering","storage_benchmark"]

def _parser() -> argparse.ArgumentParser:
    p=argparse.ArgumentParser(description="Run AstroShield local Spark NEO analytics")
    p.add_argument("--config",default=None); p.add_argument("--dataset",default=None); p.add_argument("--output-dir",default=None); p.add_argument("--driver-memory",default=None)
    p.add_argument("--stages",nargs="+",choices=STAGES,default=STAGES,help="Stages to run; dependencies such as audit and cleaning are prepared as needed")
    p.add_argument("--skip",nargs="*",choices=STAGES,default=[])
    return p

def main(argv: list[str] | None=None) -> int:
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args=_parser().parse_args(argv); cfg=load_config(args.config)
    dataset=args.dataset or cfg.dataset_path; output=Path(args.output_dir or cfg.output_dir); dirs=ensure_directories(output)
    if args.driver_memory: cfg.driver_memory=args.driver_memory
    requested=[s for s in args.stages if s not in args.skip]
    spark=None; report={"dataset":{"path":dataset},"stage_failures":{},"stage_warnings":{},"visualizations":[],"execution":{"started_utc":datetime.now(timezone.utc).isoformat(),"spark_mode":"local[*]"}}
    try:
        spark=create_spark_session(cfg.driver_memory,cfg.spark_master,cfg.shuffle_partitions)
        report["execution"].update({"spark_version":spark.version,"parallelism":spark.sparkContext.defaultParallelism})
        df=load_dataset(spark,dataset)
        if "audit" in requested:
            report["audit"]=audit_dataframe(df)
            (dirs["reports"] / "data_audit.json").write_text(json.dumps(report["audit"],indent=2),encoding="utf-8")
        need_clean=any(x in requested for x in ["cleaning","classification","regression","clustering","storage_benchmark"])
        cleaned=clean_data(df) if need_clean else None
        if "cleaning" in requested: report["cleaning"]=cleaned.summary
        if cleaned:
            try:
                cleaned.all_rows.write.mode("overwrite").parquet(str(Path("data/processed")/"cleaned_neo.parquet"))
            except Exception as exc:
                logging.exception("Cleaned Parquet export failed; continuing with downstream stages")
                report["stage_failures"]["cleaned_parquet_export"]=(
                    f"Could not write data/processed/cleaned_neo.parquet: {type(exc).__name__}: {exc}"
                )
            calls={"classification":lambda:run_classification(cleaned.classification,dirs["metrics"],cfg.seed,cfg.train_ratio,cfg.classification,dirs["models"]),
                   "regression":lambda:run_regression(cleaned.regression,dirs["metrics"],cfg.seed,cfg.train_ratio,cfg.regression,dirs["models"]),
                   "clustering":lambda:run_clustering(cleaned.clustering,dirs["metrics"],int((cfg.clustering or {}).get("k",3)),cfg.seed,int((cfg.clustering or {}).get("max_iter",50)),dirs["models"]),
                   "storage_benchmark":lambda:run_storage_benchmark(cleaned.all_rows,dirs["benchmarks"],cfg.parquet_compression)}
            for stage,call in calls.items():
                if stage in requested:
                    try:
                        report[stage]=call()
                        if report[stage].get("artifact_warnings"):
                            report["stage_warnings"][stage]=report[stage]["artifact_warnings"]
                    except Exception as exc: logging.exception("Stage %s failed",stage); report["stage_failures"][stage]=f"{type(exc).__name__}: {exc}"
        try:
            report["visualizations"]=generate_plots(report.get("audit"),report.get("classification"),report.get("regression"),report.get("clustering"),report.get("storage_benchmark"),dirs["plots"])
        except Exception as exc:
            logging.exception("Visualization generation failed")
            report["stage_failures"]["visualizations"]=f"{type(exc).__name__}: {exc}"
        report["execution"]["finished_utc"]=datetime.now(timezone.utc).isoformat()
        write_reports(report,output)
        return 1 if report["stage_failures"] else 0
    except Exception as exc:
        report["stage_failures"]["pipeline"]=f"{type(exc).__name__}: {exc}"; report["execution"]["finished_utc"]=datetime.now(timezone.utc).isoformat()
        write_reports(report,output); logging.exception("Pipeline failed"); return 1
    finally: stop_spark_session(spark)

if __name__ == "__main__": raise SystemExit(main())
```

**What it does and why AstroShield uses it:** Coordinates the full pipeline. Spark starts before ingestion and stops in `finally`; audit/cleaning and selected models/benchmarks are invoked by requested stage.

**Important lines and execution behavior:** `defaultParallelism` is execution metadata. Cleaned data is exported with Spark Parquet writer. Failures are captured per stage so independent stages can continue.

**Viva questions:** Viva: Why use `finally` for stop? Which stages depend on cleaned data? Which operations are actions?

## B. Data ingestion

### `src/data_loader.py` (lines 1-40)

**Extraction:** Dataset acquisition/header validation and the Spark CSV read, schema inference, printSchema/show/count.

```python
"""Dataset acquisition and Spark CSV ingestion."""
from pathlib import Path
from urllib.request import urlopen
import csv
import logging
from pyspark.sql import SparkSession, DataFrame
from .utils import EXPECTED_COLUMNS, validate_columns

LOG = logging.getLogger(__name__)
DATASET_URL = "https://huggingface.co/datasets/IvanSher/NASA_Nearest_Earth_Objects_1910-2024/resolve/main/nearest-earth-objects%281910-2024%29.csv"

def acquire_dataset(path: str | Path) -> Path:
    """Download the curated CSV only when absent; never fabricate a substitute."""
    target = Path(path)
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            with urlopen(DATASET_URL, timeout=60) as response, target.open("wb") as output:
                while chunk := response.read(1024 * 1024): output.write(chunk)
        except Exception as exc:
            target.unlink(missing_ok=True)
            raise RuntimeError(f"Could not download NEO dataset: {exc}. Download it manually from {DATASET_URL} and place it at {target}.") from exc
    try:
        with target.open("r", encoding="utf-8-sig", newline="") as source:
            header = next(csv.reader(source), [])
        validate_columns(header)
    except Exception as exc:
        raise ValueError(f"Dataset header validation failed for {target}: {exc}") from exc
    return target

def load_dataset(spark: SparkSession, path: str | Path, acquire: bool = True) -> DataFrame:
    source = acquire_dataset(path) if acquire else Path(path)
    if not source.is_file(): raise FileNotFoundError(f"Dataset not found: {source}")
    df = spark.read.option("header", True).option("inferSchema", True).csv(str(source))
    validate_columns(df.columns)
    LOG.info("Loaded %s", source)
    df.printSchema()
    df.show(5, truncate=False)
    LOG.info("Raw record count: %d", df.count())
    return df
```

**What it does and why AstroShield uses it:** Downloads the dataset only if missing, validates CSV header names, then reads it as a Spark DataFrame.

**Important lines and execution behavior:** `header=True` consumes the first line as names; `inferSchema=True` asks Spark to infer types; `printSchema`, `show`, and `count` trigger inspection/actions.

**Viva questions:** Viva: What is schema inference? What are the tradeoffs versus an explicit schema? Is `count()` lazy?

## C. Data cleaning and preprocessing

### `src/data_audit.py` (lines 1-22)

**Extraction:** Spark audit expressions/actions.

```python
"""Data quality checks that preserve repeated asteroid IDs."""
from collections import Counter
from typing import Any
from pyspark.sql import DataFrame, functions as F
from .utils import NUMERIC_COLUMNS

def audit_dataframe(df: DataFrame, top_n: int = 10) -> dict[str, Any]:
    total = df.count()
    duplicate_rows = total - df.dropDuplicates().count()
    id_stats = df.groupBy("neo_id").count()
    repeated = id_stats.filter(F.col("count") > 1)
    missing = {c: df.filter(F.col(c).isNull() | (F.trim(F.col(c).cast("string")) == "")).count() for c in df.columns}
    invalid_numeric = {}
    for col in NUMERIC_COLUMNS:
        value = F.col(col).cast("double")
        invalid_numeric[col] = df.filter(value.isNull() | F.isnan(value) | (F.abs(value) == float("inf"))).count()
    hazard_counts = {str(r[0]): int(r[1]) for r in df.groupBy("is_hazardous").count().collect()}
    frequent = [{"neo_id": str(r["neo_id"]), "count": int(r["count"])} for r in id_stats.orderBy(F.desc("count"), "neo_id").limit(top_n).collect()]
    return {"raw_record_count": total, "column_count": len(df.columns), "schema": df.schema.simpleString(),
            "exact_duplicate_rows": duplicate_rows, "distinct_neo_id_count": id_stats.count(),
            "repeated_neo_id_count": repeated.count(), "most_frequent_neo_ids": frequent,
            "missing_values": missing, "invalid_numeric_values": invalid_numeric, "hazard_distribution": hazard_counts}
```

**What it does and why AstroShield uses it:** Calculates quality statistics using Spark SQL column expressions and aggregations without dropping repeated IDs.

**Important lines and execution behavior:** `dropDuplicates()` compares complete rows; `groupBy/count` counts IDs and labels; `collect()` transfers small aggregate results to the driver; null/blank and nonfinite numeric checks are separate counts.

**Viva questions:** Viva: Does duplicate ID imply duplicate row? Why does `collect()` return data to the driver?

### `src/data_cleaning.py` (lines 1-33)

**Extraction:** Exact code for deduplication, cast, validity filter, hazard label, positive target, and task frames.

```python
"""Exact duplicate removal and task-specific dataframe preparation."""
from dataclasses import dataclass
from pyspark.sql import DataFrame, functions as F
from .utils import NUMERIC_COLUMNS

@dataclass
class CleanedData:
    all_rows: DataFrame
    classification: DataFrame
    regression: DataFrame
    clustering: DataFrame
    summary: dict[str, int]

def clean_data(df: DataFrame) -> CleanedData:
    before = df.count()
    unique = df.dropDuplicates()
    after_exact = unique.count()
    numeric = unique
    for col in NUMERIC_COLUMNS: numeric = numeric.withColumn(col, F.col(col).cast("double"))
    valid_physical = F.lit(True)
    for col in NUMERIC_COLUMNS:
        valid_physical = valid_physical & F.col(col).isNotNull() & (~F.isnan(col)) & (F.abs(F.col(col)) < float("inf"))
    physical = numeric.filter(valid_physical)
    hazard_text = F.lower(F.trim(F.col("is_hazardous").cast("string")))
    cls = physical.withColumn("label", F.when(hazard_text.isin("true", "1", "yes"), 1.0)
                              .when(hazard_text.isin("false", "0", "no"), 0.0))
    cls = cls.filter(F.col("label").isNotNull())
    reg = physical.filter(F.col("estimated_diameter_max") > 0)
    cluster = physical
    return CleanedData(physical, cls, reg, cluster, {"input_rows": before, "after_exact_deduplication": after_exact,
        "exact_duplicates_removed": before-after_exact, "after_valid_numeric_filter": physical.count(),
        "invalid_numeric_rows_removed": after_exact-physical.count(), "classification_rows": cls.count(),
        "regression_rows": reg.count(), "clustering_rows": cluster.count()})
```

**What it does and why AstroShield uses it:** Produces physical, classification, regression, and clustering frames in a CleanedData object.

**Important lines and execution behavior:** Casts each required numeric column to double; retains only nonnull, non-NaN, finite values. The hazard text is normalized and encoded to 1.0/0.0. Regression retains positive target values; clustering uses physical rows.

**Viva questions:** Viva: Why remove exact duplicates but retain repeated neo_id? Why exclude invalid numeric values? Why are labels doubles?

## D. Spark DataFrame operations

The concrete `select`, `filter`, `withColumn`, `dropDuplicates`, `groupBy`, `agg`, `count`, `show`, `printSchema`, joins, unions, ordering, caching and actions are shown in the source listings under B, C, F, H and K-L. Spark DataFrame API usage is not one separate helper module.

## E. Feature engineering

### `src/classification.py` (lines 1-58)

**Extraction:** VectorAssembler of five raw features; Pipeline stage.

```python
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
```

**What it does and why AstroShield uses it:** Fits three binary Spark ML models with a shared VectorAssembler/Pipeline and seeded random split. It computes confusion counts and derived precision/recall/F1/accuracy plus ROC-AUC, saves models, and writes metrics artifacts.

**Important lines and execution behavior:** `maxIter=30`, tree depth 6, forest 30 trees/depth 6 are project defaults; configured values can override. Confusion matrix is indexed `[actual][prediction]`, so `[[TN,FP],[FN,TP]]`. AUC evaluator uses rawPrediction.

**Viva questions:** Viva: What does Pipeline do? Define precision, recall, F1, ROC-AUC. Why can accuracy mislead under imbalance?

### `src/regression.py` (lines 1-36)

**Extraction:** Leakage-conscious three feature VectorAssembler and Pipeline.

```python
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
```

**What it does and why AstroShield uses it:** Fits Linear Regression and Random Forest Regressor to predict maximum diameter from three non-target features.

**Important lines and execution behavior:** `randomSplit([train_ratio, 1-train_ratio], seed)` creates repeatable train/test splits. RegressionEvaluator computes r2/mae/rmse; sample prediction collection is limited to 5000.

**Viva questions:** Viva: Why exclude target diameter from features? Compare MAE and RMSE; what does R? indicate?

### `src/clustering.py` (lines 1-37)

**Extraction:** VectorAssembler -> StandardScaler -> KMeans Pipeline.

```python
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
```

**What it does and why AstroShield uses it:** Builds a Pipeline with assembly, scaling, and KMeans, predicts cluster IDs, scores silhouette, creates feature means/populations, then writes profile, assignments, model, and JSON metrics.

**Important lines and execution behavior:** `withMean=True` centers and `withStd=True` scales the assembled vector. `k=3`, seed=42, maxIter=50 defaults. Initialization is not explicitly configured. Cluster IDs are arbitrary labels.

**Viva questions:** Viva: Why scale before K-Means? What does silhouette measure? Are cluster IDs semantic categories?

## F. Classification - all three models

**src/classification.py** - source already included above; Production Logistic Regression, Decision Tree, Random Forest; seeded split; fit/transform; confusion matrix and ROC-AUC; model persistence.

## G. Regression - both models

**src/regression.py** - source already included above; Production Linear Regression and Random Forest Regressor, train/test, evaluation, prediction samples, model persistence.

## H. Clustering

**src/clustering.py** - source already included above; K-Means, default centroid initialization behavior, assignments, silhouette, cluster profiles and artifacts.

## I. Data storage

### `src/storage_benchmark.py` (lines 1-39)

**Extraction:** CSV/Parquet Spark read/write benchmarking and compression.

```python
"""Measured CSV and Snappy Parquet IO and storage comparison."""
from pathlib import Path
from time import perf_counter
import json
import pandas as pd
from pyspark.sql import DataFrame
from .utils import safe_ratio

def _size(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())

def run_storage_benchmark(df: DataFrame, output_dir: str | Path, compression: str = "snappy") -> dict:
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    csv_path, parquet_path = out / "benchmark_csv", out / "benchmark_parquet"
    for path in (csv_path, parquet_path):
        if path.exists():
            import shutil; shutil.rmtree(path)
    count = df.count(); result = {"records": count}
    start = perf_counter()
    try:
        df.write.mode("overwrite").option("header", True).csv(str(csv_path))
    except Exception as exc:
        raise RuntimeError(f"CSV benchmark write failed at {csv_path}: {exc}") from exc
    result["csv_write_seconds"] = perf_counter()-start
    start = perf_counter(); csv_read = df.sparkSession.read.option("header", True).schema(df.schema).csv(str(csv_path)); csv_count = csv_read.count(); result["csv_read_seconds"] = perf_counter()-start
    start = perf_counter()
    try:
        df.write.mode("overwrite").option("compression", compression).parquet(str(parquet_path))
    except Exception as exc:
        raise RuntimeError(f"Parquet benchmark write failed at {parquet_path}: {exc}") from exc
    result["parquet_write_seconds"] = perf_counter()-start
    start = perf_counter(); parquet_read = df.sparkSession.read.parquet(str(parquet_path)); parquet_count = parquet_read.count(); result["parquet_read_seconds"] = perf_counter()-start
    result.update({"csv_bytes": _size(csv_path), "parquet_bytes": _size(parquet_path), "csv_read_records": csv_count, "parquet_read_records": parquet_count,
        "compression_ratio_csv_to_parquet": safe_ratio(_size(csv_path), _size(parquet_path)),
        "parquet_write_speedup": safe_ratio(result["csv_write_seconds"], result["parquet_write_seconds"]),
        "parquet_read_speedup": safe_ratio(result["csv_read_seconds"], result["parquet_read_seconds"]), "parquet_codec": compression})
    pd.DataFrame([result]).to_csv(out / "storage_benchmark.csv", index=False)
    (out / "storage_benchmark.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
```

**What it does and why AstroShield uses it:** Measures CSV and Parquet writes/reads using Spark, sizes their output directories, and records timings, counts, compression ratio, and codec.

**Important lines and execution behavior:** CSV re-read supplies `df.schema`; Parquet embeds schema. The compression option is supplied to Parquet writer. Timings include actions (`count`) for reads.

**Viva questions:** Viva: Why compare CSV and Parquet? What is Snappy? Why use a count after reading?

**src/main.py** - source already included above; Processed-cleaned Parquet export.

## J. Model persistence

Model save calls and paths are included in the training modules above. The saved classifier loading/scoring implementation appears below.

**src/classification.py** - source already included above; Production fitted classifier save calls (also shown in F).

**src/regression.py** - source already included above; Production fitted regression save calls (also shown in G).

**src/clustering.py** - source already included above; Fitted clustering model and assignments/profile persistence (also shown in H).

### `dashboard_support.py` (lines 1-182)

**Extraction:** PipelineModel.load and single-row prediction using saved model stages.

```python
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
```

**What it does and why AstroShield uses it:** Provides the Spark-specific dashboard functions: create/reuse session, load a saved PipelineModel, construct a one-row typed DataFrame, apply each saved classifier, and extract probability for class index 1. It also reads fitted coefficients/importances.

**Important lines and execution behavior:** Each model transform appends uniquely named output columns, allowing sequential models to share the input DataFrame. `.first()` executes the combined lazy plan. Feature importance/coefficient extraction is global model interpretation.

**Viva questions:** Viva: What does PipelineModel.load restore? What is the probability vector index? Why is `.first()` an action?

## K. Class imbalance experiment

### `outputs/experiments/class_imbalance/run_experiment.py` (lines 1-534)

**Extraction:** Full experiment source: grouped split, class weights, random resampling, threshold metrics, model fitting/evaluation, orchestration.

```python
"""Leakage-safe class-imbalance experiments for AstroShield's Spark classifiers."""
from __future__ import annotations

import csv
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pyspark.ml import Pipeline
from pyspark.ml.classification import (
    DecisionTreeClassifier,
    LogisticRegression,
    RandomForestClassifier,
)
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.sql import DataFrame, functions as F

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.classification import FEATURES  # noqa: E402
from src.config import load_config  # noqa: E402
from src.data_cleaning import clean_data  # noqa: E402
from src.data_loader import load_dataset  # noqa: E402
from src.spark_session import create_spark_session, stop_spark_session  # noqa: E402

LOG = logging.getLogger("astroshield_class_imbalance")
SPLIT_SEED = 42
OVER_SAMPLE_SEED = 1042
UNDER_SAMPLE_SEED = 2042
THRESHOLDS = [round(i / 100, 2) for i in range(5, 96, 5)]
MODEL_NAMES = ("Logistic Regression", "Decision Tree", "Random Forest")
APPROACH_NAMES = (
    "Unweighted grouped baseline (0.50)",
    "Class weighted (0.50)",
    "Random oversampling (0.50)",
    "Random undersampling (0.50)",
    "Unweighted baseline (validation threshold)",
)
CSV_FIELDS = [
    "model", "approach", "evaluation_protocol", "threshold", "threshold_source",
    "train_rows", "train_non_hazardous", "train_hazardous",
    "validation_rows", "validation_non_hazardous", "validation_hazardous",
    "test_rows", "test_non_hazardous", "test_hazardous",
    "accuracy", "precision", "recall", "f1", "pr_auc", "roc_auc",
    "tn", "fp", "fn", "tp", "predicted_hazardous",
    "fit_seconds", "resampling_seconds", "validation_seconds", "test_evaluation_seconds",
]


def partition_summary(df: DataFrame) -> dict[str, Any]:
    row = df.agg(
        F.count(F.lit(1)).alias("rows"), F.countDistinct("neo_id").alias("groups"),
        F.sum(F.when(F.col("label") == 1.0, 1).otherwise(0)).alias("hazardous"),
        F.sum(F.when(F.col("label") == 0.0, 1).otherwise(0)).alias("non_hazardous"),
    ).first()
    n, pos, neg = int(row.rows), int(row.hazardous or 0), int(row.non_hazardous or 0)
    return {
        "rows": n, "groups": int(row.groups), "hazardous": pos,
        "non_hazardous": neg, "hazardous_rate": pos / n if n else 0.0,
    }


def assign_group_split(df: DataFrame) -> tuple[dict[str, DataFrame], dict[str, int]]:
    if df.filter(F.col("neo_id").isNull()).limit(1).count():
        raise ValueError("Grouped split cannot proceed because neo_id contains null values")
    bucket = F.pmod(F.xxhash64(F.col("neo_id"), F.lit(SPLIT_SEED)), F.lit(10000))
    tagged = df.withColumn("_bucket", bucket).withColumn(
        "_partition",
        F.when(F.col("_bucket") < 7000, "train")
         .when(F.col("_bucket") < 8500, "validation")
         .otherwise("test"),
    ).cache()
    tagged.count()
    overlaps = {}
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        left = tagged.filter(F.col("_partition") == a).select("neo_id").distinct()
        right = tagged.filter(F.col("_partition") == b).select("neo_id").distinct()
        overlaps[f"{a}_{b}"] = left.join(right, "neo_id", "inner").count()
    if any(overlaps.values()):
        tagged.unpersist()
        raise RuntimeError(f"neo_id leakage across partitions: {overlaps}")
    parts = {
        name: tagged.filter(F.col("_partition") == name)
        .drop("_bucket", "_partition").cache()
        for name in ("train", "validation", "test")
    }
    for part in parts.values():
        part.count()
    tagged.unpersist()
    return parts, overlaps


def classifier(name: str, cfg, weight_col: str | None = None):
    common = {"labelCol": "label", "featuresCol": "features"}
    if weight_col:
        common["weightCol"] = weight_col
    if name == "Logistic Regression":
        return LogisticRegression(maxIter=int(cfg.classification.get("logistic_max_iter", 30)), **common)
    if name == "Decision Tree":
        return DecisionTreeClassifier(
            maxDepth=int(cfg.classification.get("tree_max_depth", 6)), seed=cfg.seed, **common
        )
    if name == "Random Forest":
        return RandomForestClassifier(
            numTrees=int(cfg.classification.get("forest_trees", 30)),
            maxDepth=int(cfg.classification.get("forest_max_depth", 6)),
            seed=cfg.seed, **common,
        )
    raise KeyError(name)


def weighted_training(train: DataFrame) -> tuple[DataFrame, dict[str, float]]:
    counts = {int(r["label"]): int(r["count"]) for r in train.groupBy("label").count().collect()}
    if set(counts) != {0, 1} or min(counts.values()) == 0:
        raise ValueError(f"Both classes are required for weights; train counts={counts}")
    total = sum(counts.values())
    weights = {label: total / (2.0 * count) for label, count in counts.items()}
    return train.withColumn(
        "_class_weight",
        F.when(F.col("label") == 1.0, F.lit(weights[1])).otherwise(F.lit(weights[0])),
    ), weights


def oversample_training(train: DataFrame) -> tuple[DataFrame, dict[str, int]]:
    counts = {int(r["label"]): int(r["count"]) for r in train.groupBy("label").count().collect()}
    if set(counts) != {0, 1}:
        raise ValueError(f"Both classes are required for oversampling; train counts={counts}")
    n_neg, n_pos = counts[0], counts[1]
    if n_pos >= n_neg:
        minority_label = 0.0
        minority_count, target_count = n_neg, n_pos
        majority = train.filter(F.col("label") == 1.0)
        minority = train.filter(F.col("label") == 0.0)
    else:
        minority_label = 1.0
        minority_count, target_count = n_pos, n_neg
        majority = train.filter(F.col("label") == 0.0)
        minority = train.filter(F.col("label") == 1.0)
    copies, remainder = divmod(target_count, minority_count)
    repeated = minority.withColumn(
        "_replicate", F.explode(F.sequence(F.lit(1), F.lit(copies)))
    ).drop("_replicate")
    if remainder:
        extras = minority.orderBy(F.rand(OVER_SAMPLE_SEED)).limit(remainder)
        balanced_minority = repeated.unionByName(extras)
    else:
        balanced_minority = repeated
    result = majority.unionByName(balanced_minority).cache()
    actual = partition_summary(result)
    expected_hazardous = target_count if minority_label == 1.0 else n_pos
    expected_non_hazardous = target_count if minority_label == 0.0 else n_neg
    if actual["hazardous"] != expected_hazardous or actual["non_hazardous"] != expected_non_hazardous:
        result.unpersist()
        raise RuntimeError(f"Oversampling did not balance classes as expected: {actual}")
    return result, {"target_per_class": target_count, **{str(k): v for k, v in counts.items()}}


def undersample_training(train: DataFrame) -> tuple[DataFrame, dict[str, int]]:
    counts = {int(r["label"]): int(r["count"]) for r in train.groupBy("label").count().collect()}
    if set(counts) != {0, 1}:
        raise ValueError(f"Both classes are required for undersampling; train counts={counts}")
    n_neg, n_pos = counts[0], counts[1]
    minority_label = 1.0 if n_pos <= n_neg else 0.0
    majority_label = 0.0 if minority_label == 1.0 else 1.0
    minority_count = min(n_pos, n_neg)
    minority = train.filter(F.col("label") == minority_label)
    majority = train.filter(F.col("label") == majority_label)
    sampled_majority = majority.orderBy(F.rand(UNDER_SAMPLE_SEED)).limit(minority_count)
    result = minority.unionByName(sampled_majority).cache()
    actual = partition_summary(result)
    if actual["hazardous"] != minority_count or actual["non_hazardous"] != minority_count:
        result.unpersist()
        raise RuntimeError(f"Undersampling did not balance classes as expected: {actual}")
    return result, {"target_per_class": minority_count, **{str(k): v for k, v in counts.items()}}


def counts_from_columns(df: DataFrame, predicted_col: str) -> dict[str, int]:
    row = df.agg(
        F.sum(F.when((F.col("label") == 0.0) & (F.col(predicted_col) == 0.0), 1).otherwise(0)).alias("tn"),
        F.sum(F.when((F.col("label") == 0.0) & (F.col(predicted_col) == 1.0), 1).otherwise(0)).alias("fp"),
        F.sum(F.when((F.col("label") == 1.0) & (F.col(predicted_col) == 0.0), 1).otherwise(0)).alias("fn"),
        F.sum(F.when((F.col("label") == 1.0) & (F.col(predicted_col) == 1.0), 1).otherwise(0)).alias("tp"),
    ).first()
    return {k: int(row[k] or 0) for k in ("tn", "fp", "fn", "tp")}


def counts_at_threshold(scored: DataFrame, threshold: float) -> dict[str, int]:
    positive = vector_to_array(F.col("probability"))[1] >= F.lit(threshold)
    pred = scored.withColumn("_threshold_prediction", positive.cast("double"))
    return counts_from_columns(pred, "_threshold_prediction")


def metric_record(counts: dict[str, int], threshold: float | None = None) -> dict[str, Any]:
    tn, fp, fn, tp = (counts[k] for k in ("tn", "fp", "fn", "tp"))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    total = tn + fp + fn + tp
    return {
        "threshold": threshold,
        "accuracy": (tn + tp) / total if total else 0.0,
        "precision": precision, "recall": recall, "f1": f1,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "predicted_hazardous": fp + tp,
    }


def validation_threshold(model, validation: DataFrame) -> tuple[dict[str, Any], list[dict[str, Any]], float]:
    started = time.perf_counter()
    scored = model.transform(validation).cache()
    scored.count()
    score = vector_to_array(F.col("probability"))[1]
    expressions = []
    for threshold in THRESHOLDS:
        positive = score >= F.lit(threshold)
        prefix = f"t{int(threshold * 100):02d}"
        for key, condition in {
            "tn": (F.col("label") == 0.0) & (~positive),
            "fp": (F.col("label") == 0.0) & positive,
            "fn": (F.col("label") == 1.0) & (~positive),
            "tp": (F.col("label") == 1.0) & positive,
        }.items():
            expressions.append(F.sum(F.when(condition, 1).otherwise(0)).alias(f"{prefix}_{key}"))
    aggregate = scored.agg(*expressions).first()
    rows = []
    for threshold in THRESHOLDS:
        prefix = f"t{int(threshold * 100):02d}"
        counts = {key: int(aggregate[f"{prefix}_{key}"] or 0) for key in ("tn", "fp", "fn", "tp")}
        rows.append(metric_record(counts, threshold))
    scored.unpersist()
    elapsed = time.perf_counter() - started
    selected = sorted(rows, key=lambda r: (r["f1"], r["precision"], r["threshold"]), reverse=True)[0]
    return selected, rows, elapsed


def auc_metrics(scored: DataFrame) -> dict[str, float]:
    result = {}
    for name, metric in (("pr_auc", "areaUnderPR"), ("roc_auc", "areaUnderROC")):
        evaluator = BinaryClassificationEvaluator(
            labelCol="label", rawPredictionCol="rawPrediction", metricName=metric, numBins=0
        )
        result[name] = float(evaluator.evaluate(scored))
    return result


def fit_and_evaluate(
    spark, cfg, model_name: str, approach: str,
    train: DataFrame, validation: DataFrame, test: DataFrame,
    *, weight_col: str | None = None, threshold: float = 0.5,
    tune_threshold: bool = False, prep_seconds: float = 0.0,
) -> dict[str, Any]:
    assembler = VectorAssembler(inputCols=FEATURES, outputCol="features", handleInvalid="error")
    estimator = classifier(model_name, cfg, weight_col=weight_col)
    fit_start = time.perf_counter()
    model = Pipeline(stages=[assembler, estimator]).fit(train)
    fit_seconds = time.perf_counter() - fit_start
    training_distribution = partition_summary(train)
    selected, curve, validation_seconds = (None, [], 0.0)
    if tune_threshold:
        selected, curve, validation_seconds = validation_threshold(model, validation)
        threshold = float(selected["threshold"])
    eval_start = time.perf_counter()
    scored = model.transform(test).cache()
    scored.count()
    default_counts = counts_from_columns(scored, "prediction")
    default_metrics = metric_record(default_counts, 0.5)
    selected_counts = counts_at_threshold(scored, threshold)
    selected_metrics = metric_record(selected_counts, threshold)
    auc = auc_metrics(scored)
    scored.unpersist()
    test_seconds = time.perf_counter() - eval_start
    return {
        "approach": approach, "model": model_name,
        "fit_seconds": fit_seconds, "resampling_seconds": prep_seconds,
        "training_distribution": training_distribution,
        "validation_seconds": validation_seconds,
        "test_evaluation_seconds": test_seconds,
        "validation_threshold": selected,
        "validation_threshold_curve": curve,
        "selected_threshold": threshold,
        "test_default_threshold_metrics": default_metrics,
        "test_selected_metrics": {**selected_metrics, **auc},
        "test_default_threshold_auc": auc,
        "_test_validation_selected_metrics": {**selected_metrics, **auc},
    }


def historical_baseline() -> list[dict[str, Any]]:
    metrics_path = ROOT / "outputs" / "metrics" / "classification_metrics.json"
    diagnostic_path = ROOT / "outputs" / "experiments" / "recall_diagnostic" / "recall_diagnostic.json"
    if not metrics_path.is_file():
        return []
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    diagnostic = json.loads(diagnostic_path.read_text(encoding="utf-8")) if diagnostic_path.is_file() else {}
    result = []
    for model_name, values in metrics.get("metrics", {}).items():
        matrix = metrics.get("confusion_matrices", {}).get(model_name, [[None, None], [None, None]])
        counts = {"tn": matrix[0][0], "fp": matrix[0][1], "fn": matrix[1][0], "tp": matrix[1][1]}
        result.append({
            "model": model_name,
            "approach": "Submitted baseline (random row split; reference only)",
            "evaluation_protocol": "original random 80/20 split; test membership not persisted",
            "threshold": 0.5, "threshold_source": "submitted default",
            "accuracy": values.get("accuracy"), "precision": values.get("precision"),
            "recall": values.get("recall"), "f1": values.get("f1"),
            "roc_auc": values.get("roc_auc"),
            "pr_auc": diagnostic.get("models", {}).get(model_name, {}).get("pr_auc"),
            **counts, "predicted_hazardous": (counts["fp"] or 0) + (counts["tp"] or 0),
        })
    return result


def comparison_rows(results: dict[str, Any], historical: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = list(historical)
    partitions = results.get("partitions", {})
    train = partitions.get("train", {})
    validation = partitions.get("validation", {})
    test = partitions.get("test", {})
    for model_name, model_results in results.get("models", {}).items():
        for item in model_results:
            metrics = item["test_selected_metrics"]
            cm = metrics["confusion_matrix"]
            actual_train = item.get("training_distribution", train)
            rows.append({
                "model": model_name, "approach": item["approach"],
                "evaluation_protocol": "grouped 70/15/15 by neo_id; held-out test",
                "threshold": item["selected_threshold"],
                "threshold_source": "validation F1" if "validation threshold" in item["approach"] else "fixed default 0.50",
                "train_rows": actual_train.get("rows"), "train_non_hazardous": actual_train.get("non_hazardous"),
                "train_hazardous": actual_train.get("hazardous"),
                "validation_rows": validation.get("rows"), "validation_non_hazardous": validation.get("non_hazardous"),
                "validation_hazardous": validation.get("hazardous"),
                "test_rows": test.get("rows"), "test_non_hazardous": test.get("non_hazardous"),
                "test_hazardous": test.get("hazardous"),
                "accuracy": metrics["accuracy"], "precision": metrics["precision"],
                "recall": metrics["recall"], "f1": metrics["f1"],
                "pr_auc": metrics["pr_auc"], "roc_auc": metrics["roc_auc"],
                "tn": cm["tn"], "fp": cm["fp"], "fn": cm["fn"], "tp": cm["tp"],
                "predicted_hazardous": metrics["predicted_hazardous"],
                "fit_seconds": item["fit_seconds"], "resampling_seconds": item["resampling_seconds"],
                "validation_seconds": item["validation_seconds"],
                "test_evaluation_seconds": item["test_evaluation_seconds"],
            })
    return rows


def write_csv(rows: list[dict[str, Any]]) -> None:
    with (OUT / "comparison.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_readme(result: dict[str, Any], csv_rows: list[dict[str, Any]]) -> None:
    grouped = [r for r in csv_rows if r.get("evaluation_protocol", "").startswith("grouped")]
    completed = result.get("status") == "completed" and len(grouped) > 0
    lines = [
        "# AstroShield class imbalance experiment", "",
        f"Run status: **{result.get('status', 'unknown')}**.", "",
        "## Method", "",
        "Reuses the project's raw CSV loader, `clean_data`, five classification features, and configured MLlib hyperparameters. The seed-42 70/15/15 split hashes each `neo_id` into one partition (70/15/15 group buckets); overlap is explicitly checked. Class weights and both resampling methods are derived from training data only. The validation split chooses the unweighted model's threshold by F1 from 0.05 to 0.95 in 0.05 steps; test labels are never used for this choice.",
        "", "Oversampling duplicates minority training rows to the majority training count. Undersampling selects the same number of majority rows as minority rows using a fixed random seed. Class weights are inverse-frequency weights giving equal total weight to each class. No changes are made to the original models or outputs.",
        "", "## Results", "",
        "The CSV contains the submitted random-split baseline as a reference only, plus held-out grouped-split rows for all experiment approaches. Compare held-out approaches with one another; the submitted baseline protocol is not directly interchangeable because it used a row-wise split and its row membership was not saved.",
        "", "Hazardous is the positive class. Confusion counts are TN, FP, FN, TP. PR-AUC and ROC-AUC use continuous positive-class model scores. The threshold-optimized row is selected on validation data and evaluated once on the held-out test split.",
    ]
    if completed:
        best_pr = max(grouped, key=lambda r: r.get("pr_auc") or float("-inf"))
        best_recall = max(grouped, key=lambda r: r.get("recall") or float("-inf"))
        lines += [
            "", f"- Highest grouped held-out PR-AUC: **{best_pr['model']} / {best_pr['approach']}** ({best_pr['pr_auc']:.4f}).",
            f"- Highest grouped held-out recall: **{best_recall['model']} / {best_recall['approach']}** ({best_recall['recall']:.4f}, precision {best_recall['precision']:.4f}).",
            "- Use `comparison.csv` and `results.json` for all model/approach metrics and timings.",
        ]
    if result.get("error"):
        lines += ["", "## Run limitation", "", f"`{result['error']}`"]
    lines += [
        "", "## Limitations", "",
        "The grouped split changes the evaluation protocol from the submitted random split, so baseline numbers are references rather than like-for-like estimates. Hash-bucket allocation is deterministic by ID but row proportions can differ from group proportions when IDs have different observation counts. Threshold tuning optimizes validation F1 only and does not guarantee deployment utility. Random resampling changes the effective training class prior; predicted scores are not calibrated collision probabilities. Results depend on this dataset snapshot and fixed MLlib settings.",
        "", "## Reproduce", "",
        "From the project root in the configured environment: `python -B outputs/experiments/class_imbalance/run_experiment.py`. On Windows, set `JAVA_HOME`, `PYSPARK_PYTHON`, and a compatible Hadoop 3.4.1 `HADOOP_HOME` in the current PowerShell process before running if Spark requires them. The script refuses to overwrite existing result files.",
    ]
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    OUT.mkdir(parents=True, exist_ok=True)
    expected_outputs = ("comparison.csv", "results.json", "README.md")
    existing = [name for name in expected_outputs if (OUT / name).exists()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite existing experiment outputs: {existing}")

    cfg = load_config(ROOT / "config" / "config.yaml")
    result: dict[str, Any] = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "running",
        "dataset_path": str(ROOT / cfg.dataset_path),
        "positive_class": "hazardous (label=1)",
        "features": FEATURES,
        "split": {
            "method": "Spark xxhash64(neo_id, seed) modulo 10000",
            "seed": SPLIT_SEED,
            "group_bucket_ranges": {"train": "0-6999", "validation": "7000-8499", "test": "8500-9999"},
            "target_group_proportions": {"train": 0.70, "validation": 0.15, "test": 0.15},
            "row_level_manifest_saved": False,
        },
        "random_seeds": {"split": SPLIT_SEED, "estimators": cfg.seed, "oversampling": OVER_SAMPLE_SEED, "undersampling": UNDER_SAMPLE_SEED},
        "model_parameters": {
            "logistic_max_iter": int(cfg.classification.get("logistic_max_iter", 30)),
            "tree_max_depth": int(cfg.classification.get("tree_max_depth", 6)),
            "forest_trees": int(cfg.classification.get("forest_trees", 30)),
            "forest_max_depth": int(cfg.classification.get("forest_max_depth", 6)),
            "shuffle_partitions": cfg.shuffle_partitions,
            "spark_master": cfg.spark_master,
        },
        "partitions": {}, "group_overlap": {}, "models": {},
        "historical_baseline_note": "Original random-split membership was not saved. Submitted baseline metrics are provided as reference only; all experiment performance below uses the new grouped held-out test partition.",
    }
    spark = None
    parts = {}
    try:
        os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
        os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
        spark = create_spark_session(cfg.driver_memory, cfg.spark_master, cfg.shuffle_partitions)
        raw = load_dataset(spark, ROOT / cfg.dataset_path, acquire=False)
        cleaned = clean_data(raw).classification
        parts, overlap = assign_group_split(cleaned)
        result["group_overlap"] = {**overlap, "zero_overlap": all(x == 0 for x in overlap.values())}
        result["partitions"] = {name: partition_summary(part) for name, part in parts.items()}
        for name, summary in result["partitions"].items():
            if not summary["hazardous"] or not summary["non_hazardous"]:
                raise ValueError(f"Partition {name} does not contain both classes: {summary}")

        historical = historical_baseline()
        result["submitted_baseline_reference"] = historical
        for model_name in MODEL_NAMES:
            LOG.info("Running imbalance approaches for %s", model_name)
            model_rows = []
            result["models"][model_name] = model_rows

            # Grouped unweighted baseline. Its held-out predictions are also used
            # once for the separately validation-selected threshold row.
            baseline = fit_and_evaluate(
                spark, cfg, model_name, "Unweighted grouped baseline (0.50)",
                parts["train"], parts["validation"], parts["test"], tune_threshold=True,
            )
            selected_threshold = float(baseline["selected_threshold"])
            validation_selected_test = baseline.pop("_test_validation_selected_metrics")
            baseline["selected_threshold"] = 0.5
            baseline["approach"] = "Unweighted grouped baseline (0.50)"
            baseline["test_selected_metrics"] = {
                **baseline["test_default_threshold_metrics"],
                **baseline["test_default_threshold_auc"],
            }
            model_rows.append(baseline)
            tuned = dict(baseline)
            tuned["approach"] = "Unweighted baseline (validation threshold)"
            tuned["selected_threshold"] = selected_threshold
            # Both test operating points come from the same cached scored test
            # frame; only the validation-selected threshold differs.
            tuned["test_selected_metrics"] = validation_selected_test
            model_rows.append(tuned)

            weighted_start = time.perf_counter()
            weighted, weight_values = weighted_training(parts["train"])
            weighted.count()
            weighted_prep = time.perf_counter() - weighted_start
            weighted_result = fit_and_evaluate(
                spark, cfg, model_name, "Class weighted (0.50)", weighted,
                parts["validation"], parts["test"], weight_col="_class_weight", prep_seconds=weighted_prep,
            )
            weighted_result["class_weights"] = {str(k): v for k, v in weight_values.items()}
            weighted.unpersist()
            model_rows.append(weighted_result)

            over_start = time.perf_counter()
            over, over_info = oversample_training(parts["train"])
            over.count()
            over_prep = time.perf_counter() - over_start
            over_result = fit_and_evaluate(
                spark, cfg, model_name, "Random oversampling (0.50)", over,
                parts["validation"], parts["test"], prep_seconds=over_prep,
            )
            over_result["resampling_counts"] = over_info
            over.unpersist()
            model_rows.append(over_result)

            under_start = time.perf_counter()
            under, under_info = undersample_training(parts["train"])
            under.count()
            under_prep = time.perf_counter() - under_start
            under_result = fit_and_evaluate(
                spark, cfg, model_name, "Random undersampling (0.50)", under,
                parts["validation"], parts["test"], prep_seconds=under_prep,
            )
            under_result["resampling_counts"] = under_info
            under.unpersist()
            model_rows.append(under_result)
            result["models"][model_name] = model_rows

        result["status"] = "completed"
    except Exception as exc:
        result["status"] = "failed"
        result["error"] = f"{type(exc).__name__}: {exc}"
        LOG.exception("Class imbalance experiment failed")
    finally:
        for part in parts.values():
            try:
                part.unpersist()
            except Exception:
                pass
        stop_spark_session(spark)

    rows = comparison_rows(result, result.get("submitted_baseline_reference", historical_baseline()))
    write_csv(rows)
    result["comparison_rows"] = len(rows)
    (OUT / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    write_readme(result, rows)
    LOG.info("Experiment outputs written to %s", OUT)
    return 0 if result["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
```

**What it does and why AstroShield uses it:** Standalone experiment with deterministic grouped split, class weighting, random over/undersampling of training data, validation threshold selection and test evaluation for the three classifiers.

**Important lines and execution behavior:** Grouped hash assignment is by `neo_id`; balancing is restricted to training data. `weightCol` passes weights to estimators that support it. Oversampling repeats minority rows and samples a remainder; undersampling samples majority rows. Evaluations include threshold counts and binary AUC.

**Viva questions:** Viva: Why split by group? How do weighting and resampling differ? Why must the test set remain untouched?

## L. Spark evaluation and execution

### `outputs/experiments/recall_diagnostic/run_diagnostic.py` (lines 1-237)

**Extraction:** Saved model diagnostic, confusion/threshold summaries, AUC, Spark actions/cache.

```python
"""Read-only scoring diagnostic; writes new results only beside this script."""
from __future__ import annotations

import csv
import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pyspark.ml import PipelineModel
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.functions import vector_to_array
from pyspark.sql import DataFrame, functions as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.data_cleaning import clean_data  # noqa: E402
from src.data_loader import load_dataset  # noqa: E402
from src.spark_session import create_spark_session, stop_spark_session  # noqa: E402

THRESHOLDS = (0.50, 0.40, 0.30, 0.20, 0.10)
MODEL_DIRS = {
    "Logistic Regression": "logistic_regression_model",
    "Decision Tree": "decision_tree_model",
    "Random Forest": "random_forest_model",
}


def _count_confusion(pred: DataFrame, label_col: str, prediction_col: str) -> dict[str, int]:
    row = pred.agg(
        F.sum(F.when((F.col(label_col) == 0) & (F.col(prediction_col) == 0), 1).otherwise(0)).alias("tn"),
        F.sum(F.when((F.col(label_col) == 0) & (F.col(prediction_col) == 1), 1).otherwise(0)).alias("fp"),
        F.sum(F.when((F.col(label_col) == 1) & (F.col(prediction_col) == 0), 1).otherwise(0)).alias("fn"),
        F.sum(F.when((F.col(label_col) == 1) & (F.col(prediction_col) == 1), 1).otherwise(0)).alias("tp"),
    ).first()
    return {key: int(row[key] or 0) for key in ("tn", "fp", "fn", "tp")}


def _threshold_counts(pred: DataFrame) -> dict[float, dict[str, int]]:
    score = vector_to_array(F.col("probability"))[1]
    aggregates = []
    for threshold in THRESHOLDS:
        positive = score > F.lit(threshold)
        prefix = f"t{int(threshold * 100):02d}"
        conditions = {
            "tn": (F.col("label") == 0) & (~positive),
            "fp": (F.col("label") == 0) & positive,
            "fn": (F.col("label") == 1) & (~positive),
            "tp": (F.col("label") == 1) & positive,
        }
        for key, condition in conditions.items():
            aggregates.append(F.sum(F.when(condition, 1).otherwise(0)).alias(f"{prefix}_{key}"))
    row = pred.agg(*aggregates).first()
    return {
        threshold: {
            key: int(row[f"t{int(threshold * 100):02d}_{key}"] or 0)
            for key in ("tn", "fp", "fn", "tp")
        }
        for threshold in THRESHOLDS
    }


def _scores(counts: dict[str, int], threshold: float) -> dict[str, Any]:
    tn, fp, fn, tp = (counts[k] for k in ("tn", "fp", "fn", "tp"))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "threshold": threshold,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "true_positive": tp,
        "predicted_hazardous": tp + fp,
    }


def _save_results(result: dict[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "recall_diagnostic.json").write_text(
        json.dumps(result, indent=2, allow_nan=False), encoding="utf-8"
    )
    with (output_dir / "threshold_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        columns = ["model", "pr_auc", "threshold", "precision", "recall", "f1", "tn", "fp", "fn", "tp", "predicted_hazardous"]
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for model_name, model_result in result["models"].items():
            for row in model_result["thresholds"]:
                cm = row["confusion_matrix"]
                writer.writerow({
                    "model": model_name, "pr_auc": model_result["pr_auc"],
                    "threshold": row["threshold"], "precision": row["precision"],
                    "recall": row["recall"], "f1": row["f1"],
                    "tn": cm[0][0], "fp": cm[0][1], "fn": cm[1][0], "tp": cm[1][1],
                    "predicted_hazardous": row["predicted_hazardous"],
                })

    lines = [
        "# AstroShield classification recall diagnostic",
        "",
        "## Scope and reproducibility",
        "",
        "This is a threshold diagnostic on the reconstructed seed-42 80/20 test split. It loads the existing fitted models and does not retrain them. The submitted baseline files are not changed.",
        "",
        f"- Split check: **{result['split_verification']['status']}**; test rows: {result['split_verification']['test_rows']:,}.",
        f"- Baseline default predictions reproduce the submitted confusion matrices exactly: **{result['split_verification']['baseline_confusions_match']}**.",
        "- Threshold 0.50 is checked against the original model `prediction` output; the other thresholds are calculated from the positive-class score.",
        "- PR-AUC uses Spark's `areaUnderPR` evaluator on `rawPrediction` with `numBins=0` (no curve down-sampling).",
        "",
        "## Results",
        "",
        "Positive class is hazardous. Confusion matrix rows are actual [non-hazardous, hazardous], columns are predicted [non-hazardous, hazardous].",
        "",
        "| Model | PR-AUC | Threshold | Precision | Recall | F1 | TN | FP | FN | TP | Predicted hazardous |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for model_name, model_result in result["models"].items():
        for row in model_result["thresholds"]:
            cm = row["confusion_matrix"]
            lines.append(
                f"| {model_name} | {model_result['pr_auc']:.4f} | {row['threshold']:.2f} | "
                f"{row['precision']:.4f} | {row['recall']:.4f} | {row['f1']:.4f} | "
                f"{cm[0][0]} | {cm[0][1]} | {cm[1][0]} | {cm[1][1]} | {row['predicted_hazardous']} |"
            )
    lines += [
        "",
        "## Interpretation limits",
        "",
        "Lowering a threshold generally predicts more hazardous cases, which can raise recall while reducing precision. This table explores that trade-off; it does not identify an unbiased best threshold. Any threshold chosen after inspecting these test results must be selected and assessed using separate validation data, followed by a final untouched test evaluation.",
        "",
        "The original test-row membership was not persisted. This diagnostic reconstructs it using the existing raw CSV, the unchanged project cleaner, Spark 4.0.5, the configured local Spark settings, and `randomSplit([0.8, 0.2], seed=42)`. Exact baseline confusion-matrix agreement is used as a strong check of split/model reproduction, but is not a stored row-by-row split manifest.",
    ]
    (output_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(ROOT / "config" / "config.yaml")
    output_dir = Path(__file__).resolve().parent
    baseline_path = ROOT / "outputs" / "metrics" / "classification_metrics.json"
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    for model_dir in MODEL_DIRS.values():
        if not (ROOT / "outputs" / "models" / model_dir / "metadata").is_dir():
            raise FileNotFoundError(f"Required saved model is missing: {model_dir}")

    spark = None
    original_cwd = Path.cwd()
    # Keep Spark's default warehouse and local spill paths inside this isolated
    # experiment directory instead of the project root.
    os.environ["SPARK_LOCAL_DIRS"] = str(output_dir / "_spark_local")
    os.chdir(output_dir)
    try:
        spark = create_spark_session(cfg.driver_memory, cfg.spark_master, cfg.shuffle_partitions)
        raw = load_dataset(spark, ROOT / cfg.dataset_path)
        cleaned = clean_data(raw)
        train, test = cleaned.classification.randomSplit([cfg.train_ratio, 1 - cfg.train_ratio], seed=cfg.seed)
        train, test = train.cache(), test.cache()
        train_rows, test_rows = train.count(), test.count()

        model_results: dict[str, Any] = {}
        default_confusions: dict[str, list[list[int]]] = {}
        baseline_matches = True
        for display_name, model_dir in MODEL_DIRS.items():
            model = PipelineModel.load(str(ROOT / "outputs" / "models" / model_dir))
            scored = model.transform(test)
            default_counts = _count_confusion(scored, "label", "prediction")
            default_confusion = [
                [default_counts["tn"], default_counts["fp"]],
                [default_counts["fn"], default_counts["tp"]],
            ]
            default_confusions[display_name] = default_confusion
            expected_confusion = baseline["confusion_matrices"][display_name]
            baseline_matches &= default_confusion == expected_confusion

            evaluator = BinaryClassificationEvaluator(
                labelCol="label", rawPredictionCol="rawPrediction",
                metricName="areaUnderPR", numBins=0,
            )
            pr_auc = float(evaluator.evaluate(scored))
            counts_by_threshold = _threshold_counts(scored)
            threshold_rows = [_scores(counts_by_threshold[t], t) for t in THRESHOLDS]
            model_results[display_name] = {
                "submitted_baseline": baseline["metrics"][display_name],
                "reproduced_default_confusion_matrix": default_confusion,
                "pr_auc": pr_auc,
                "thresholds": threshold_rows,
            }

        expected_test_rows = sum(sum(row) for row in baseline["confusion_matrices"]["Logistic Regression"])
        split_ok = test_rows == expected_test_rows
        if not baseline_matches or not split_ok:
            raise RuntimeError(
                "Reconstructed split/model predictions did not exactly match the submitted baseline. "
                f"No diagnostic metrics were written. test_rows={test_rows}, expected={expected_test_rows}, "
                f"confusions_match={baseline_matches}."
            )

        result = {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "dataset_path": str(ROOT / cfg.dataset_path),
            "models_loaded_from": str(ROOT / "outputs" / "models"),
            "models_retrained": False,
            "seed": cfg.seed,
            "train_ratio": cfg.train_ratio,
            "train_rows": train_rows,
            "test_rows": test_rows,
            "thresholds": list(THRESHOLDS),
            "positive_class": "hazardous (label=1)",
            "split_verification": {
                "status": "reconstructed; baseline match verified",
                "test_rows": test_rows,
                "expected_test_rows_from_baseline": expected_test_rows,
                "baseline_confusions_match": baseline_matches,
                "note": "No row-level split manifest was saved; exact confusion agreement is the reproduction check.",
            },
            "evaluation_note": "Exploratory threshold sweep on this test set; any threshold selected after viewing it requires separate validation before final evaluation.",
            "models": model_results,
        }
        _save_results(result, output_dir)
        logging.info("Saved isolated recall diagnostic to %s", output_dir)
        return 0
    finally:
        stop_spark_session(spark)
        os.chdir(original_cwd)


if __name__ == "__main__":
    raise SystemExit(main())
```

**What it does and why AstroShield uses it:** Recreates the original random split, loads saved classifier pipelines, and computes threshold-dependent confusion counts/ROC diagnostics against stored metrics.

**Important lines and execution behavior:** This diagnostic is analysis code, not the production training pipeline. It uses `PipelineModel.load`, caches split frames, and evaluates scores across configured thresholds.

**Viva questions:** Viva: Why reconstruct a split? What makes a diagnostic different from model training?

### `outputs/experiments/grouped_validation/run_grouped_validation.py` (lines 1-278)

**Extraction:** Grouped validation, threshold selection, AUC, Spark actions/cache.

```python
"""Grouped validation for AstroShield classification, isolated from baseline outputs."""
from __future__ import annotations

import csv
import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pyspark.ml import Pipeline
from pyspark.ml.classification import (
    DecisionTreeClassifier,
    LogisticRegression,
    RandomForestClassifier,
)
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.sql import DataFrame, functions as F

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.data_cleaning import clean_data  # noqa: E402
from src.data_loader import load_dataset  # noqa: E402
from src.spark_session import create_spark_session, stop_spark_session  # noqa: E402
from src.classification import FEATURES  # noqa: E402

THRESHOLDS = [round(i / 100, 2) for i in range(10, 91, 5)]
SPLIT_SEED = 42
LOG = logging.getLogger("grouped_validation")


def _counts(df: DataFrame, prediction_col: str) -> dict[str, int]:
    agg = df.agg(
        F.sum(F.when((F.col("label") == 0) & (F.col(prediction_col) == 0), 1).otherwise(0)).alias("tn"),
        F.sum(F.when((F.col("label") == 0) & (F.col(prediction_col) == 1), 1).otherwise(0)).alias("fp"),
        F.sum(F.when((F.col("label") == 1) & (F.col(prediction_col) == 0), 1).otherwise(0)).alias("fn"),
        F.sum(F.when((F.col("label") == 1) & (F.col(prediction_col) == 1), 1).otherwise(0)).alias("tp"),
    ).first()
    return {k: int(agg[k] or 0) for k in ("tn", "fp", "fn", "tp")}


def _metrics(counts: dict[str, int]) -> dict[str, Any]:
    tn, fp, fn, tp = (counts[k] for k in ("tn", "fp", "fn", "tp"))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    total = tn + fp + fn + tp
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": (tn + tp) / total if total else 0.0,
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "predicted_hazardous": fp + tp,
    }


def _partition_summary(df: DataFrame) -> dict[str, Any]:
    r = df.agg(
        F.count(F.lit(1)).alias("rows"),
        F.countDistinct("neo_id").alias("groups"),
        F.sum(F.when(F.col("label") == 1, 1).otherwise(0)).alias("hazardous_rows"),
        F.sum(F.when(F.col("label") == 0, 1).otherwise(0)).alias("non_hazardous_rows"),
    ).first()
    rows = int(r.rows)
    hazardous = int(r.hazardous_rows or 0)
    return {
        "rows": rows,
        "groups": int(r.groups),
        "hazardous_rows": hazardous,
        "non_hazardous_rows": int(r.non_hazardous_rows or 0),
        "hazardous_rate": hazardous / rows if rows else 0.0,
    }


def _threshold_counts(scored: DataFrame) -> list[dict[str, Any]]:
    score = vector_to_array(F.col("probability"))[1]
    expressions = []
    for threshold in THRESHOLDS:
        positive = score >= F.lit(threshold)
        prefix = f"t{int(threshold * 100):02d}"
        for key, condition in {
            "tn": (F.col("label") == 0) & (~positive),
            "fp": (F.col("label") == 0) & positive,
            "fn": (F.col("label") == 1) & (~positive),
            "tp": (F.col("label") == 1) & positive,
        }.items():
            expressions.append(F.sum(F.when(condition, 1).otherwise(0)).alias(f"{prefix}_{key}"))
    row = scored.agg(*expressions).first()
    result = []
    for threshold in THRESHOLDS:
        prefix = f"t{int(threshold * 100):02d}"
        counts = {k: int(row[f"{prefix}_{k}"] or 0) for k in ("tn", "fp", "fn", "tp")}
        result.append({"threshold": threshold, **_metrics(counts)})
    return result


def _auc(scored: DataFrame, metric: str) -> float:
    return float(BinaryClassificationEvaluator(
        labelCol="label", rawPredictionCol="rawPrediction", metricName=metric, numBins=0
    ).evaluate(scored))


def _make_models(seed: int, params: dict[str, Any]) -> dict[str, Any]:
    return {
        "Logistic Regression": LogisticRegression(
            maxIter=int(params.get("logistic_max_iter", 30)),
            labelCol="label", featuresCol="features",
        ),
        "Decision Tree": DecisionTreeClassifier(
            maxDepth=int(params.get("tree_max_depth", 6)),
            labelCol="label", featuresCol="features", seed=seed,
        ),
        "Random Forest": RandomForestClassifier(
            numTrees=int(params.get("forest_trees", 30)),
            maxDepth=int(params.get("forest_max_depth", 6)),
            labelCol="label", featuresCol="features", seed=seed,
        ),
    }


def _write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _write_summary(result: dict[str, Any]) -> None:
    lines = [
        "# AstroShield grouped classification validation", "",
        "## Status and method", "",
        f"- Run status: **{result['status']}**.",
        f"- Deterministic split: Spark `xxhash64(neo_id, seed={SPLIT_SEED})` modulo 10,000; ranges 0–6,999 train, 7,000–8,499 validation, 8,500–9,999 test.",
        f"- Group overlap: **{result.get('group_overlap', {}).get('zero_overlap', 'not verified')}**.",
        f"- Features: `{', '.join(result.get('features', []))}`. Classifier settings are taken from project config; preprocessing uses the existing `clean_data` and feature assembler.",
        "- Validation F1 alone selects each threshold from 0.10 to 0.90 in 0.05 increments. The held-out test is scored once per fitted model after selection.",
        "- No balancing or class weights are applied because the baseline classifiers do not use them.", "",
        "## Partition composition", "",
        "| Partition | Rows | neo_id groups | Non-hazardous | Hazardous | Hazardous rate |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in ("train", "validation", "test"):
        p = result.get("partitions", {}).get(name)
        if p:
            lines.append(f"| {name.title()} | {p['rows']} | {p['groups']} | {p['non_hazardous_rows']} | {p['hazardous_rows']} | {p['hazardous_rate']:.4f} |")
    lines += ["", "## Held-out test results", "",
        "| Model | Selected threshold | Default precision | Default recall | Default F1 | Default accuracy | Selected precision | Selected recall | Selected F1 | Selected accuracy | PR-AUC | ROC-AUC | Predicted hazardous |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, m in result.get("models", {}).items():
        d, s = m["test_default_threshold"], m["test_selected_threshold"]
        lines.append(f"| {name} | {m['selected_threshold']:.2f} | {d['precision']:.4f} | {d['recall']:.4f} | {d['f1']:.4f} | {d['accuracy']:.4f} | {s['precision']:.4f} | {s['recall']:.4f} | {s['f1']:.4f} | {s['accuracy']:.4f} | {m['test_pr_auc']:.4f} | {m['test_roc_auc']:.4f} | {s['predicted_hazardous']} |")
    lines += ["", "## Baseline comparison and interpretation", "",
        "The submitted baseline used a row-wise random 80/20 split and pre-existing fitted models. This experiment retrains on a deterministic group-wise 70/15/15 split, keeping every `neo_id` in one partition. Metrics are therefore not directly interchangeable; differences can reflect split protocol, group leakage control, and retraining variation. These results do not replace or amend the submitted baseline.",
        "", "Thresholds are selected on validation data only. Test metrics are a single held-out assessment; do not use them to retune thresholds. Reproduce with `python -B outputs/experiments/grouped_validation/run_grouped_validation.py` using the configured PySpark/Spark environment. All files and Spark scratch paths are confined to this experiment directory."]
    if result.get("error"):
        lines += ["", "## Failure details", "", f"`{result['error']}`"]
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if any((OUT / name).exists() for name in ("grouped_validation.json", "threshold_metrics.csv", "test_metrics.csv", "README.md")):
        raise FileExistsError(f"Refusing to overwrite existing experiment output in {OUT}")
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = load_config(ROOT / "config" / "config.yaml")
    result: dict[str, Any] = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "running", "dataset_path": str(ROOT / cfg.dataset_path),
        "split_seed": SPLIT_SEED, "split_method": "xxhash64(neo_id, seed) modulo 10000",
        "threshold_grid": THRESHOLDS, "features": FEATURES,
        "model_parameters": {
            "logistic_max_iter": int(cfg.classification.get("logistic_max_iter", 30)),
            "tree_max_depth": int(cfg.classification.get("tree_max_depth", 6)),
            "forest_trees": int(cfg.classification.get("forest_trees", 30)),
            "forest_max_depth": int(cfg.classification.get("forest_max_depth", 6)),
            "estimator_seed": cfg.seed,
        },
        "partitions": {}, "models": {},
    }
    spark = None
    old_cwd = Path.cwd()
    old_local_dirs = os.environ.get("SPARK_LOCAL_DIRS")
    try:
        os.environ["SPARK_LOCAL_DIRS"] = str(OUT / "_spark_local")
        os.chdir(OUT)
        spark = create_spark_session(cfg.driver_memory, cfg.spark_master, cfg.shuffle_partitions)
        raw = load_dataset(spark, ROOT / cfg.dataset_path, acquire=False)
        cleaned = clean_data(raw).classification
        if cleaned.filter(F.col("neo_id").isNull()).limit(1).count():
            raise ValueError("Cannot group-split: cleaned classification rows contain null neo_id")
        bucket = F.pmod(F.xxhash64(F.col("neo_id"), F.lit(SPLIT_SEED)), F.lit(10000))
        tagged = cleaned.withColumn("_split_bucket", bucket).withColumn(
            "_partition",
            F.when(F.col("_split_bucket") < 7000, "train")
             .when(F.col("_split_bucket") < 8500, "validation")
             .otherwise("test"),
        ).cache()
        tagged.count()
        overlap = {}
        for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
            a = tagged.filter(F.col("_partition") == left).select("neo_id").distinct()
            b = tagged.filter(F.col("_partition") == right).select("neo_id").distinct()
            overlap[f"{left}_{right}"] = a.join(b, "neo_id", "inner").count()
        result["group_overlap"] = {**overlap, "zero_overlap": all(v == 0 for v in overlap.values())}
        if not result["group_overlap"]["zero_overlap"]:
            raise RuntimeError(f"neo_id overlap found: {overlap}")
        parts = {name: tagged.filter(F.col("_partition") == name).drop("_split_bucket", "_partition").cache()
                 for name in ("train", "validation", "test")}
        for name, part in parts.items():
            result["partitions"][name] = _partition_summary(part)
        assembler = VectorAssembler(inputCols=FEATURES, outputCol="features", handleInvalid="error")
        for name, estimator in _make_models(cfg.seed, cfg.classification).items():
            LOG.info("Fitting %s on training partition only", name)
            model = Pipeline(stages=[assembler, estimator]).fit(parts["train"])
            validation_scored = model.transform(parts["validation"]).cache()
            curve = _threshold_counts(validation_scored)
            # On an F1 tie, prefer the higher threshold to avoid needless positive predictions.
            selected = sorted(curve, key=lambda x: (x["f1"], x["threshold"]), reverse=True)[0]
            validation_scored.unpersist()
            LOG.info("Scoring held-out test once for %s", name)
            test_scored = model.transform(parts["test"]).cache()
            default_counts = _counts(test_scored, "prediction")
            score = vector_to_array(F.col("probability"))[1]
            selected_scored = test_scored.withColumn("_selected_prediction", (score >= F.lit(selected["threshold"])).cast("double"))
            selected_counts = _counts(selected_scored, "_selected_prediction")
            result["models"][name] = {
                "validation_selected_threshold": selected["threshold"],
                "validation_selected_metrics": {k: selected[k] for k in ("precision", "recall", "f1", "accuracy", "predicted_hazardous", "confusion_matrix")},
                "validation_threshold_metrics": curve,
                "test_default_threshold": _metrics(default_counts),
                "test_selected_threshold": _metrics(selected_counts),
                "test_selected_threshold_value": selected["threshold"],
                "test_pr_auc": _auc(test_scored, "areaUnderPR"),
                "test_roc_auc": _auc(test_scored, "areaUnderROC"),
            }
            test_scored.unpersist()
        for part in parts.values():
            part.unpersist()
        tagged.unpersist()
        result["status"] = "completed"
        _write_csv(OUT / "threshold_metrics.csv", [
            {"model": n, **row} for n, m in result["models"].items() for row in m["validation_threshold_metrics"]
        ], ["model", "threshold", "precision", "recall", "f1", "accuracy", "tn", "fp", "fn", "tp", "predicted_hazardous", "confusion_matrix"])
        test_rows = []
        for n, m in result["models"].items():
            for label, key in (("default_0.50", "test_default_threshold"), ("validation_selected", "test_selected_threshold")):
                test_rows.append({"model": n, "evaluation": label, "threshold": 0.5 if label == "default_0.50" else m["selected_threshold_value"], **m[key], "pr_auc": m["test_pr_auc"], "roc_auc": m["test_roc_auc"]})
        _write_csv(OUT / "test_metrics.csv", test_rows, ["model", "evaluation", "threshold", "precision", "recall", "f1", "accuracy", "tn", "fp", "fn", "tp", "predicted_hazardous", "confusion_matrix", "pr_auc", "roc_auc"])
        (OUT / "grouped_validation.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
        _write_summary(result)
        return 0
    except Exception as exc:
        result["status"] = "failed"
        result["error"] = f"{type(exc).__name__}: {exc}"
        (OUT / "grouped_validation.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
        _write_summary(result)
        LOG.exception("Grouped validation failed")
        return 1
    finally:
        stop_spark_session(spark)
        os.chdir(old_cwd)
        if old_local_dirs is None:
            os.environ.pop("SPARK_LOCAL_DIRS", None)
        else:
            os.environ["SPARK_LOCAL_DIRS"] = old_local_dirs


if __name__ == "__main__":
    raise SystemExit(main())
```

**What it does and why AstroShield uses it:** Standalone group-wise 70/15/15 experiment. It creates deterministic buckets from `neo_id`, checks overlap, fits on train, selects threshold on validation, and evaluates test once.

**Important lines and execution behavior:** `xxhash64` plus modulo produces stable buckets; `.distinct()` and join count verify no ID overlap. Threshold tie-break prefers higher threshold. Test results do not select thresholds.

**Viva questions:** Viva: Why three partitions? How is data leakage checked? Why select threshold on validation only?

### `tests/test_data_audit.py` (lines 1-15)

**Extraction:** Test-only Spark session and DataFrame construction.

```python
import pytest
import shutil
pyspark=pytest.importorskip("pyspark")
from pyspark.sql import SparkSession
from src.data_audit import audit_dataframe

@pytest.mark.skipif(shutil.which("java") is None, reason="Java runtime is required for Spark tests")
def test_audit_counts_repeated_ids_and_duplicates():
    spark=SparkSession.builder.master("local[2]").appName("audit-test").config("spark.ui.enabled","false").getOrCreate()
    try:
        df=spark.createDataFrame([(1,"x",20.,.1,.2,"Earth",10.,100.,False),(1,"x",20.,.1,.2,"Earth",10.,100.,False),(1,"y",19.,.2,.3,"Earth",12.,200.,True)],"neo_id int, name string, absolute_magnitude double, estimated_diameter_min double, estimated_diameter_max double, orbiting_body string, relative_velocity double, miss_distance double, is_hazardous boolean")
        result=audit_dataframe(df)
        assert result["raw_record_count"]==3 and result["exact_duplicate_rows"]==1
        assert result["distinct_neo_id_count"]==1 and result["repeated_neo_id_count"]==1
    finally: spark.stop()
```

**What it does and why AstroShield uses it:** Test-only Spark fixture code constructs a local DataFrame with duplicate rows and repeated IDs and asserts audit counts.

**Important lines and execution behavior:** This code is not invoked by the application pipeline. `pytest.importorskip` skips when PySpark is unavailable; Java absence is also marked as a skip.

**Viva questions:** Viva: What does this test distinguish between exact duplicate rows and repeated IDs?

### `tests/test_data_cleaning.py` (lines 1-18)

**Extraction:** Test-only Spark session and DataFrame construction.

```python
import pytest
import shutil
pyspark=pytest.importorskip("pyspark")
from pyspark.sql import SparkSession
from src.data_cleaning import clean_data

@pytest.fixture(scope="module")
def spark():
    s=SparkSession.builder.master("local[2]").appName("AstroShield-unit").config("spark.ui.enabled","false").getOrCreate(); yield s; s.stop()

@pytest.mark.skipif(shutil.which("java") is None, reason="Java runtime is required for Spark tests")
def test_exact_duplicates_removed_but_repeated_ids_preserved(spark):
    cols=["neo_id","name","absolute_magnitude","estimated_diameter_min","estimated_diameter_max","orbiting_body","relative_velocity","miss_distance","is_hazardous"]
    rows=[(1,"A",20.,.1,.2,"Earth",10.,100.,False),(1,"A",20.,.1,.2,"Earth",10.,100.,False),(1,"A",19.,.2,.3,"Earth",12.,200.,True)]
    result=clean_data(spark.createDataFrame(rows,cols))
    assert result.summary["exact_duplicates_removed"]==1
    assert result.all_rows.count()==2
    assert result.all_rows.filter("neo_id = 1").count()==2
```

**What it does and why AstroShield uses it:** Test-only Spark fixture creates local Spark and tests duplicate removal while retaining repeated IDs.

**Important lines and execution behavior:** The fixture stops Spark after the module. This verifies the production cleaner with a tiny in-memory DataFrame.

**Viva questions:** Viva: Why is a repeated ID retained when the full records differ?

**dashboard_support.py** - source already included above; Dashboard-only Spark operations: model loading and scoring; detailed source above.

### `dashboard.py` (lines 49?72)

**Extraction:** Relevant Streamlit integration: session initialization and scoring path. Spark work is delegated to dashboard_support.py.

```python
def saved_classifier_resource(model_name: str, hadoop_home: str, _spark):
    """Load each fitted pipeline once; underscore excludes the Spark object from hashing."""
    return load_saved_classifier(_spark, model_name)


def initialize_saved_models(hadoop_home: str):
    """Warm the cached session and per-model resources, with visible progress."""
    models = {}
    with st.status("Initializing saved Spark classifiers…", expanded=True) as status:
        try:
            st.write("Starting or reusing the local SparkSession…")
            spark = spark_session_resource(hadoop_home)
            st.write(f"Spark {spark.version} session ready; loading fitted pipelines…")
            for model_name in MODEL_PATHS:
                st.write(f"Loading or reusing {model_name}…")
                models[model_name] = saved_classifier_resource(model_name, hadoop_home, spark)
            explanations = feature_influence(models)
            st.session_state["model_initialization"] = "ready"
            st.session_state["model_initialization_error"] = None
            st.session_state["model_explanations"] = explanations
            st.session_state["model_spark_version"] = spark.version
            status.update(label="Saved models ready", state="complete", expanded=False)
        except Exception:
            status.update(label="Model initialization failed", state="error", expanded=True)
```

### `dashboard.py` (lines 267?361)

**Extraction:** Relevant Streamlit integration: session initialization and scoring path. Spark work is delegated to dashboard_support.py.

```python
    page_header("Scoring workspace · saved Spark pipelines", "Asteroid Analyzer", "Score one hypothetical or user-specified observation with the three existing fitted classifiers. Model scores are classifier outputs, not calibrated collision probabilities.")
    mode = st.radio(
        "Prediction mode",
        ["Without Optimization", "With Optimization"],
        horizontal=True,
        label_visibility="collapsed",
        key="analyzer-prediction-mode",
    )
    if mode == "With Optimization":
        st.markdown('<div class="eyebrow">EXPERIMENTAL RESULTS · NOT LIVE PREDICTIONS</div>', unsafe_allow_html=True)
        st.subheader("Optimization techniques")
        techniques = st.columns(4)
        technique_details = [
            ("Class weighting", "Weight classes inversely to their frequency."),
            ("Random oversampling", "Duplicate minority-class training samples."),
            ("Random undersampling", "Reduce majority-class training samples."),
            ("Validation-based threshold", "Choose the threshold using validation F1."),
        ]
        for column, (title, description) in zip(techniques, technique_details):
            with column, st.container(border=True):
                panel_title(title)
                st.markdown(description)

        st.markdown('<div class="eyebrow">BEST EXPERIMENTAL RESULTS</div>', unsafe_allow_html=True)
        highlights = st.columns(3)
        highlights[0].metric("Highest recall", "98.72%", help="Random Forest · random undersampling")
        highlights[1].metric("Highest PR-AUC", "0.5064", help="Random Forest · random oversampling")
        highlights[2].metric("Highest F1", "0.5077", help="Decision Tree · random oversampling")
        st.caption(
            "Higher recall catches more hazardous cases, but usually flags more non-hazardous cases and lowers precision; "
            "the highest-recall result had 33.66% precision."
        )
        st.caption("Precomputed evaluation results only. Optimized models are not connected, so this mode does not score observations.")
        footer()
        return

    ready = st.session_state.get("model_initialization") == "ready"
    init_error = st.session_state.get("model_initialization_error")
    if ready:
        st.success(f"MODEL STATUS: READY · Spark {st.session_state.get('model_spark_version', 'session reused')} · 3 fitted pipelines cached")
    elif init_error:
        state_well("Model initialization failed", init_error, "error")
        st.warning("Initialization can be retried. Successfully cached models and the SparkSession are reused; a model that failed to load is retried.")
    else:
        st.info("MODEL STATUS: NOT INITIALIZED · Initialize once before submitting predictions.")
    init_label = "RETRY MODEL INITIALIZATION" if init_error else ("MODELS READY · REUSE CACHED MODELS" if ready else "INITIALIZE MODELS")
    if st.button(init_label, type="primary", key="initialize-saved-models", help="Creates or reuses one SparkSession and loads the three saved pipelines into Streamlit's resource cache."):
        try:
            with st.spinner("Preparing cached Spark session and saved classifiers…"):
                initialize_saved_models(os.environ.get("HADOOP_HOME", ""))
            st.success("All three saved models are initialized and cached. Predictions will reuse these resources.")
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            st.session_state["model_initialization"] = "error"
            st.session_state["model_initialization_error"] = message
            st.error("Model initialization failed. No model was retrained. Correct the runtime issue and retry.")
            state_well("Initialization details", message, "error")
    demo = st.toggle("Demo mode · illustrative example values", value=False, help="Applies a labelled example observation; it is not a live NASA object or an alert.")
    demo_values = {"absolute_magnitude": 22.0, "estimated_diameter_min": 0.12, "estimated_diameter_max": 0.27, "relative_velocity": 48_000.0, "miss_distance": 36_000_000.0}
    if demo and not st.session_state.get("_demo_applied", False):
        for key, value in demo_values.items(): st.session_state[f"input_{key}"] = value
        st.session_state["_demo_applied"] = True
    if not demo: st.session_state["_demo_applied"] = False
    if demo: st.info("DEMO MODE: values below are an illustrative input example, not a real-time object or collision alert.")
    with st.form("asteroid-analyzer-form"):
        c1, c2, c3 = st.columns(3)
        magnitude = c1.number_input("Absolute magnitude (H)", min_value=-10.0, max_value=50.0, value=20.0, step=0.1, key="input_absolute_magnitude", help="Lower absolute magnitude usually corresponds to a brighter/larger object; model association is not causal evidence.")
        dmin = c2.number_input("Minimum estimated diameter (km)", min_value=0.0, max_value=100.0, value=0.1, step=0.01, format="%.4f", key="input_estimated_diameter_min")
        dmax = c3.number_input("Maximum estimated diameter (km)", min_value=0.0, max_value=100.0, value=0.2, step=0.01, format="%.4f", key="input_estimated_diameter_max")
        c4, c5 = st.columns(2)
        velocity = c4.number_input("Relative velocity (km/h)", min_value=0.0, max_value=1_000_000.0, value=45_000.0, step=100.0, key="input_relative_velocity")
        distance = c5.number_input("Miss distance (km)", min_value=0.0, max_value=1_000_000_000.0, value=35_000_000.0, step=100_000.0, key="input_miss_distance")
        submitted = st.form_submit_button("ANALYZE OBSERVATION", type="primary", use_container_width=True)
    if submitted:
        if dmin > dmax:
            st.error("Minimum estimated diameter must not exceed maximum estimated diameter.")
        elif st.session_state.get("model_initialization") != "ready":
            st.error("Initialize the saved classifiers above before analyzing an observation.")
        else:
            hadoop_home = os.environ.get("HADOOP_HOME", "")
            try:
                with st.spinner("Scoring with the initialized classifiers…"):
                    spark = spark_session_resource(hadoop_home)
                    models = {name: saved_classifier_resource(name, hadoop_home, spark) for name in MODEL_PATHS}
                    row = dict(zip(FEATURES, [magnitude, dmin, dmax, velocity, distance]))
                    scored = score_saved_models(spark, models, row)
                st.session_state["analyzer_result"] = {"scores": scored, "input": row}
            except Exception as exc:
                st.session_state.pop("analyzer_result", None)
                msg = f"{type(exc).__name__}: {exc}"
                st.error("Saved-model scoring is unavailable in this session.")
                state_well("Model load or scoring failed", msg + " Check that the model artifacts are present and that this Spark/Windows session has the matching Hadoop 3.4.1 native support configured.", "error")
    result = st.session_state.get("analyzer_result")
    if result:
        st.divider()
```

**What it does and why AstroShield uses it:** Spark source supporting the listed workflow.

**Important lines and execution behavior:** See named parameters and Spark actions in the exact source.

**Viva questions:** Viva: Which operations are transformations and which are actions?

## Concepts not implemented (useful viva theory)

- **Multiclass classification:** not implemented; the target is binary hazardous/non-hazardous. No `MulticlassClassificationEvaluator` import/use was found.
- **Explicit schema for the source CSV:** not implemented in the loader; Spark infers it. The storage benchmark uses the existing DataFrame schema on CSV reread.
- **Custom K-Means centroid initialization:** not implemented; no explicit `initMode` or initial centers are passed. Spark ML defaults apply.
- **Explicit repartitioning/coalescing:** not found in the audited Python source.
- **Dedicated feature selection/selection estimator:** not found. Feature columns are listed directly in module constants and supplied to `VectorAssembler`.
- **Imputation:** not found; rows with invalid required physical numeric fields are filtered out instead.
- **Distributed cluster initialization configuration or custom partition strategy:** not found.

## Indirect Spark concepts

- Spark transformations are composed lazily; calls such as `withColumn`, `filter`, `select`, `groupBy`, `orderBy`, `join`, `unionByName`, `drop`, and `distinct` build logical plans.
- Actions include `count`, `collect`, `first`, `show`, evaluator `.evaluate`, model `.fit`, and writes. Their execution can trigger Spark jobs.
- Lazy execution is Spark behavior relied on by the code, not a custom lazy-evaluation function.
- K-Means is configured without initialization parameters, so initialization follows the installed Spark ML default rather than project-written centroid logic.

## Audit notes

Files are identified by searching repository Python source for PySpark imports, SparkSession references, and Spark DataFrame/Spark operations. The inventory below includes dashboard and tests because they use Spark APIs, though they are not production model stages. Output artifacts and metadata were not included as source code.


## Line-by-line explanation by source range

The exact source is printed above. These notes follow each listing's original line numbers; adjacent lines are grouped only when they form one statement or tightly related block. The listed purpose is why that code exists in AstroShield.

### `src/spark_session.py` (lines 1-52)

- Lines 1-8: document the module, import logging/OS/path and SparkSession, then define the logger and application name. Purpose: shared Spark setup.
- Lines 10-17: define Windows Hadoop configuration and return early on non-Windows systems.
- Lines 18-25: find Hadoop home or warn and return when it is absent.
- Lines 26-34: resolve the home, verify `bin/winutils.exe`, set Hadoop environment variables, log and return the usable path. Purpose: prepare Windows filesystem support.
- Lines 36-38: define session settings and reject any master except `local[*]`.
- Lines 39-46: configure Hadoop, build/reuse SparkSession, set memory/shuffle/Snappy/UI settings, set log level and log version/parallelism.
- Lines 47-49: return the session or raise a contextual initialization error.
- Lines 51-52: stop Spark only when a session exists.

### `src/config.py` (lines 1-43)

- Lines 1-7: imports and future annotations for typed configuration.
- Lines 8-20: `AppConfig` stores dataset, Spark master, memory, shuffle partitions, seed, split ratio, output paths, compression and per-model settings.
- Lines 22-38: load YAML if present, apply defaults, convert values to expected types, and build the config object.
- Lines 39-43: reject invalid split ratios and non-`local[*]` execution. Purpose: make the local academic run reproducible and validated.

### `src/main.py` (lines 1-77)

- Lines 1-17: imports the pipeline stages and Spark lifecycle helpers.
- Lines 19-26: list valid stages and define CLI arguments for config, dataset, output, memory, stages and skips.
- Lines 28-34: configure logging, parse settings, select output/stages, and initialize report metadata.
- Lines 35-38: create Spark, record version/parallelism, and load the CSV.
- Lines 39-44: optionally audit and clean the loaded DataFrame.
- Lines 45-52: write cleaned Parquet and record export failures without aborting other stages.
- Lines 53-63: map stage names to classification/regression/clustering/storage helpers, invoke requested stages, collect warnings/errors.
- Lines 64-71: generate plots, record finish time, write report, and return success/failure status.
- Lines 72-77: record pipeline-level failures and always stop Spark in `finally`.

### `src/data_loader.py` (lines 1-40)

- Lines 1-10: imports, logger, and source URL.
- Lines 12-29: acquire CSV only when absent; validate its header and raise useful errors. Purpose: ensure the expected dataset exists before Spark reads it.
- Lines 31-40: choose acquired/local path, verify existence, read headered CSV with inferred schema, validate columns, print schema/sample, count records, and return DataFrame.

### `src/data_audit.py` (lines 1-22)

- Lines 1-5: imports Spark DataFrame functions and numeric column constants.
- Lines 7-9: count rows and exact duplicate rows.
- Lines 10-11: group by asteroid ID and identify repeated IDs.
- Lines 12-16: count null/blank cells and invalid numeric values (null, NaN, infinity) per field.
- Lines 17-18: collect hazard counts and most frequent IDs to driver-side summaries.
- Lines 19-22: return the audit dictionary. Purpose: report quality while distinguishing repeated IDs from identical rows.

### `src/data_cleaning.py` (lines 1-33)

- Lines 1-4: imports and the numeric field list.
- Lines 6-12: define the return object containing general, classification, regression and clustering frames plus counts.
- Lines 14-17: count input and remove exact duplicate rows.
- Lines 18-23: cast required physical fields to doubles, build a finite/non-null predicate, and filter invalid rows.
- Lines 24-27: normalize hazard text, map recognized yes/true/1 values to 1.0 and no/false/0 to 0.0, and remove unknown labels.
- Lines 28-29: keep positive diameter targets for regression; use physical rows for clustering.
- Lines 30-33: return frames and summary counts. Purpose: give each ML task suitable valid inputs.

### `src/classification.py` (lines 1-58)

- Lines 1-15: imports, model feature list and logger.
- Lines 17-29: select actual/predicted labels, aggregate counts, construct `[[TN, FP], [FN, TP]]`, calculate accuracy/precision/recall/F1, and calculate ROC-AUC with BinaryClassificationEvaluator.
- Lines 31-37: prepare output paths, assemble five features and make a seeded train/test split; cache and materialize both splits.
- Lines 38-42: configure Logistic Regression (30 iterations), Decision Tree (depth 6) and Random Forest (30 trees, depth 6), with config overrides.
- Lines 43-47: fit a Pipeline per estimator, transform test data, and compute metrics/confusion matrix.
- Lines 48-55: save each fitted PipelineModel and unpersist cached frames.
- Lines 56-58: write CSV/JSON metrics and return results. Purpose: train and compare the three binary hazard models.

### `src/regression.py` (lines 1-36)

- Lines 1-13: imports and define three input features plus maximum diameter target.
- Lines 15-20: create output paths, VectorAssembler and seeded train/test split.
- Lines 21-23: configure Linear Regression and Random Forest Regressor, including iteration/tree/depth defaults.
- Lines 24-28: fit Pipeline, predict test rows, evaluate R-squared/MAE/RMSE and collect up to 5,000 actual/predicted pairs.
- Lines 29-33: persist each fitted pipeline and unpersist prediction DataFrame.
- Lines 34-36: save metrics/prediction samples and return results. Purpose: compare the two diameter regressors without using the target as a feature.

### `src/clustering.py` (lines 1-37)

- Lines 1-12: imports Spark ML stages/evaluator/functions and define clustering features.
- Lines 14-18: create output folders and Pipeline: VectorAssembler -> centered/scaled StandardScaler -> KMeans with k, seed and iteration settings.
- Lines 19-20: fit on input, assign cluster IDs, cache assignments and evaluate silhouette.
- Lines 21-23: aggregate population and feature means by cluster, collect profile rows and build result/interpretation.
- Lines 24-34: attempt CSV writes for profiles and assignments plus fitted model save; capture artifact warnings.
- Lines 35-37: write JSON, unpersist assignments and return. Purpose: find and describe three statistical groups.

### `src/storage_benchmark.py` (lines 1-39)

- Lines 1-10: imports, timing helper and recursive output-size helper.
- Lines 12-18: prepare output paths, remove prior benchmark directories, count records and initialize results.
- Lines 19-25: time CSV write; read it back with header and original schema; count rows.
- Lines 26-32: time compressed Parquet write and schema-aware Parquet read; count rows.
- Lines 33-39: compute stored sizes/ratios/speedups, save CSV/JSON summaries and return. Purpose: compare Spark storage formats empirically.

### `dashboard_support.py` (lines 61-114 and 117-182)

- Lines 61-69: load app settings and call the shared Spark session creator for the dashboard.
- Lines 71-80: validate model name/path and load the saved `PipelineModel`.
- Lines 83-93: import Spark helpers, define explicit one-row input schema, create a DataFrame from user values.
- Lines 94-107: run each saved model, retain input columns, append unique prediction and hazardous probability fields, then call `first()` to execute scoring.
- Lines 108-114: convert the result row into ordinary Python values for the UI.
- Lines 117-147: extract logistic coefficients and report their sign/magnitude with scale caveat.
- Lines 150-170: extract tree feature importances and provide their interpretation.
- Lines 171-182: handle unavailable explanations and map the helper across models. Purpose: dashboard scoring/explanation from existing fitted models, with no model retraining.

### `outputs/experiments/class_imbalance/run_experiment.py` (lines 1-534)

- Lines 1-56: imports, seeds, threshold grid, model/approach names and output schema.
- Lines 59-69: aggregate row/group/class counts and hazardous rate.
- Lines 72-99: validate IDs, deterministically hash `neo_id` into train/validation/test buckets, check ID overlap, cache and return partitions.
- Lines 102-118: construct one of the three classifier estimators; optionally set its `weightCol`.
- Lines 121-131: compute inverse-frequency class weights and add `_class_weight`.
- Lines 133-165: replicate minority-class records with Spark sequence/explode and optionally sample remainder; validate balance.
- Lines 167-184: sample majority rows down to minority size and validate counts.
- Lines 186-215: create confusion counts, threshold-based predictions and derived metrics.
- Lines 217-254: select thresholds on validation predictions and calculate ROC/PR AUC.
- Lines 255-295: fit estimator pipeline on train data and evaluate on validation/test partitions.
- Lines 297-394: read historical outputs, assemble comparisons and write experiment CSV/README artifacts.
- Lines 395-534: initialize Spark, load/clean data, run each split/model/treatment, save results and stop Spark. Purpose: compare imbalance strategies without balancing validation/test data.

### `outputs/experiments/recall_diagnostic/run_diagnostic.py` (lines 1-237)

- Lines 1-32: imports and diagnostic constants/paths.
- Lines 34-66: aggregate confusion counts across thresholds using Spark expressions.
- Lines 68-85: calculate threshold metrics.
- Lines 87-143: write diagnostic results and explanatory README.
- Lines 145-163: load config/baseline and initialize Spark/data.
- Lines 164-182: reproduce seeded random split, cache it, and load saved fitted models.
- Lines 183-221: score models and evaluate threshold metrics/AUC against saved baselines.
- Lines 222-237: persist diagnostic output and stop Spark. Purpose: analyze saved classifier recall/threshold behavior.

### `outputs/experiments/grouped_validation/run_grouped_validation.py` (lines 1-278)

- Lines 1-37: imports and split/threshold constants.
- Lines 39-64: calculate confusion and derived classification metrics.
- Lines 66-82: summarize class/group composition of partitions.
- Lines 84-110: evaluate threshold counts and ROC/PR AUC.
- Lines 112-128: configure the three classifiers.
- Lines 130-167: write CSV/summary artifacts.
- Lines 169-220: create Spark, load and clean data, assign deterministic hash partitions, verify ID disjointness, summarize partitions and assemble features.
- Lines 221-245: fit on train, select threshold on validation, score held-out test and record metrics.
- Lines 246-276: unpersist cached data, write results, handle errors, and restore environment state/stop Spark.
- Lines 277-278: command-line entrypoint. Purpose: test grouped holdout validation separately from the baseline run.

### Dashboard and tests

- `dashboard.py` lines 49-72: create/reuse session and load fitted classifiers through `dashboard_support.py`; lines 267-361: call the saved-model scoring helper and display results. Spark execution is delegated to the helper.
- `tests/test_data_audit.py` lines 1-15: import/skip Spark tests, create local test session and typed DataFrame, call audit, assert duplicate/ID counts, stop session.
- `tests/test_data_cleaning.py` lines 1-18: create local test session/DataFrame, call cleaner, assert exact duplicate removal and repeated-ID preservation, stop session.

Each range above explains the original lines in the corresponding exact code listing, including the code's role in AstroShield.
