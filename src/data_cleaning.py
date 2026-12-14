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
