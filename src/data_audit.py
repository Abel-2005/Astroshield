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
