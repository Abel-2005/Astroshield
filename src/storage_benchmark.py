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
