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
