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
