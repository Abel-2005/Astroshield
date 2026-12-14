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
