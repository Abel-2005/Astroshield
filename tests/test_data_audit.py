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
