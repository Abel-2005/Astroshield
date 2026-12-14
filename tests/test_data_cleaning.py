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
