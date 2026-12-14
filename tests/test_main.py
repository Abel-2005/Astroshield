from types import SimpleNamespace
from src import main as pipeline


class _FailingParquetWriter:
    def mode(self, _mode):
        return self

    def parquet(self, _path):
        raise RuntimeError("winutils is unavailable")


class _Rows:
    write = _FailingParquetWriter()


def test_cleaned_parquet_failure_does_not_stop_requested_stages(tmp_path, monkeypatch):
    dummy_df = object()
    cleaned = SimpleNamespace(
        all_rows=_Rows(),
        classification=object(),
        regression=object(),
        clustering=object(),
        summary={"rows": 3},
    )
    monkeypatch.setattr(pipeline, "create_spark_session", lambda *args: SimpleNamespace(version="test", sparkContext=SimpleNamespace(defaultParallelism=2)))
    monkeypatch.setattr(pipeline, "stop_spark_session", lambda _spark: None)
    monkeypatch.setattr(pipeline, "load_dataset", lambda *_args: dummy_df)
    monkeypatch.setattr(pipeline, "clean_data", lambda _df: cleaned)
    monkeypatch.setattr(pipeline, "run_classification", lambda *_args: {"metrics": {"ok": True}})
    monkeypatch.setattr(pipeline, "run_regression", lambda *_args: {"metrics": {"ok": True}})
    monkeypatch.setattr(pipeline, "run_clustering", lambda *_args: {"silhouette": 0.5})
    monkeypatch.setattr(pipeline, "run_storage_benchmark", lambda *_args: {"records": 3})
    monkeypatch.setattr(pipeline, "generate_plots", lambda *_args: ["plot.png"])

    result = pipeline.main([
        "--dataset", "unused.csv", "--output-dir", str(tmp_path),
        "--stages", "cleaning", "classification", "regression", "clustering", "storage_benchmark",
    ])

    assert result == 1
    import json
    report = json.loads((tmp_path / "reports" / "astroshield_report.json").read_text(encoding="utf-8"))
    assert "cleaned_parquet_export" in report["stage_failures"]
    assert report["classification"]["metrics"]["ok"]
    assert report["regression"]["metrics"]["ok"]
    assert report["clustering"]["silhouette"] == 0.5
    assert report["storage_benchmark"]["records"] == 3
    assert report["visualizations"] == ["plot.png"]
