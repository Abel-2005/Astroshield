import pytest
from src.config import load_config

def test_load_default_config():
    cfg=load_config(); assert cfg.spark_master=="local[*]" and cfg.seed==42 and cfg.train_ratio==.8
def test_invalid_train_ratio(tmp_path):
    p=tmp_path/"bad.yaml"; p.write_text("train_ratio: 1.2\n")
    with pytest.raises(ValueError): load_config(p)
