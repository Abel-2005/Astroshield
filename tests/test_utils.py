import pytest
from src.utils import validate_columns, EXPECTED_COLUMNS, safe_ratio

def test_expected_columns_valid(): validate_columns(EXPECTED_COLUMNS)
def test_missing_column_fails():
    with pytest.raises(ValueError): validate_columns(EXPECTED_COLUMNS[:-1])
def test_safe_ratio_zero_denominator(): assert safe_ratio(1,0)==0
