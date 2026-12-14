"""Run from a source checkout without requiring an editable install."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.main import main
if __name__ == "__main__": raise SystemExit(main())
