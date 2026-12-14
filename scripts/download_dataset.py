from pathlib import Path
import argparse, sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.data_loader import acquire_dataset
if __name__ == "__main__":
    parser=argparse.ArgumentParser(); parser.add_argument("--path",default="data/raw/nearest-earth-objects(1910-2024).csv"); args=parser.parse_args()
    print(acquire_dataset(args.path))
