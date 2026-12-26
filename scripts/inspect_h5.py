"""O1.2 schema check: print every dataset's path/shape/dtype in the HDF5 file."""
import argparse, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from foldatlas.loader import open_h5
from foldatlas.schema import describe_h5

ap = argparse.ArgumentParser(); ap.add_argument("h5")
a = ap.parse_args()
with open_h5(a.h5) as f:
    for name, shape, dtype in describe_h5(f):
        print(f"{name:40s} {str(shape):22s} {dtype}")
