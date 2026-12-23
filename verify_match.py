"""Compare a fresh rerun with the CSV submitted to Kaggle.
Usage: python verify_match.py submission.csv rerun.csv
"""
import sys
import pandas as pd

a = pd.read_csv(sys.argv[1]).sort_values("PrimaryKey").reset_index(drop=True)
b = pd.read_csv(sys.argv[2]).sort_values("PrimaryKey").reset_index(drop=True)
assert list(a.PrimaryKey) == list(b.PrimaryKey), "Different rows or keys"
n = int((a.Priority != b.Priority).sum())
print(f"{n} of {len(a)} predictions differ")
sys.exit(1 if n else 0)
