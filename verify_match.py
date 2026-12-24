"""Require byte-identical predictions, including key order and line endings."""
import hashlib
from pathlib import Path
import sys

if len(sys.argv) != 3:
    raise SystemExit("Usage: python verify_match.py submission.csv rerun.csv")
a, b = (Path(p).read_bytes() for p in sys.argv[1:])
for path, content in zip(sys.argv[1:], (a,b)):
    print(f"{path}: {len(content)} bytes, SHA-256 {hashlib.sha256(content).hexdigest()}")
if a != b:
    raise SystemExit("FAIL: CSV bytes differ")
print("PASS: CSV files are byte-identical")
