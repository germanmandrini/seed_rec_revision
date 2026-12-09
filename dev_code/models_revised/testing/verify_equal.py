"""Check that two prediction files hold the same predictions (validation check of the
testing code). Usage: python testing/verify_equal.py <new.parquet> <old.parquet>"""

import sys

import pandas as pd

a, b = pd.read_parquet(sys.argv[1]), pd.read_parquet(sys.argv[2])
key = [c for c in ["id_loc", "id_trial", "year", "product_brand"] if c in a and c in b]
m = a.merge(b, on=key, suffixes=("_new", "_old"), validate="1:1")
diff = (m["pred_new"] - m["pred_old"]).abs().max()
print(f"{len(a)} new, {len(b)} old, {len(m)} matched, max abs diff {diff:.3g}")
assert len(a) == len(b) == len(m) and diff < 1e-6, "NOT EQUAL: stop"
