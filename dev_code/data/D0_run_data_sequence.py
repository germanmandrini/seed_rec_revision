"""Run the data preparation scripts D1-D4 in order."""

import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = [
    "D1_clean_label.py",
    "D2_prepare_locs.py",
    "D3_clean_outliers.py",
    "D4_visualize.py",
]

if __name__ == "__main__":
    for name in SCRIPTS:
        print(f"Running {name}", flush=True)
        subprocess.run([sys.executable, os.path.join(HERE, name)], check=True)
