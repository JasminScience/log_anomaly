import subprocess
import sys

STEPS = [
    "src.data",
    "src.features",
    "src.models",
    "analysis.summary",
    "analysis.calibration",
]

for step in STEPS:
    print(f"\n=== {step} ===")
    subprocess.run([sys.executable, "-m", step], check=True)

print("\nDone. See results/tables/summary.csv and results/figures/")