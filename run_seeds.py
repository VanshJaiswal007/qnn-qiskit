"""Run qaoa_qnn_qiskit.py over several seeds and report mean +/- std.

Usage:  python run_seeds.py [--seeds 42 1 2 3 4 5]
"""
import argparse
import re
import subprocess
import sys
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--seeds", type=int, nargs="+", default=[42, 1, 2, 3, 4, 5])
args = p.parse_args()

rows = []
for seed in args.seeds:
    out = subprocess.run(
        [sys.executable, "-W", "ignore", "qaoa_qnn_qiskit.py",
         "--seed", str(seed), "--outdir", f"results/seed_{seed}"],
        capture_output=True, text=True, check=True).stdout
    a = re.search(r"Adam\s+test acc=([\d.]+)\s+f1=([\d.]+)", out)
    q = re.search(r"QAOA\s+test acc=([\d.]+)\s+f1=([\d.]+)", out)
    al = re.findall(r"Epoch \d+/\d+ \| Loss = ([\d.]+)", out)[-1]
    ql = re.findall(r"QAOA step \d+/\d+ \| Loss = ([\d.]+)", out)[-1]
    rows.append([seed, *map(float, (a[1], a[2], q[1], q[2], al, ql))])
    print(f"seed {seed}: Adam acc={a[1]} f1={a[2]} | QAOA acc={q[1]} f1={q[2]}")

d = np.array(rows)
names = ["Adam acc", "Adam F1", "QAOA acc", "QAOA F1", "Adam loss", "QAOA loss"]
print("\nMean +/- sample std over", len(rows), "seeds")
for i, n in enumerate(names, start=1):
    print(f"{n:<10} {d[:, i].mean():.3f} +/- {d[:, i].std(ddof=1):.3f}")
print("QAOA wins:", int((d[:, 3] > d[:, 1]).sum()),
      "| Adam wins:", int((d[:, 1] > d[:, 3]).sum()),
      "| ties:", int((d[:, 1] == d[:, 3]).sum()))
