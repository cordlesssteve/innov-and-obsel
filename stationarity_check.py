#!/usr/bin/env python3
"""Stationarity check behind the lower limit of r_o/r (theta) in stage1.py.

    python3 stationarity_check.py        # about 2 minutes; writes stationarity_coarse.csv and stationarity_fine.csv

For each theta, compares the mean of L, n0 and N over the observation window (t = 500-900) with the
long-run mean (t = 1000-2000), paired by seed. Fixed seeds; separate from the calibration, training
and test sets of stage1.py.
  coarse: theta 0.5-3.0, 24 seeds, runs to t = 4000 (to see the lattice cap being hit)
  fine:   theta 1.2-2.0, 150 seeds, runs to t = 2000
"""
import os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sim import simulate  # noqa: E402

G, R, RD, INN = 4.0, 0.395, 0.4, 0.9
COARSE = dict(thetas=[0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.4, 1.6, 2.0, 3.0], seeds=24, seed0=7_100_000, T=4000.0)
FINE = dict(thetas=[1.2, 1.25, 1.3, 1.35, 1.4, 1.5, 1.6, 2.0], seeds=150, seed0=7_300_000, T=2000.0)


def block_means(cfg, inclusive):
    rows = []
    for i, th in enumerate(cfg["thetas"]):
        for s in range(cfg["seeds"]):
            o = simulate(G, th * R, R, RD, INN, T=cfg["T"], dt=0.01, L_cap=500, seed=cfg["seed0"] + 1000 * i + s)
            row = dict(theta=th, seed=cfg["seed0"] + 1000 * i + s, hit_cap=o["hit_cap"])
            for v in ("L", "n0", "N"):
                x = o[v].astype(float)
                for name, (a, b) in (("win", (500, 900)), ("long", (1000, 2000))):
                    e = b + 1 if inclusive else b
                    row[f"{v}_{name}"] = x[a:e].mean() if len(x) >= e else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def summary(df):
    out = []
    for th, d in df.groupby("theta"):
        row = dict(theta=th, n=len(d), hit_cap=d.hit_cap.mean())
        for v in ("L", "n0", "N"):
            diff = d[f"{v}_win"] - d[f"{v}_long"]
            row[f"{v}_long"] = d[f"{v}_long"].mean()
            row[f"{v}_pct"] = 100 * diff.mean() / d[f"{v}_long"].mean()
            row[f"{v}_pct_se"] = 100 * diff.sem() / d[f"{v}_long"].mean()
        out.append(row)
    return pd.DataFrame(out)


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    for name, cfg, incl in (("coarse", COARSE, True), ("fine", FINE, False)):
        s = summary(block_means(cfg, incl))
        s.to_csv(os.path.join(HERE, f"stationarity_{name}.csv"), index=False)
        print(f"== {name}: window (t = 500-900) minus long run (t = 1000-2000), % of long-run mean, +/- SE over seeds ==")
        print(s.round(2).to_string(index=False))
