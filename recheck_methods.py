#!/usr/bin/env python3
"""Post-hoc check: why does logistic regression match the more flexible methods in boundary.py?

    python3 recheck_methods.py        # about 5 minutes; writes boundary_out/recheck_methods.csv

Uses the TRAINING runs only (same seeds as boundary.py), with plain 5-fold cross-validation.
The test set is not read. This is exploratory and was run after the test set had been scored.
  1. Can the flexible methods fit at all?            training accuracy against cross-validated accuracy
  2. Other flexible methods on the same 15 summaries: default boosting, random forest, neural network
  3. Is information missing from the 15 summaries?    a 45-feature set (histograms of L and n0, step counts,
                                                      autocorrelation, half-window means) for boosting and logistic
  4. Do the methods make the same mistakes?           overlap of out-of-fold errors
  5. Ceiling for a single cut on mean L:              best in-sample cut (optimistic)
"""
import json, os, sys, warnings
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ["PYTHONPATH"] = HERE + os.pathsep + os.environ.get("PYTHONPATH", "")
import stage1 as S, boundary as B  # noqa: E402

OUT = os.path.join(HERE, "boundary_out")
TS = [25, 100, 400]
SEED = 20261213


def rich_features(L, n0, N):
    L = L.astype(float); n0 = n0.astype(float); N = N.astype(float); dL = np.diff(L)
    f = dict(S.window_features(L, n0, N))
    for v in range(1, 13):
        f[f"L_eq{v}"] = (L == v).mean()
    f["L_ge13"] = (L >= 13).mean()
    for v in range(0, 7):
        f[f"n0_eq{v}"] = (n0 == v).mean()
    f["n0_ge7"] = (n0 >= 7).mean()
    for v in (-2, -1, 0, 1, 2):
        f[f"dL_{v}"] = (np.clip(dL, -2, 2) == v).mean()
    d = L - L.mean(); f["L_ac1"] = float((d[:-1] * d[1:]).mean() / max(d.var(), 1e-9))
    h = len(L) // 2; f["L_first_half"] = L[:h].mean(); f["L_second_half"] = L[h:].mean()
    return f


def one(i, theta, seed):
    o = S.simulate(S.G, theta * S.R, S.R, S.RD, S.INN, T=float(S.WIN0 + max(TS) + 1), dt=S.DT, L_cap=S.L_CAP, seed=int(seed))
    return [dict(run=i, theta=theta, T=T, **rich_features(o["L"][S.WIN0:S.WIN0 + T], o["n0"][S.WIN0:S.WIN0 + T], o["N"][S.WIN0:S.WIN0 + T]))
            for T in TS]


def boot_gap(c, c0, rng, n_boot=2000):
    idx = rng.integers(0, len(c), (n_boot, len(c)))
    d = c[idx].mean(1) - c0[idx].mean(1)
    lo, hi = np.percentile(d, [2.5, 97.5])
    return float(c.mean() - c0.mean()), float(lo), float(hi)


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    bstar = json.load(open(os.path.join(OUT, "frozen.json")))["bstar"]
    n = B.N_RUNS["train"]
    thetas = np.random.default_rng(B.SEED0["train"]).uniform(bstar - B.HALF, bstar + B.HALF, n)     # same draws as boundary.py
    rows = Parallel(n_jobs=S.NJ)(delayed(one)(i, th, B.SEED0["train"] + 1 + i) for i, th in enumerate(thetas))
    df = pd.DataFrame([r for rr in rows for r in rr])
    old = pd.read_csv(os.path.join(OUT, "runs_train.csv"))
    chk = df[df["T"] == 100].sort_values("run")[S.FEATS].values - old[old["T"] == 100].sort_values("run")[S.FEATS].values
    print("same runs as boundary.py (max abs difference in the 15 summaries at T = 100):", float(np.abs(chk).max()))
    rich = [c for c in df.columns if c not in ("run", "theta", "T")]
    out = []
    for T in TS:
        d = df[df["T"] == T].sort_values("run").reset_index(drop=True); y = (d.theta.values > bstar).astype(int)
        X15, X45 = d[S.FEATS].values, d[rich].values
        ch = json.load(open(os.path.join(OUT, f"choices_{T}.json")))["frozen"]
        gb_p = {k: (int(v) if k in ("max_iter", "max_leaf_nodes", "min_samples_leaf") else v) for k, v in ch["boosting"].items()}
        models = {
            "logistic, 15 summaries (baseline)": (S.poly_pipe(LogisticRegression(C=ch["logistic"]["m__C"], max_iter=5000)), X15),
            "logistic, mean L only": (Pipeline([("sc", StandardScaler()), ("m", LogisticRegression(C=1e6, max_iter=5000))]), d[["L_mean"]].values),
            "boosting, tuned (as in paper)": (HistGradientBoostingClassifier(early_stopping=False, random_state=SEED, **gb_p), X15),
            "boosting, library defaults": (HistGradientBoostingClassifier(random_state=SEED), X15),
            "random forest, 500 trees": (RandomForestClassifier(500, min_samples_leaf=5, n_jobs=S.NJ, random_state=SEED), X15),
            "neural network, 64-32": (Pipeline([("sc", StandardScaler()), ("m", MLPClassifier((64, 32), alpha=1e-3, early_stopping=True,
                                                                                               max_iter=2000, random_state=SEED))]), X15),
            "boosting, 45 features": (HistGradientBoostingClassifier(early_stopping=False, random_state=SEED, **gb_p), X45),
            "logistic, 45 features": (Pipeline([("sc", StandardScaler()), ("m", LogisticRegressionCV(Cs=np.logspace(-3, 2, 11), cv=5, max_iter=5000))]), X45),
        }
        cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
        cor, pred = {}, {}
        for name, (m, X) in models.items():
            pred[name] = cross_val_predict(m, X, y, cv=cv); cor[name] = (pred[name] == y).astype(float)
            train_acc = float((m.fit(X, y).predict(X) == y).mean())
            out.append(dict(T=T, model=name, cv_acc=cor[name].mean(), train_acc=train_acc))
        base = "logistic, 15 summaries (baseline)"; rng = np.random.default_rng(SEED)
        for r in out:
            if r["T"] == T:
                g, lo, hi = boot_gap(cor[r["model"]], cor[base], rng)
                r.update(gap_vs_baseline=g, gap_lo=lo, gap_hi=hi, agree_with_baseline=float((pred[r["model"]] == pred[base]).mean()),
                         baseline_errors_shared=float(1 - cor[r["model"]][cor[base] == 0].mean()))
        cuts = np.sort(d.L_mean.values); best = max(((d.L_mean.values < c).astype(int) == y).mean() for c in cuts[::5])
        out.append(dict(T=T, model="best single cut on mean L (in-sample, optimistic)", cv_acc=np.nan, train_acc=float(best)))
    res = pd.DataFrame(out); res.to_csv(os.path.join(OUT, "recheck_methods.csv"), index=False)
    pd.set_option("display.width", 220)
    print(res.round(3).to_string(index=False))
