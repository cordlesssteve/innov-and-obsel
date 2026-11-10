"""Baseline checkpoint: 1-D fallback slice (vary r_o/r at the paper's Fig. 2 parameters),
two classes (collapse vs not), logistic regression on early-trajectory features at T_obs = 100,
nested grouped CV, bootstrap over parameter points, theory cutoff (Eq. 6) for comparison.
The held-out test set (boundary block + random 20% of points) is never scored here."""
import json, time
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, GridSearchCV
from sklearn.metrics import balanced_accuracy_score
from sim import simulate

SEED = 2026
G, r, rd, I = 4.0, 0.395, 0.4, 0.9           # paper's Fig. 2 parameters
T_LABEL, DT, L_CAP, T_OBS = 2000.0, 0.01, 500, 100
COLLAPSE_MEAN_L = 5.0
RATIOS = np.round(np.arange(0.25, 5.0001, 0.05), 2)   # r_o / r grid (96 points)
N_SEEDS = 10
THEORY_CUT = 1 - rd / (2 * r) + np.sqrt((1 - rd / (2 * r)) ** 2 + G * I / r)   # Eq. 6
RUNAWAY_CUT = 2 - rd / r                                                        # Eq. 5


def run(ratio, seed):
    return simulate(G, ratio * r, r, rd, I, T=T_LABEL, dt=DT, L_cap=L_CAP, seed=seed)


def late_mean_L(o):
    return np.inf if o["hit_cap"] else o["L"][int(T_LABEL // 2):].mean()


def features(o):
    L = o["L"][:T_OBS + 1].astype(float); n0 = o["n0"][:T_OBS + 1].astype(float)
    N = o["N"][:T_OBS + 1].astype(float)
    assert len(L) == T_OBS + 1, "run ended before T_obs"
    t = np.arange(50, T_OBS + 1)
    slope = np.polyfit(t, L[50:], 1)[0]
    return dict(L_mean=L.mean(), L_std=L.std(), L_final=L[-1], L_slope=slope, L_max=L.max(),
                n0_mean=n0.mean(), n0_std=n0.std(), frac_L_le2=(L <= 2).mean(), N_mean=N.mean())


def balanced_and_false_safe(y, yhat):
    ba = balanced_accuracy_score(y, yhat)
    fs = np.mean(yhat[y == 1] == 0) if (y == 1).any() else np.nan
    return ba, fs


def main():
    t0 = time.time()
    out = {}
    # ---- pilot (separate seeds, coarse grid) to place the boundary block before seeing main data
    pilot_r = np.arange(0.5, 5.01, 0.25)
    pilot_frac = [np.mean([late_mean_L(run(x, 10_000 + 100 * i + s)) < COLLAPSE_MEAN_L for s in range(5)])
                  for i, x in enumerate(pilot_r)]
    k = np.argmax(np.array(pilot_frac) >= 0.5)
    x50 = np.interp(0.5, [pilot_frac[k - 1], pilot_frac[k]], [pilot_r[k - 1], pilot_r[k]])
    block = (round(x50 - 0.3, 2), round(x50 + 0.3, 2))
    out["pilot"] = dict(grid=pilot_r.tolist(), frac_collapse=pilot_frac, x50=x50, block=block)

    # ---- main simulations
    rows = []
    for i, x in enumerate(RATIOS):
        for s in range(N_SEEDS):
            seed = SEED * 1000 + i * N_SEEDS + s
            o = run(x, seed)
            rows.append(dict(point=i, ratio=x, seed=seed, hit_cap=o["hit_cap"], late_L=late_mean_L(o),
                             **features(o)))
    df = pd.DataFrame(rows)
    df["y"] = (df.late_L < COLLAPSE_MEAN_L).astype(int)
    out["sim_seconds"] = time.time() - t0

    # ---- label sensitivity (all runs; labels only, no model)
    out["label_sensitivity"] = {str(th): int(((df.late_L < th).astype(int) != df.y).sum())
                                for th in (3, 4, 6, 8, 10)}
    out["n_hit_cap"] = int(df.hit_cap.sum())

    # ---- split: boundary block + random 20% of remaining points -> test (untouched)
    rng = np.random.default_rng(SEED)
    in_block = (RATIOS >= block[0]) & (RATIOS <= block[1])
    others = np.where(~in_block)[0]
    rand_test = rng.choice(others, size=int(round(0.2 * len(others))), replace=False)
    test_pts = set(np.where(in_block)[0]) | set(rand_test.tolist())
    df["split"] = np.where(df.point.isin(test_pts), "test", "train")
    df.to_csv("slice_runs.csv", index=False)
    tr = df[df.split == "train"].reset_index(drop=True)
    feats = ["L_mean", "L_std", "L_final", "L_slope", "L_max", "n0_mean", "n0_std", "frac_L_le2", "N_mean"]
    X, y, g = tr[feats].values, tr.y.values, tr.point.values
    out.update(n_runs=len(df), n_points=len(RATIOS), n_seeds=N_SEEDS, n_features=len(feats), features=feats,
               train_runs=len(tr), train_points=int(tr.point.nunique()),
               test_runs=int((df.split == "test").sum()), test_points=len(test_pts),
               block_points=int(in_block.sum()), collapse_frac_train=float(y.mean()))

    # ---- baseline: nested grouped CV
    pipe = Pipeline([("sc", StandardScaler()), ("poly", PolynomialFeatures(include_bias=False)),
                     ("sc2", StandardScaler()), ("lr", LogisticRegression(max_iter=20000))])
    grid = {"poly__degree": [2, 3], "lr__C": np.logspace(-3, 3, 13)}

    def nested(fold_seed):
        oof_pred = np.zeros(len(y), int); oof_prob = np.zeros(len(y)); chosen = []
        outer = GroupKFold(5, shuffle=True, random_state=fold_seed)
        for trn, val in outer.split(X, y, g):
            gs = GridSearchCV(pipe, grid, cv=GroupKFold(5, shuffle=True, random_state=fold_seed + 1),
                              scoring="balanced_accuracy")
            gs.fit(X[trn], y[trn], groups=g[trn])
            # degree 3 only if CV prefers it: ties go to degree 2 (GridSearchCV picks first best = degree 2)
            oof_pred[val] = gs.predict(X[val]); oof_prob[val] = gs.predict_proba(X[val])[:, 1]
            chosen.append({k: float(v) for k, v in gs.best_params_.items()})
        return oof_pred, oof_prob, chosen

    oof_pred, oof_prob, chosen = nested(SEED)
    out["outer_fold_choices"] = chosen
    # final tuning on all training data (the model to be scored on the test set at the end)
    gs = GridSearchCV(pipe, grid, cv=GroupKFold(5, shuffle=True, random_state=SEED + 1), scoring="balanced_accuracy")
    gs.fit(X, y, groups=g)
    out["final_choice"] = {k: float(v) for k, v in gs.best_params_.items()}
    cvres = pd.DataFrame(gs.cv_results_)
    out["cv_best_by_degree"] = {int(d): float(cvres[cvres.param_poly__degree == d].mean_test_score.max()) for d in (2, 3)}

    # ---- theory rule on the same training runs
    th_pred = (tr.ratio.values > THEORY_CUT).astype(int)

    # ---- point estimates + bootstrap over parameter points
    pts = np.unique(g); idx_by_pt = {p: np.where(g == p)[0] for p in pts}
    est = {"logistic": balanced_and_false_safe(y, oof_pred), "theory_eq6": balanced_and_false_safe(y, th_pred)}
    brng = np.random.default_rng(SEED + 7); B = 2000
    boots = {k: [] for k in est}
    for _ in range(B):
        idx = np.concatenate([idx_by_pt[p] for p in brng.choice(pts, len(pts), replace=True)])
        boots["logistic"].append(balanced_and_false_safe(y[idx], oof_pred[idx]))
        boots["theory_eq6"].append(balanced_and_false_safe(y[idx], th_pred[idx]))
    res = {}
    for k in est:
        b = np.array(boots[k], float)
        res[k] = dict(balanced_acc=est[k][0], ba_ci=np.nanpercentile(b[:, 0], [2.5, 97.5]).tolist(),
                      false_safe=est[k][1], fs_ci=np.nanpercentile(b[:, 1], [2.5, 97.5]).tolist())
    out["results"] = res
    # paired difference (logistic - theory) in balanced accuracy
    d = np.array(boots["logistic"])[:, 0] - np.array(boots["theory_eq6"])[:, 0]
    out["ba_diff_logistic_minus_theory"] = dict(est=est["logistic"][0] - est["theory_eq6"][0],
                                                ci=np.percentile(d, [2.5, 97.5]).tolist())
    # spread over CV fold seeds
    out["ba_over_fold_seeds"] = [balanced_and_false_safe(y, nested(s)[0])[0] for s in (11, 22, 33, 44)]

    # empirical boundary in training points (fraction collapsed crosses 0.5)
    fr = tr.groupby("ratio").y.mean()
    out["train_frac_collapse_by_ratio"] = {f"{k:.2f}": float(v) for k, v in fr.items()}
    out["theory_cut_eq6"], out["runaway_cut_eq5"] = THEORY_CUT, RUNAWAY_CUT
    out["total_seconds"] = time.time() - t0
    json.dump(out, open("slice_results.json", "w"), indent=2, default=float)

    # ---- figure (training points only; test block shaded, not shown)
    tr["prob"] = oof_prob
    pp = tr.groupby("ratio").agg(frac=("y", "mean"), prob=("prob", "mean")).reset_index()
    # put back held-out grid points as NaN so the curve breaks across them
    pp = pp.set_index("ratio").reindex(RATIOS).reset_index().rename(columns={"index": "ratio"})
    fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=150)
    ax.axvspan(*block, color="0.88", label="held-out boundary block (untouched)")
    ax.plot(pp.ratio, pp.frac, "o", ms=4, color="0.15", label="simulated: fraction of 10 seeds collapsed")
    ax.plot(pp.ratio, pp.prob, "-s", ms=2.5, color="#1f77b4", lw=1.8,
            label=f"logistic (out-of-fold), mean P(collapse); BA {res['logistic']['balanced_acc']:.3f}")
    ax.axvline(THEORY_CUT, color="#d62728", ls="--", lw=1.6, label=f"theory collapse cutoff, Eq. 6 ({THEORY_CUT:.2f})")
    ax.axvline(RUNAWAY_CUT, color="0.5", ls=":", lw=1.4, label=f"theory runaway cutoff, Eq. 5 ({RUNAWAY_CUT:.2f})")
    ax.set_xlabel("obsolescence / replication rate, $r_o/r$")
    ax.set_ylabel("collapse (fraction or probability)")
    ax.set_title("Baseline, 1-D slice at Fig. 2 parameters, $T_{obs}=100$ (training points only)", fontsize=9.5)
    ax.set_ylim(-0.05, 1.05); ax.legend(fontsize=7, loc="center right", frameon=False)
    fig.tight_layout(); fig.savefig("baseline.png")
    print(json.dumps({k: out[k] for k in ("pilot", "label_sensitivity", "n_hit_cap", "n_runs", "train_runs",
                                          "train_points", "test_runs", "test_points", "block_points",
                                          "collapse_frac_train", "outer_fold_choices", "final_choice",
                                          "cv_best_by_degree", "results", "ba_diff_logistic_minus_theory",
                                          "ba_over_fold_seeds", "theory_cut_eq6", "total_seconds")},
                     indent=1, default=float))


if __name__ == "__main__":
    main()
