#!/usr/bin/env python3
"""Stage one: recover theta = r_o/r from a short observation window, and decide which side of
the collapse boundary b* a system is on (design spec of 5 Dec 2026, scope 1: theta only).

    python3 stage1.py build            # simulate calibration + training, estimate b*, nested CV, freeze
    python3 stage1.py report           # tables from the cross-validated (out-of-fold) predictions
    python3 stage1.py test             # ONCE, after build: simulate the test set, score frozen models
    python3 stage1.py dtcheck          # limitations check: rerun a subset at dt = 0.005
    add --quick to any command for a small smoke test (writes to stage1_out_quick/)

Three disjoint simulated sets with fixed seeds:
  calibration  estimates the boundary b* (theta at which long-run mean L = 5) and nothing else
  training     nested 5-fold CV (tuning inside the inner folds), then the final frozen fit
  test         generated and scored once by `test`; the command refuses to run a second time
Each run has its own theta, so K-fold over runs is K-fold grouped by theta.

Does not modify innov_sim.c or sim.py. The retired test set of run_slice.py is never read.
"""
import argparse, hashlib, json, os, sys, time, warnings
import numpy as np, pandas as pd
from scipy.optimize import brentq
from scipy.stats import loguniform, norm
from joblib import Parallel, delayed, dump, load
from sklearn.base import clone
from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.isotonic import isotonic_regression
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ["PYTHONPATH"] = HERE + os.pathsep + os.environ.get("PYTHONPATH", "")   # so parallel workers can import sim
from sim import simulate  # noqa: E402

# ---------------------------------------------------------------- protocol (frozen)
G, R, RD, INN = 4.0, 0.395, 0.4, 0.9          # Fig. 2 parameters of Lee, Kempes and West (2024)
DT, L_CAP, T_END = 0.01, 500, 2000
TH_LO, TH_HI = 1.5, 4.5                       # lower limit raised from 0.5: runs below ~1.3 are not stationary by t = 500
CAL_LO, CAL_HI = 1.7, 2.9                     # calibration set brackets the boundary criteria
WIN0 = 500                                    # window after burn-in: records WIN0 .. WIN0+T-1
LONG0, LONG1 = 1000, 2000                     # long-run quantities; never overlaps the window
TS = [5, 10, 25, 50, 100, 200, 400]
LBAR_CUT, LBAR_SENS = 5.0, (4.0, 6.0)
P1_CUTS = (0.05, 0.10, 0.20)
SEED = 20261205
SEED0 = dict(calib=41_000_000, train=42_000_000, test=43_000_000, dt_calib=44_000_000, dt_eval=45_000_000)
N_RUNS = dict(calib=1500, train=2000, test=2000, dt_calib=600, dt_eval=600)
N_OUTER, N_INNER, N_TRIALS, N_BOOT = 5, 5, 30, 2000
RF_TREES = 150
C_MF = RD / R - 2.0                           # Eq. 4: theta^2 + C_MF*theta - G*I/(r*L) = 0
EQ6_CUT = (-C_MF + np.sqrt(C_MF ** 2 + 4 * G * INN / R)) / 2          # Eq. 4 at L = 1  (3.55)
EQ4_L5_CUT = (-C_MF + np.sqrt(C_MF ** 2 + 4 * G * INN / (R * 5))) / 2  # Eq. 4 at L = 5  (1.93)
FEATS = ["L_mean", "L_std", "logL_mean", "L_max", "L_last", "frac_L1", "frac_L_le2",
         "n0_mean", "n0_std", "N_mean", "N_std", "logN_mean", "dL_sq", "dL_abs", "dn0_sq"]
BANDS = [(1.5, 2.0), (2.0, 2.5), (2.5, 3.5), (3.5, 4.5)]
DIST_EDGES = [0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.5]
SIGNED_EDGES = [-0.7, -0.3, -0.1, 0, 0.1, 0.3, 0.6, 1.2, 2.5]
NJ = max(1, os.cpu_count() or 1)


# ---------------------------------------------------------------- simulation and features
def window_features(L, n0, N):
    L = L.astype(float); n0 = n0.astype(float); N = N.astype(float)
    dL, dn0 = np.diff(L), np.diff(n0)      # one-time-unit increments: by Eq. 1 their spread carries r_o directly
    return dict(dL_sq=(dL ** 2).mean(), dL_abs=np.abs(dL).mean(), dn0_sq=(dn0 ** 2).mean(),
                L_mean=L.mean(), L_std=L.std(), logL_mean=np.log(L).mean(), L_max=L.max(), L_last=L[-1],
                frac_L1=(L == 1).mean(), frac_L_le2=(L <= 2).mean(), n0_mean=n0.mean(), n0_std=n0.std(),
                N_mean=N.mean(), N_std=N.std(), logN_mean=np.log1p(N).mean())


def one_run(i, theta, seed, dt, ts):
    o = simulate(G, theta * R, R, RD, INN, T=float(T_END), dt=dt, L_cap=L_CAP, seed=int(seed))
    assert not o["hit_cap"] and len(o["L"]) >= LONG1, f"run {i} (theta {theta:.3f}) hit the cap or ended early"
    L, n0, N = o["L"], o["n0"], o["N"]
    base = dict(run=i, theta=theta, seed=int(seed), Lbar=L[LONG0:LONG1].mean(),
                p1=(L[LONG0:LONG1] == 1).mean(), n0bar=n0[LONG0:LONG1].mean())
    rows = []
    for T in ts:
        rows.append(dict(base, mode="burn", T=T, **window_features(L[WIN0:WIN0 + T], n0[WIN0:WIN0 + T], N[WIN0:WIN0 + T])))
        rows.append(dict(base, mode="birth", T=T, **window_features(L[1:T + 1], n0[1:T + 1], N[1:T + 1])))
    return rows


def simulate_set(name, cfg, lo=TH_LO, hi=TH_HI, dt=DT):
    path = os.path.join(cfg["out"], f"runs_{name}.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    n = cfg["n"][name]
    thetas = np.random.default_rng(SEED0[name]).uniform(lo, hi, n)
    t0 = time.time()
    rows = Parallel(n_jobs=NJ)(delayed(one_run)(i, th, SEED0[name] + 1 + i, dt, cfg["ts"]) for i, th in enumerate(thetas))
    df = pd.DataFrame([r for rr in rows for r in rr])
    df.to_csv(path, index=False)
    log(cfg, f"simulated {name}: {n} runs, theta in [{lo}, {hi}], dt = {dt}, {time.time() - t0:.0f} s")
    return df


def log(cfg, msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(os.path.join(cfg["out"], "log.txt"), "a") as fh:
        fh.write(line + "\n")


# ---------------------------------------------------------------- boundary from the calibration set
def crossing(theta, y, level, transform=np.log, deg=3):
    """theta at which a cubic least-squares fit of transform(y) on theta crosses transform(level)."""
    c = np.polyfit(theta, transform(y), deg)
    f = lambda x: np.polyval(c, x) - transform(level)
    return brentq(f, theta.min(), theta.max())


def calibrate(cal, n_boot, seed=SEED + 1):
    """b* and the alternative boundary criteria, each with a bootstrap interval over calibration runs."""
    one = cal[(cal["mode"] == "burn") & (cal["T"] == cal["T"].min())]
    th, Lbar, p1 = one.theta.values, one.Lbar.values, one.p1.values
    ident = lambda x: x
    crit = {f"Lbar_{c:g}": (Lbar, c, np.log) for c in (LBAR_CUT,) + LBAR_SENS}
    crit.update({f"p1_{c:g}": (p1, c, ident) for c in P1_CUTS})
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(th), (n_boot, len(th)))
    out = {}
    for k, (y, lev, tr) in crit.items():
        est = crossing(th, y, lev, tr)
        bs = np.array([crossing(th[i], y[i], lev, tr) for i in idx])
        out[k] = dict(est=est, ci=np.percentile(bs, [2.5, 97.5]).tolist())
    resid = np.log(Lbar) - np.polyval(np.polyfit(th, np.log(Lbar), 3), th)
    out["fit_check"] = dict(n=len(th), resid_sd_logLbar=float(resid.std()),
                            max_abs_binned_resid=float(np.abs(pd.Series(resid).groupby(pd.cut(th, 8), observed=True).mean()).max()))
    out["mean_field"] = dict(eq4_at_L5=EQ4_L5_CUT, eq6=EQ6_CUT, runaway_eq5=2 - RD / R)
    return out


# ---------------------------------------------------------------- estimators
def eq2_raw(X):   # Eq. 2 (balance): theta = I * <n0>
    return INN * X["n0_mean"].values


def eq4_raw(X):   # Eq. 4 inverted for theta from <L>
    return (-C_MF + np.sqrt(C_MF ** 2 + 4 * G * INN / (R * X["L_mean"].values))) / 2


def poly_pipe(est):
    return Pipeline([("sc", StandardScaler()), ("poly", PolynomialFeatures(2, include_bias=False)),
                     ("sc2", StandardScaler()), ("m", est)])


RF_SPACE = {"max_features": [0.3, 0.5, 0.7, 1.0], "min_samples_leaf": [1, 2, 3, 5, 8, 12, 20],
            "max_depth": [None, 4, 6, 8, 12]}
GB_SPACE = {"learning_rate": loguniform(0.02, 0.3), "max_iter": [50, 100, 200, 400], "max_leaf_nodes": [4, 8, 15, 31],
            "min_samples_leaf": [5, 10, 20, 40], "l2_regularization": loguniform(1e-3, 10)}


def searches(cfg, trees=True):
    """Tuned estimators. Same budget for both tree methods; the linear baselines use a grid."""
    inner = KFold(N_INNER, shuffle=True, random_state=SEED + 2)
    rs = dict(n_iter=cfg["trials"], cv=inner, random_state=SEED + 3, n_jobs=NJ)
    reg = {"ridge": GridSearchCV(poly_pipe(Ridge()), {"m__alpha": np.logspace(-3, 3, 13)}, cv=inner,
                                 scoring="neg_mean_squared_error", n_jobs=NJ)}
    clf = {"logistic": GridSearchCV(poly_pipe(LogisticRegression(max_iter=5000, class_weight="balanced")),
                                    {"m__C": np.logspace(-3, 3, 13)}, cv=inner, scoring="balanced_accuracy", n_jobs=NJ)}
    if trees:
        reg["rf"] = RandomizedSearchCV(RandomForestRegressor(cfg["trees"], random_state=SEED), RF_SPACE,
                                       scoring="neg_mean_squared_error", **rs)
        reg["gb"] = RandomizedSearchCV(HistGradientBoostingRegressor(early_stopping=False, random_state=SEED), GB_SPACE,
                                       scoring="neg_mean_squared_error", **rs)
        clf["rf"] = RandomizedSearchCV(RandomForestClassifier(cfg["trees"], class_weight="balanced", random_state=SEED),
                                       RF_SPACE, scoring="balanced_accuracy", **rs)
        clf["gb"] = RandomizedSearchCV(HistGradientBoostingClassifier(early_stopping=False, class_weight="balanced",
                                                                      random_state=SEED), GB_SPACE,
                                       scoring="balanced_accuracy", **rs)
    return reg, clf


def fit_all(Xtr, th_tr, Lbar_tr, bstar, cfg, trees):
    """Fit every data-dependent step on the given training rows only. Returns fitted objects and choices."""
    reg, clf = searches(cfg, trees)
    fitted, chosen = {}, {}
    X = Xtr[FEATS].values
    for k, s in reg.items():
        s.fit(X, th_tr); fitted["reg_" + k] = s.best_estimator_; chosen["reg_" + k] = s.best_params_
    y = (th_tr > bstar).astype(int)
    for k, s in clf.items():
        s.fit(X, y); fitted["clf_" + k] = s.best_estimator_; chosen["clf_" + k] = s.best_params_
    for k, f in (("eq2", eq2_raw), ("eq4", eq4_raw)):          # two-parameter linear calibration
        fitted[f"cal_{k}"] = LinearRegression().fit(f(Xtr).reshape(-1, 1), th_tr)
    # secondary label (this run's own long-run mean L < 5): logistic baseline, and the rule that knows theta
    y2 = (Lbar_tr < LBAR_CUT).astype(int)
    s2 = clone(clf["logistic"]).fit(X, y2); fitted["clf2_logistic"] = s2.best_estimator_; chosen["clf2_logistic"] = s2.best_params_
    fitted["clf2_knows_theta"] = LogisticRegression(C=1e6, max_iter=5000).fit(th_tr.reshape(-1, 1), y2)
    return fitted, chosen


def predict_all(fitted, Xte, th_te):
    X = Xte[FEATS].values
    p = {}
    for k, m in fitted.items():
        if k.startswith("reg_") or k.startswith("clf_") or k == "clf2_logistic":
            p[k] = m.predict(X)
    p["reg_eq2_raw"], p["reg_eq4_raw"] = eq2_raw(Xte), eq4_raw(Xte)
    p["reg_eq2_cal"] = fitted["cal_eq2"].predict(p["reg_eq2_raw"].reshape(-1, 1))
    p["reg_eq4_cal"] = fitted["cal_eq4"].predict(p["reg_eq4_raw"].reshape(-1, 1))
    p["clf2_knows_theta"] = fitted["clf2_knows_theta"].predict(th_te.reshape(-1, 1))
    return p


def jsonable(d):
    return {k: {kk: (None if vv is None else float(vv)) for kk, vv in v.items()} for k, v in d.items()}


# ---------------------------------------------------------------- nested CV and freeze
def cv_and_freeze(train, bstar, cfg):
    os.makedirs(os.path.join(cfg["out"], "models"), exist_ok=True)
    for mode in ("burn", "birth"):
        trees = mode == "burn"          # from-birth window is one robustness line: linear baselines + theory only
        for T in cfg["ts"]:
            ppath = os.path.join(cfg["out"], f"cv_pred_{mode}_{T}.csv")
            mpath = os.path.join(cfg["out"], "models", f"frozen_{mode}_{T}.joblib")
            cpath = os.path.join(cfg["out"], f"choices_{mode}_{T}.json")
            if os.path.exists(ppath) and os.path.exists(mpath):
                continue
            t0 = time.time()
            d = train[(train["mode"] == mode) & (train["T"] == T)].sort_values("run").reset_index(drop=True)
            th, Lbar = d.theta.values, d.Lbar.values
            pred = pd.DataFrame(dict(run=d.run, theta=th, Lbar=Lbar, fold=-1))
            fold_choices = []
            for f, (tr, va) in enumerate(KFold(N_OUTER, shuffle=True, random_state=SEED).split(d)):
                fitted, chosen = fit_all(d.iloc[tr], th[tr], Lbar[tr], bstar, cfg, trees)
                for k, v in predict_all(fitted, d.iloc[va], th[va]).items():
                    if k not in pred:
                        pred[k] = np.nan
                    pred.loc[va, k] = v
                pred.loc[va, "fold"] = f
                fold_choices.append(jsonable(chosen))
            pred.to_csv(ppath, index=False)
            fitted, chosen = fit_all(d, th, Lbar, bstar, cfg, trees)     # final tuning + fit on all training runs
            dump(fitted, mpath)
            json.dump(dict(outer_folds=fold_choices, frozen=jsonable(chosen),
                           cal_eq2=[float(fitted["cal_eq2"].intercept_), float(fitted["cal_eq2"].coef_[0])],
                           cal_eq4=[float(fitted["cal_eq4"].intercept_), float(fitted["cal_eq4"].coef_[0])]),
                      open(cpath, "w"), indent=1)
            log(cfg, f"cv + freeze {mode} T={T}: {time.time() - t0:.0f} s")


# ---------------------------------------------------------------- evaluation
def rules(pred, bstar):
    """Collapse-side calls (1 = collapse side) for every decision rule, from one prediction table."""
    r = {}
    for k in ("logistic", "rf", "gb"):
        if "clf_" + k in pred:
            r[k] = pred["clf_" + k].values.astype(int)
    for k in ("ridge", "rf", "gb", "eq2_raw", "eq2_cal", "eq4_raw", "eq4_cal"):
        if "reg_" + k in pred:
            r[f"{k}>b*"] = (pred["reg_" + k].values > bstar).astype(int)
    r["eq2_raw>eq6"] = (pred["reg_eq2_raw"].values > EQ6_CUT).astype(int)
    r["eq4_raw>eq6"] = (pred["reg_eq4_raw"].values > EQ6_CUT).astype(int)   # same as window mean L < 1: never fires
    return r


def ci(a):
    return [float(x) for x in np.nanpercentile(a, [2.5, 97.5])]


def gap(est, boot):
    lo, hi = ci(boot)
    return dict(diff=float(est), ci=[lo, hi], exceeds=bool(lo > 0 or hi < 0))


def ba_fs(correct, y, idx=None):
    """Balanced accuracy and false-'safe' rate (collapse-side runs called safe); vectorised over bootstrap rows."""
    c, yy = (correct, y) if idx is None else (correct[idx], y[idx])
    ax = None if idx is None else 1
    tpr = (c * yy).sum(ax) / np.maximum(yy.sum(ax), 1)
    tnr = (c * (1 - yy)).sum(ax) / np.maximum((1 - yy).sum(ax), 1)
    return (tpr + tnr) / 2, 1 - tpr


def d95_sorted(correct_sorted, dist_sorted):
    """Smallest distance from the boundary at which the monotone (isotonic) accuracy curve reaches 95%."""
    fit = isotonic_regression(correct_sorted.astype(float))
    k = np.argmax(fit >= 0.95)
    return dist_sorted[k] if fit[k] >= 0.95 else np.nan


def evaluate(preds, bstar, bsens, n_boot, seed=SEED + 5):
    """preds: {(mode, T): prediction table}. Returns long tables with bootstrap intervals over runs (theta values)."""
    q1, q2, bydist, bands, q3, sens, sec, boots_rmse = [], [], [], [], [], [], [], {}
    for (mode, T), pred in sorted(preds.items()):
        th = pred.theta.values; n = len(th)
        idx = np.random.default_rng(seed).integers(0, n, (n_boot, n))    # same resamples for every model and T: paired
        # ---- Q1
        reg_cols = [c for c in pred.columns if c.startswith("reg_")]
        e2 = {c[4:]: (pred[c].values - th) ** 2 for c in reg_cols}
        b_rmse = {k: np.sqrt(v[idx].mean(1)) for k, v in e2.items()}
        boots_rmse[(mode, T)] = b_rmse["ridge"]
        for c in reg_cols:
            k = c[4:]; err = pred[c].values - th; rm = np.sqrt(e2[k].mean())
            row = dict(mode=mode, T=T, model=k, rmse=rm, rmse_lo=ci(b_rmse[k])[0], rmse_hi=ci(b_rmse[k])[1],
                       bias=err.mean(), bias_lo=ci(err[idx].mean(1))[0], bias_hi=ci(err[idx].mean(1))[1])
            g_ = gap(rm - np.sqrt(e2["ridge"].mean()), b_rmse[k] - b_rmse["ridge"])
            row.update(d_vs_ridge=g_["diff"], d_lo=g_["ci"][0], d_hi=g_["ci"][1], exceeds=g_["exceeds"] if k != "ridge" else None)
            q1.append(row)
            for lo, hi in BANDS:
                m = (th >= lo) & (th < hi + (hi == TH_HI))
                w = m[idx]
                bb = np.sqrt((e2[k][idx] * w).sum(1) / np.maximum(w.sum(1), 1))
                bands.append(dict(mode=mode, T=T, model=k, band=f"{lo}-{hi}", n=int(m.sum()), rmse=np.sqrt(e2[k][m].mean()),
                                  rmse_lo=ci(bb)[0], rmse_hi=ci(bb)[1], bias=err[m].mean()))
        # ---- Q2 (primary label: parameter side)
        y = (th > bstar).astype(int); dist = np.abs(th - bstar); order = np.argsort(dist)
        boot_orders = rank_resample(order, idx)
        rl = rules(pred, bstar)
        cor = {k: (v == y).astype(float) for k, v in rl.items()}
        bb = {k: ba_fs(c, y, idx) for k, c in cor.items()}
        for k, c in cor.items():
            ba, fs = ba_fs(c, y)
            row = dict(mode=mode, T=T, rule=k, bal_acc=ba, ba_lo=ci(bb[k][0])[0], ba_hi=ci(bb[k][0])[1],
                       false_safe=fs, fs_lo=ci(bb[k][1])[0], fs_hi=ci(bb[k][1])[1])
            g_ = gap(ba - ba_fs(cor["logistic"], y)[0], bb[k][0] - bb["logistic"][0])
            row.update(d_vs_logistic=g_["diff"], d_lo=g_["ci"][0], d_hi=g_["ci"][1], exceeds=g_["exceeds"] if k != "logistic" else None)
            if not k.endswith(">eq6"):
                d_est = d95_sorted(c[order], dist[order])
                d_bs = np.array([d95_sorted(c[o_i], dist[o_i]) for o_i in boot_orders])
                row.update(d95=d_est, d95_lo=ci(d_bs)[0], d95_hi=ci(d_bs)[1], d95_not_reached=float(np.isnan(d_bs).mean()))
                for side, lab in ((0, "safe"), (1, "collapse")):     # the two sides differ in width, so report each as well
                    o_s = order[y[order] == side]
                    s_bs = np.array([d95_sorted(c[o_i[y[o_i] == side]], dist[o_i[y[o_i] == side]]) for o_i in boot_orders])
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        row.update({f"d95_{lab}": d95_sorted(c[o_s], dist[o_s]), f"d95_{lab}_lo": ci(s_bs)[0], f"d95_{lab}_hi": ci(s_bs)[1],
                                    f"d95_{lab}_not_reached": float(np.isnan(s_bs).mean())})
            q2.append(row)
            for a, b in zip(DIST_EDGES[:-1], DIST_EDGES[1:]):
                m = (dist >= a) & (dist < b); w = m[idx]
                acc_b = (c[idx] * w).sum(1) / np.maximum(w.sum(1), 1)
                bydist.append(dict(mode=mode, T=T, rule=k, d_lo=a, d_hi=b, n=int(m.sum()), acc=c[m].mean(),
                                   acc_lo=ci(acc_b)[0], acc_hi=ci(acc_b)[1]))
        # ---- Q3: does the regression error predict the classification curve? (ridge, Gaussian error by signed-distance bin)
        res = pred["reg_ridge"].values - th; u = th - bstar
        p_ok = np.full(n, np.nan)
        for a, b in zip(SIGNED_EDGES[:-1], SIGNED_EDGES[1:]):
            m = (u >= a) & (u < b)
            if m.sum() > 5:
                p_ok[m] = norm.cdf(np.sign(u[m]) * (u[m] + res[m].mean()) / res[m].std())
        okm = ~np.isnan(p_ok)
        fit = isotonic_regression(p_ok[order][okm[order]]); ds = dist[order][okm[order]]
        k95 = np.argmax(fit >= 0.95)
        obs = [r for r in q2 if r["mode"] == mode and r["T"] == T and r["rule"] == "ridge>b*"][0]
        for a, b in zip(DIST_EDGES[:-1], DIST_EDGES[1:]):
            m = (dist >= a) & (dist < b) & okm
            if m.sum() == 0:
                continue
            q3.append(dict(mode=mode, T=T, d_lo=a, d_hi=b, n=int(m.sum()), acc_pred=p_ok[m].mean(),
                           acc_obs=cor["ridge>b*"][m].mean()))
        q3.append(dict(mode=mode, T=T, d_lo=-1, d_hi=-1, n=n, acc_pred=float(ds[k95]) if fit[k95] >= 0.95 else np.nan,
                       acc_obs=obs["d95"], note=f"d95: predicted vs observed [{obs['d95_lo']:.3f}, {obs['d95_hi']:.3f}]"))
        # ---- sensitivity to the boundary convention (no refitting: thresholded ridge)
        for name, bs_ in bsens.items():
            ys = (th > bs_).astype(int); cs = ((pred["reg_ridge"].values > bs_).astype(int) == ys).astype(float)
            ba, fs = ba_fs(cs, ys); bbs = ba_fs(cs, ys, idx)
            o2 = np.argsort(np.abs(th - bs_))
            sens.append(dict(mode=mode, T=T, boundary=name, b=bs_, bal_acc=ba, ba_lo=ci(bbs[0])[0], ba_hi=ci(bbs[0])[1],
                             false_safe=fs, d95=d95_sorted(cs[o2], np.abs(th - bs_)[o2])))
        # ---- secondary label: this run's own long-run mean L < 5
        y2 = (pred.Lbar.values < LBAR_CUT).astype(int)
        for k in ("clf2_logistic", "clf2_knows_theta"):
            c2 = (pred[k].values.astype(int) == y2).astype(float)
            ba, fs = ba_fs(c2, y2); b2 = ba_fs(c2, y2, idx)
            sec.append(dict(mode=mode, T=T, rule=k[5:], bal_acc=ba, ba_lo=ci(b2[0])[0], ba_hi=ci(b2[0])[1], false_safe=fs,
                            agree_with_primary=float((y2 == y).mean())))
    # ---- Q1 hypothesis: RMSE ~ T^(-1/2). Slope of log RMSE on log T for the baseline, bootstrap over runs.
    slopes = {}
    for mode in ("burn", "birth"):
        ts = sorted(T for (m, T) in boots_rmse if m == mode)
        if len(ts) >= 3:
            B = np.log(np.array([boots_rmse[(mode, T)] for T in ts]))          # (nT, n_boot); paired because idx is shared
            x = np.log(ts) - np.log(ts).mean()
            sl = (x[:, None] * (B - B.mean(0))).sum(0) / (x ** 2).sum()
            est = np.polyfit(np.log(ts), np.log([r["rmse"] for r in q1 if r["mode"] == mode and r["model"] == "ridge"]), 1)[0]
            slopes[mode] = dict(slope=float(est), ci=ci(sl), contains_minus_half=bool(ci(sl)[0] <= -0.5 <= ci(sl)[1]))
    return dict(q1=pd.DataFrame(q1), q1_bands=pd.DataFrame(bands), q2=pd.DataFrame(q2), q2_by_distance=pd.DataFrame(bydist),
                q3=pd.DataFrame(q3), sensitivity=pd.DataFrame(sens), secondary=pd.DataFrame(sec)), slopes


def rank_resample(order, idx):
    """For each bootstrap row, the resampled runs listed in order of distance from the boundary."""
    rank = np.empty(len(order), int); rank[order] = np.arange(len(order))
    return [order[np.sort(rank[row])] for row in idx]


def write_tables(tabs, slopes, cfg, tag):
    for k, t in tabs.items():
        t.to_csv(os.path.join(cfg["out"], f"{tag}_{k}.csv"), index=False)
    json.dump(slopes, open(os.path.join(cfg["out"], f"{tag}_slopes.json"), "w"), indent=1)
    q1, q2 = tabs["q1"], tabs["q2"]
    pd.set_option("display.width", 220); pd.set_option("display.max_rows", 400)
    b1 = q1[q1["mode"] == "burn"]; b2 = q2[q2["mode"] == "burn"]
    lines = [f"== {tag}: RMSE in theta, window after burn-in (rows T, columns model) =="]
    lines.append(b1.pivot(index="T", columns="model", values="rmse").round(3).to_string())
    lines.append(f"\n== {tag}: balanced accuracy, primary label (theta > b*) ==")
    lines.append(b2.pivot(index="T", columns="rule", values="bal_acc").round(3).to_string())
    lines.append(f"\n== {tag}: d95 (distance from b* at which accuracy reaches 95%) ==")
    lines.append(b2.dropna(subset=["d95_not_reached"]).pivot(index="T", columns="rule", values="d95").round(3).to_string())
    for lab in ("safe", "collapse"):
        lines.append(f"\n== {tag}: d95 on the {lab} side only (NaN = 95% not reached on that side) ==")
        lines.append(b2.dropna(subset=["d95_not_reached"]).pivot(index="T", columns="rule", values=f"d95_{lab}").round(3).to_string())
    lines.append(f"\nlog-log slope of baseline RMSE on T: {json.dumps(slopes)}")
    txt = "\n".join(lines)
    open(os.path.join(cfg["out"], f"{tag}_summary.txt"), "w").write(txt + "\n")
    print(txt, flush=True)


# ---------------------------------------------------------------- commands
def load_bounds(cfg):
    b = json.load(open(os.path.join(cfg["out"], "boundary.json")))
    return b, b["Lbar_5"]["est"], {"Lbar<4": b["Lbar_4"]["est"], "Lbar<6": b["Lbar_6"]["est"], "p1>0.10": b["p1_0.1"]["est"]}


def cmd_build(cfg):
    assert not os.path.exists(os.path.join(cfg["out"], "TEST_SCORED")), "test set already scored: choices are frozen"
    cal = simulate_set("calib", cfg, CAL_LO, CAL_HI)
    bpath = os.path.join(cfg["out"], "boundary.json")
    if not os.path.exists(bpath):
        b = calibrate(cal, cfg["boot"]); json.dump(b, open(bpath, "w"), indent=1)
        log(cfg, "boundary: " + json.dumps({k: v for k, v in b.items() if k.startswith(("Lbar", "p1"))}))
    _, bstar, _ = load_bounds(cfg)
    train = simulate_set("train", cfg)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cv_and_freeze(train, bstar, cfg)
    frozen = dict(bstar=bstar, features=FEATS, ts=cfg["ts"], theta_range=[TH_LO, TH_HI], seeds=SEED0, n_runs=cfg["n"],
                  script_sha256=hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest(),
                  frozen_at=time.strftime("%Y-%m-%d %H:%M:%S"))
    json.dump(frozen, open(os.path.join(cfg["out"], "frozen.json"), "w"), indent=1)
    log(cfg, "build complete; choices frozen")
    cmd_report(cfg)


def cmd_report(cfg):
    _, bstar, bsens = load_bounds(cfg)
    preds = {(m, T): pd.read_csv(os.path.join(cfg["out"], f"cv_pred_{m}_{T}.csv")) for m in ("burn", "birth") for T in cfg["ts"]}
    tabs, slopes = evaluate(preds, bstar, bsens, cfg["boot"])
    write_tables(tabs, slopes, cfg, "cv")


def cmd_test(cfg):
    marker = os.path.join(cfg["out"], "TEST_SCORED")
    assert os.path.exists(os.path.join(cfg["out"], "frozen.json")), "run `build` first"
    assert not os.path.exists(marker), "the test set has already been scored once; it is not scored again"
    _, bstar, bsens = load_bounds(cfg)
    open(marker, "w").write(time.strftime("%Y-%m-%d %H:%M:%S") + " script sha256 "
                            + hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest() + "\n")
    test = simulate_set("test", cfg)
    preds = {}
    for mode in ("burn", "birth"):
        for T in cfg["ts"]:
            d = test[(test["mode"] == mode) & (test["T"] == T)].sort_values("run").reset_index(drop=True)
            fitted = load(os.path.join(cfg["out"], "models", f"frozen_{mode}_{T}.joblib"))
            pred = pd.DataFrame(dict(run=d.run, theta=d.theta, Lbar=d.Lbar))
            for k, v in predict_all(fitted, d, d.theta.values).items():
                pred[k] = v
            pred.to_csv(os.path.join(cfg["out"], f"test_pred_{mode}_{T}.csv"), index=False)
            preds[(mode, T)] = pred
    tabs, slopes = evaluate(preds, bstar, bsens, cfg["boot"])
    write_tables(tabs, slopes, cfg, "test")
    log(cfg, "test set scored once")


def cmd_dtcheck(cfg):
    """Limitations check: does halving the time step move the boundary or the frozen models' error?"""
    assert os.path.exists(os.path.join(cfg["out"], "frozen.json")), "run `build` first"
    b, bstar, _ = load_bounds(cfg)
    cal2 = simulate_set("dt_calib", cfg, CAL_LO, CAL_HI, dt=DT / 2)
    b2 = calibrate(cal2, cfg["boot"], seed=SEED + 11)
    ev = simulate_set("dt_eval", cfg, dt=DT / 2)
    rows = []
    rng = np.random.default_rng(SEED + 12)
    for T in cfg["ts"]:
        d = ev[(ev["mode"] == "burn") & (ev["T"] == T)].sort_values("run").reset_index(drop=True)
        fitted = load(os.path.join(cfg["out"], "models", f"frozen_burn_{T}.joblib"))
        p = predict_all(fitted, d, d.theta.values)
        e2 = (p["reg_ridge"] - d.theta.values) ** 2
        idx = rng.integers(0, len(d), (cfg["boot"], len(d)))
        y = (d.theta.values > bstar).astype(int); c = (p["clf_logistic"] == y).astype(float)
        rows.append(dict(T=T, rmse_ridge=np.sqrt(e2.mean()), rmse_lo=ci(np.sqrt(e2[idx].mean(1)))[0],
                         rmse_hi=ci(np.sqrt(e2[idx].mean(1)))[1], bias_ridge=(p["reg_ridge"] - d.theta.values).mean(),
                         bal_acc_logistic=ba_fs(c, y)[0], ba_lo=ci(ba_fs(c, y, idx)[0])[0], ba_hi=ci(ba_fs(c, y, idx)[0])[1]))
    out = dict(bstar_dt_0p01=b["Lbar_5"], bstar_dt_0p005=b2["Lbar_5"], n_calib=cfg["n"]["dt_calib"], n_eval=cfg["n"]["dt_eval"])
    json.dump(out, open(os.path.join(cfg["out"], "dtcheck.json"), "w"), indent=1)
    pd.DataFrame(rows).to_csv(os.path.join(cfg["out"], "dtcheck_frozen_models.csv"), index=False)
    print(json.dumps(out, indent=1)); print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["build", "report", "test", "dtcheck"])
    ap.add_argument("--quick", action="store_true", help="small smoke test; never use its numbers")
    ap.add_argument("--out", default=None, help="output folder (default stage1_out/ next to this file)")
    a = ap.parse_args()
    cfg = dict(n=dict(N_RUNS), ts=TS, trials=N_TRIALS, trees=RF_TREES, boot=N_BOOT,
               out=a.out or os.path.join(HERE, "stage1_out"))
    if a.quick:
        cfg.update(n={k: 200 for k in N_RUNS}, ts=[10, 100, 400], trials=3, trees=30, boot=200,
                   out=a.out or os.path.join(HERE, "stage1_out_quick"))
    os.makedirs(cfg["out"], exist_ok=True)
    {"build": cmd_build, "report": cmd_report, "test": cmd_test, "dtcheck": cmd_dtcheck}[a.command](cfg)
