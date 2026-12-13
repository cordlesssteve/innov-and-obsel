#!/usr/bin/env python3
"""How long must an innovation-obsolescence system be watched to tell which side of the collapse
boundary it is on, as a function of its distance from the boundary?

    python3 boundary.py build     # calibration (b*), training runs, long-run statistics, nested CV, freeze
    python3 boundary.py report    # tables from the out-of-fold predictions on the training set
    python3 boundary.py test      # ONCE, after build: simulate the test set and score the frozen rules
    add --quick for a small smoke test (writes to boundary_out_quick/; never use its numbers)

Design
  theta = r_o/r is drawn uniformly from b* +/- HALF, so the two sides are balanced.
  b* (theta at which long-run mean L = 5) comes from the calibration set of stage1.py (same seeds).
  Observation: (L, n0, N) once per time unit for T time units starting at t = 500.
  Decision rules (1 = "collapse side"):
    meanL      window-mean L < 5. No fitted parameter. Its accuracy is PREDICTED from the long-run mean,
               variance and autocovariance of L (t = 1000-2000 of the training runs), i.e. noise / slope.
    logistic   course baseline: logistic regression on degree-2 polynomial features of 15 summaries
    logit1     logistic regression on window-mean L alone (one feature, learned cut)
    boosting   histogram gradient boosting on the 15 summaries, 30 random-search trials
  Summary: for each rule and T, a two-parameter logistic curve P(call collapse | theta) is fitted;
  its width gives d95, the distance from the curve's midpoint at which 95% of calls are correct.
Imports the simulator wrapper and helpers from stage1.py; does not modify any existing file.
"""
import argparse, hashlib, json, os, sys, time, warnings
import numpy as np, pandas as pd
from scipy.stats import loguniform, norm
from joblib import Parallel, delayed, dump, load
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import stage1 as S  # noqa: E402  (simulate wrapper, model constants, features, calibration, isotonic d95)

HALF = 0.6                       # theta in [b* - HALF, b* + HALF]; lower end stays above the stationarity limit 1.5
TS = [5, 10, 25, 50, 100, 200, 400]
T_ASYMPT = 50                    # slope of log d95 on log T is also reported for T >= T_ASYMPT (fixed before any result)
L_CUT = 5.0                      # the boundary's own criterion, applied to the window
KMAX = 600                       # autocovariance lags used (longest window is 400)
SEED = 20261212
SEED0 = dict(train=51_000_000, test=52_000_000)
N_RUNS = dict(calib=1500, train=3000, test=3000)
N_OUTER, N_INNER, N_TRIALS, N_BOOT = 5, 5, 30, 2000
BIN_EDGES = np.round(np.arange(-HALF, HALF + 1e-9, 0.1), 2)     # signed distance theta - b*
RULES = ["logistic", "meanL", "logit1", "boosting"]
LN19 = float(np.log(19.0))
NJ = S.NJ


# ---------------------------------------------------------------- simulation
def one_run(i, theta, seed, ts):
    o = S.simulate(S.G, theta * S.R, S.R, S.RD, S.INN, T=float(S.T_END), dt=S.DT, L_cap=S.L_CAP, seed=int(seed))
    assert not o["hit_cap"] and len(o["L"]) >= S.LONG1
    L, n0, N = o["L"], o["n0"], o["N"]
    base = dict(run=i, theta=theta, seed=int(seed), Lbar=L[S.LONG0:S.LONG1].mean())
    rows = [dict(base, T=T, **S.window_features(L[S.WIN0:S.WIN0 + T], n0[S.WIN0:S.WIN0 + T], N[S.WIN0:S.WIN0 + T])) for T in ts]
    return rows, L[S.LONG0:S.LONG1].astype(np.int16)        # long-run record of L, for the noise statistics


def simulate_set(name, cfg, bstar):
    path = os.path.join(cfg["out"], f"runs_{name}.csv")
    if os.path.exists(path):
        lp = os.path.join(cfg["out"], f"longL_{name}.npy")
        return pd.read_csv(path), (np.load(lp) if os.path.exists(lp) else None)
    n = cfg["n"][name]
    thetas = np.random.default_rng(SEED0[name]).uniform(bstar - HALF, bstar + HALF, n)
    t0 = time.time()
    res = Parallel(n_jobs=NJ)(delayed(one_run)(i, th, SEED0[name] + 1 + i, cfg["ts"]) for i, th in enumerate(thetas))
    df = pd.DataFrame([r for rows, _ in res for r in rows]); longL = np.array([a for _, a in res])
    df.to_csv(path, index=False)
    if name == "train":                                   # the test set's long-run records are never kept or used
        np.save(os.path.join(cfg["out"], f"longL_{name}.npy"), longL)
    S.log(cfg, f"simulated {name}: {n} runs, theta in [{bstar - HALF:.3f}, {bstar + HALF:.3f}], {time.time() - t0:.0f} s")
    return df, longL


# ---------------------------------------------------------------- prediction for the meanL rule: noise over slope
def longrun_stats(train, longL, bstar, ts):
    """Long-run mean, autocovariance and correlation time of L by bin of theta (training runs, t = 1000-2000).
    Deviations are taken from a smooth mean curve mu(theta) fitted across runs, not from each run's own mean:
    subtracting a run's own mean removes slow fluctuations and biases the autocovariance (and tau) downwards."""
    one = train[train["T"] == ts[0]].sort_values("run")
    theta = one.theta.values; u = theta - bstar
    mu_fit = np.exp(np.polyval(np.polyfit(theta, np.log(one.Lbar.values), 3), theta))
    D = longL.astype(float) - mu_fit[:, None]
    rows = []
    for a, b in zip(BIN_EDGES[:-1], BIN_EDGES[1:]):
        m = (u >= a) & (u < b + (b == BIN_EDGES[-1]))
        d = D[m]; n = d.shape[1]
        c = np.array([(d[:, :n - k] * d[:, k:]).mean() for k in range(KMAX + 1)])
        rho = c / c[0]
        kpos = int(np.argmax(rho <= 0)) if (rho <= 0).any() else KMAX + 1     # sum the initial positive part only
        row = dict(u_mid=(a + b) / 2, n=int(m.sum()), mu=one.Lbar.values[m].mean(), var=c[0], tau=0.5 + rho[1:kpos].sum())
        for T in ts:
            k = np.arange(1, T)
            row[f"sd_T{T}"] = np.sqrt((c[0] + 2 * ((1 - k / T) * c[k]).sum()) / T)   # sd of a T-sample time average
        rows.append(row)
    return pd.DataFrame(rows)


def noise_check(train, stats, bstar, ts):
    """Does the predicted sd of window-mean L match its spread across training runs? Also its skewness."""
    one = train[train["T"] == ts[0]].sort_values("run")
    coef = np.polyfit(one.theta.values, np.log(one.Lbar.values), 3)
    rows = []
    for T in ts:
        d = train[train["T"] == T].sort_values("run"); u = d.theta.values - bstar
        r = d.L_mean.values - np.exp(np.polyval(coef, d.theta.values))
        for i, (a, b) in enumerate(zip(BIN_EDGES[:-1], BIN_EDGES[1:])):
            m = (u >= a) & (u < b + (b == BIN_EDGES[-1])); x = r[m]
            rows.append(dict(T=T, u_mid=(a + b) / 2, sd_window=x.std(), sd_predicted=stats[f"sd_T{T}"].iloc[i],
                             ratio=x.std() / stats[f"sd_T{T}"].iloc[i], skew=float(((x - x.mean()) ** 3).mean() / x.std() ** 3)))
    return pd.DataFrame(rows)


def predict_meanL(stats, u, T):
    """P(window-mean L < 5) at signed distance u, Gaussian time average with the measured mean and sd."""
    mu = np.exp(np.polyval(np.polyfit(stats.u_mid, np.log(stats.mu), 3), u))
    sd = np.exp(np.polyval(np.polyfit(stats.u_mid, np.log(stats[f"sd_T{T}"]), 3), u))
    return norm.cdf((L_CUT - mu) / sd)


# ---------------------------------------------------------------- learned rules
def searches(cfg):
    inner = KFold(N_INNER, shuffle=True, random_state=SEED + 2)
    return {
        "logistic": GridSearchCV(S.poly_pipe(LogisticRegression(max_iter=5000)), {"m__C": np.logspace(-3, 3, 13)},
                                 cv=inner, scoring="accuracy", n_jobs=NJ),
        "boosting": RandomizedSearchCV(HistGradientBoostingClassifier(early_stopping=False, random_state=SEED), S.GB_SPACE,
                                       n_iter=cfg["trials"], cv=inner, scoring="accuracy", random_state=SEED + 3, n_jobs=NJ),
    }


def fit_rules(d, y, cfg):
    fitted, chosen = {}, {}
    for k, s in searches(cfg).items():
        s.fit(d[S.FEATS].values, y); fitted[k] = s.best_estimator_; chosen[k] = S.jsonable({k: s.best_params_})[k]
    fitted["logit1"] = Pipeline([("sc", StandardScaler()), ("m", LogisticRegression(C=1e6, max_iter=5000))]).fit(d[["L_mean"]].values, y)
    sc, m = fitted["logit1"].named_steps["sc"], fitted["logit1"].named_steps["m"]
    chosen["logit1"] = dict(cut_on_mean_L=float(sc.mean_[0] - m.intercept_[0] / m.coef_[0, 0] * sc.scale_[0]))
    return fitted, chosen


def call_rules(fitted, d):
    out = {k: fitted[k].predict(d[S.FEATS].values).astype(int) for k in ("logistic", "boosting")}
    out["logit1"] = fitted["logit1"].predict(d[["L_mean"]].values).astype(int)
    out["meanL"] = (d.L_mean.values < L_CUT).astype(int)
    return out


def cv_and_freeze(train, bstar, cfg):
    os.makedirs(os.path.join(cfg["out"], "models"), exist_ok=True)
    for T in cfg["ts"]:
        ppath = os.path.join(cfg["out"], f"cv_pred_{T}.csv"); mpath = os.path.join(cfg["out"], "models", f"frozen_{T}.joblib")
        if os.path.exists(ppath) and os.path.exists(mpath):
            continue
        t0 = time.time()
        d = train[train["T"] == T].sort_values("run").reset_index(drop=True)
        y = (d.theta.values > bstar).astype(int)
        pred = pd.DataFrame(dict(run=d.run, theta=d.theta, fold=-1, **{k: -1 for k in RULES}))
        folds = []
        for f, (tr, va) in enumerate(KFold(N_OUTER, shuffle=True, random_state=SEED).split(d)):
            fitted, chosen = fit_rules(d.iloc[tr], y[tr], cfg)
            for k, v in call_rules(fitted, d.iloc[va]).items():
                pred.loc[va, k] = v
            pred.loc[va, "fold"] = f; folds.append(chosen)
        pred.to_csv(ppath, index=False)
        fitted, chosen = fit_rules(d, y, cfg)
        dump(fitted, mpath)
        json.dump(dict(outer_folds=folds, frozen=chosen), open(os.path.join(cfg["out"], f"choices_{T}.json"), "w"), indent=1)
        S.log(cfg, f"cv + freeze T={T}: {time.time() - t0:.0f} s")


# ---------------------------------------------------------------- evaluation
def fit_curve(u, y, W=None, iters=25):
    """Logistic curve P(call collapse) = 1/(1+exp(-(u-u0)/w)) by Newton's method. u = theta - b*.
    y may be 0/1 calls or probabilities. W: optional (B, n) bootstrap count weights -> arrays of length B."""
    W = np.ones((1, len(u))) if W is None else W
    a = np.zeros(len(W)); b = np.full(len(W), 5.0)
    with np.errstate(all="ignore"):
        for _ in range(iters):
            p = 1 / (1 + np.exp(-(a[:, None] + b[:, None] * u[None, :])))
            g0 = (W * (y - p)).sum(1); g1 = (W * (y - p) * u).sum(1)
            h = W * p * (1 - p); h00 = h.sum(1) + 1e-9; h01 = (h * u).sum(1); h11 = (h * u * u).sum(1) + 1e-9
            det = h00 * h11 - h01 ** 2
            a = a + (h11 * g0 - h01 * g1) / det; b = b + (h00 * g1 - h01 * g0) / det
        ok = np.isfinite(a) & np.isfinite(b) & (b > 0) & (b < 1e4)
        u0 = np.where(ok, -a / b, np.nan); w = np.where(ok, 1 / b, np.nan)
    return u0, w


def ci(a):
    return [float(x) for x in np.nanpercentile(a, [2.5, 97.5])]


def evaluate(preds, bstar, stats, n_boot, seed=SEED + 5):
    """preds: {T: table with theta and one 0/1 column per rule}. Bootstrap over runs, shared across rules and T."""
    summ, bins, theory, boots_w = [], [], [], {}
    for T, pred in sorted(preds.items()):
        th = pred.theta.values; n = len(th); u = th - bstar; y = (u > 0).astype(int)
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, n, (n_boot, n))
        W = np.zeros((n_boot, n)); np.add.at(W, (np.arange(n_boot)[:, None], idx), 1.0)
        dist = np.abs(u); order = np.argsort(dist); boot_orders = S.rank_resample(order, idx)
        cor = {k: (pred[k].values == y).astype(float) for k in RULES}
        acc_b = {k: (W * c).sum(1) / n for k, c in cor.items()}
        for k in RULES:
            call = pred[k].values.astype(float); c = cor[k]
            u0, w = fit_curve(u, call); u0b, wb = fit_curve(u, call, W)
            boots_w[(k, T)] = wb
            row = dict(T=T, rule=k, acc=c.mean(), acc_lo=ci(acc_b[k])[0], acc_hi=ci(acc_b[k])[1],
                       false_safe=float(1 - c[y == 1].mean()), false_alarm=float(1 - c[y == 0].mean()),
                       midpoint=float(u0[0]), mid_lo=ci(u0b)[0], mid_hi=ci(u0b)[1],
                       d95=float(w[0] * LN19), d95_lo=ci(wb * LN19)[0], d95_hi=ci(wb * LN19)[1],
                       # distance from b* itself (not the curve's midpoint) needed on each side
                       need_safe=float(w[0] * LN19 - u0[0]), need_collapse=float(w[0] * LN19 + u0[0]))
            if k != "logistic":
                dgap = acc_b[k] - acc_b["logistic"]; lo, hi = ci(dgap)
                row.update(gap_acc=c.mean() - cor["logistic"].mean(), gap_lo=lo, gap_hi=hi, gap_exceeds=bool(lo > 0 or hi < 0))
                dw = (wb - boots_w[("logistic", T)]) * LN19; lo, hi = ci(dw)
                row.update(gap_d95=row["d95"] - summ_lookup(summ, T, "logistic")["d95"], gapd_lo=lo, gapd_hi=hi,
                           gapd_exceeds=bool(lo > 0 or hi < 0))
            for side, lab in ((0, "safe"), (1, "collapse")):     # nonparametric check: isotonic accuracy against distance
                o_s = order[y[order] == side]
                bs = np.array([S.d95_sorted(c[o[y[o] == side]], dist[o[y[o] == side]]) for o in boot_orders])
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    row.update({f"iso_{lab}": S.d95_sorted(c[o_s], dist[o_s]), f"iso_{lab}_lo": ci(bs)[0], f"iso_{lab}_hi": ci(bs)[1],
                                f"iso_{lab}_not_reached": float(np.isnan(bs).mean())})
            summ.append(row)
            for a, b in zip(BIN_EDGES[:-1], BIN_EDGES[1:]):
                m = ((u >= a) & (u < b + (b == BIN_EDGES[-1]))).astype(float)
                pb = (W * m * call).sum(1) / np.maximum((W * m).sum(1), 1)
                bins.append(dict(T=T, rule=k, u_lo=a, u_hi=b, n=int(m.sum()), p_collapse=float((m * call).sum() / m.sum()),
                                 p_lo=ci(pb)[0], p_hi=ci(pb)[1]))
        # prediction for the meanL rule from long-run statistics (no window data used)
        p = predict_meanL(stats, u, T)
        u0, w = fit_curve(u, p)
        obs = summ_lookup(summ, T, "meanL")
        acc_pred = float(np.where(y == 1, p, 1 - p).mean())
        theory.append(dict(T=T, acc_pred=acc_pred, acc_obs=obs["acc"], acc_obs_lo=obs["acc_lo"], acc_obs_hi=obs["acc_hi"],
                           d95_pred=float(w[0] * LN19), d95_obs=obs["d95"], d95_obs_lo=obs["d95_lo"], d95_obs_hi=obs["d95_hi"],
                           inside=bool(obs["d95_lo"] <= w[0] * LN19 <= obs["d95_hi"]),
                           mid_pred=float(u0[0]), mid_obs=obs["midpoint"], mid_obs_lo=obs["mid_lo"], mid_obs_hi=obs["mid_hi"]))
    # scaling with T: slope of log d95 on log T (paired bootstrap), all T and T >= T_ASYMPT
    slopes = {}
    ts = sorted(preds)
    for k in RULES + ["meanL_predicted"]:
        for name, sel in (("all_T", ts), (f"T_ge_{T_ASYMPT}", [t for t in ts if t >= T_ASYMPT])):
            if len(sel) < 3:
                continue
            x = np.log(sel) - np.mean(np.log(sel))
            if k == "meanL_predicted":
                v = np.log([r["d95_pred"] for r in theory if r["T"] in sel])
                slopes[f"{k}:{name}"] = dict(slope=float((x * (v - v.mean())).sum() / (x ** 2).sum()))
                continue
            B = np.log(np.array([boots_w[(k, t)] for t in sel]))
            sl = (x[:, None] * (B - B.mean(0))).sum(0) / (x ** 2).sum()
            v = np.log([summ_lookup(summ, t, k)["d95"] for t in sel])
            lo, hi = ci(sl)
            slopes[f"{k}:{name}"] = dict(slope=float((x * (v - v.mean())).sum() / (x ** 2).sum()), ci=[lo, hi],
                                         contains_minus_half=bool(lo <= -0.5 <= hi))
    return dict(summary=pd.DataFrame(summ), bins=pd.DataFrame(bins), theory=pd.DataFrame(theory)), slopes


def summ_lookup(summ, T, rule):
    return [r for r in summ if r["T"] == T and r["rule"] == rule][0]


def write_tables(tabs, slopes, stats, cfg, tag):
    for k, t in tabs.items():
        t.to_csv(os.path.join(cfg["out"], f"{tag}_{k}.csv"), index=False)
    json.dump(slopes, open(os.path.join(cfg["out"], f"{tag}_slopes.json"), "w"), indent=1)
    s = tabs["summary"]; pd.set_option("display.width", 220)
    lines = [f"== {tag}: accuracy (rows T, columns rule) ==", s.pivot(index="T", columns="rule", values="acc").round(3).to_string(),
             f"\n== {tag}: d95 = distance from the curve midpoint for 95% correct ==", s.pivot(index="T", columns="rule", values="d95").round(3).to_string(),
             f"\n== {tag}: curve midpoint minus b* ==", s.pivot(index="T", columns="rule", values="midpoint").round(3).to_string(),
             f"\n== {tag}: meanL rule, predicted from long-run statistics vs observed ==", tabs["theory"].round(3).to_string(index=False),
             "\n== long-run statistics of L by signed distance from b* ==", stats[["u_mid", "n", "mu", "var", "tau"]].round(3).to_string(index=False),
             f"\nslopes of log d95 on log T: {json.dumps(slopes)}"]
    txt = "\n".join(lines); open(os.path.join(cfg["out"], f"{tag}_summary.txt"), "w").write(txt + "\n"); print(txt, flush=True)


# ---------------------------------------------------------------- commands
def load_frozen(cfg):
    fz = json.load(open(os.path.join(cfg["out"], "frozen.json")))
    return fz["bstar"], pd.read_csv(os.path.join(cfg["out"], "longrun_stats.csv"))


def cmd_build(cfg):
    assert not os.path.exists(os.path.join(cfg["out"], "TEST_SCORED")), "test set already scored: choices are frozen"
    scfg = dict(out=cfg["out"], n=dict(calib=cfg["n"]["calib"]), ts=[TS[0]])
    cal = S.simulate_set("calib", scfg, S.CAL_LO, S.CAL_HI)            # same seeds as stage1.py -> same b*
    bpath = os.path.join(cfg["out"], "boundary.json")
    if not os.path.exists(bpath):
        json.dump(S.calibrate(cal, cfg["boot"]), open(bpath, "w"), indent=1)
    b = json.load(open(bpath)); bstar = b["Lbar_5"]["est"]
    S.log(cfg, f"b* = {bstar:.4f} {b['Lbar_5']['ci']}")
    train, longL = simulate_set("train", cfg, bstar)
    stats = longrun_stats(train, longL, bstar, cfg["ts"]); stats.to_csv(os.path.join(cfg["out"], "longrun_stats.csv"), index=False)
    nc = noise_check(train, stats, bstar, cfg["ts"]); nc.to_csv(os.path.join(cfg["out"], "noise_check.csv"), index=False)
    S.log(cfg, "noise check, median over theta bins of (sd of window mean / predicted sd) and skewness by T: "
          + json.dumps({int(T): [round(float(g.ratio.median()), 3), round(float(g["skew"].median()), 2)] for T, g in nc.groupby("T")}))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cv_and_freeze(train, bstar, cfg)
    json.dump(dict(bstar=bstar, half_width=HALF, features=S.FEATS, ts=cfg["ts"], seeds=SEED0, n_runs=cfg["n"], L_cut=L_CUT,
                   script_sha256=hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest(),
                   frozen_at=time.strftime("%Y-%m-%d %H:%M:%S")), open(os.path.join(cfg["out"], "frozen.json"), "w"), indent=1)
    S.log(cfg, "build complete; choices frozen")
    cmd_report(cfg)


def cmd_report(cfg):
    bstar, stats = load_frozen(cfg)
    preds = {T: pd.read_csv(os.path.join(cfg["out"], f"cv_pred_{T}.csv")) for T in cfg["ts"]}
    tabs, slopes = evaluate(preds, bstar, stats, cfg["boot"])
    write_tables(tabs, slopes, stats, cfg, "cv")


def cmd_test(cfg):
    marker = os.path.join(cfg["out"], "TEST_SCORED")
    assert os.path.exists(os.path.join(cfg["out"], "frozen.json")), "run `build` first"
    assert not os.path.exists(marker), "the test set has already been scored once; it is not scored again"
    bstar, stats = load_frozen(cfg)
    open(marker, "w").write(time.strftime("%Y-%m-%d %H:%M:%S") + " script sha256 "
                            + hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest() + "\n")
    test, _ = simulate_set("test", cfg, bstar)
    preds = {}
    for T in cfg["ts"]:
        d = test[test["T"] == T].sort_values("run").reset_index(drop=True)
        fitted = load(os.path.join(cfg["out"], "models", f"frozen_{T}.joblib"))
        pred = pd.DataFrame(dict(run=d.run, theta=d.theta, **call_rules(fitted, d)))
        pred.to_csv(os.path.join(cfg["out"], f"test_pred_{T}.csv"), index=False); preds[T] = pred
    tabs, slopes = evaluate(preds, bstar, stats, cfg["boot"])
    write_tables(tabs, slopes, stats, cfg, "test")
    S.log(cfg, "test set scored once")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["build", "report", "test"])
    ap.add_argument("--quick", action="store_true"); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = dict(n=dict(N_RUNS), ts=TS, trials=N_TRIALS, boot=N_BOOT, out=a.out or os.path.join(HERE, "boundary_out"))
    if a.quick:
        cfg.update(n=dict(calib=300, train=400, test=400), ts=[10, 50, 100, 400], trials=3, boot=200,
                   out=a.out or os.path.join(HERE, "boundary_out_quick"))
    os.makedirs(cfg["out"], exist_ok=True)
    {"build": cmd_build, "report": cmd_report, "test": cmd_test}[a.command](cfg)
