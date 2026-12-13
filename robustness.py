#!/usr/bin/env python3
"""Robustness pass for boundary.py. Run after `boundary.py build` and `boundary.py test`.

    python3 robustness.py summaries     # new, range-free summaries of the stored test calls (no refitting)
    python3 robustness.py noise         # intervals for the correlation time; boundary-free uncertainty in theta
    python3 robustness.py replicates    # five independent replications of the whole experiment (fresh seeds)
    python3 robustness.py conventions   # the study repeated with the boundary at long-run mean L = 4, 5 and 6 (fresh seeds)
    python3 robustness.py all           # the four parts above
    python3 robustness.py confirm       # ONCE: a fresh confirmation set scored with the frozen rules and these summaries

What each part addresses
  summaries    accuracy at fixed distances (does not depend on the sampled range); the curve reported as a bias
               (midpoint) and a width; d80, which lies inside the sampled range at every T; distances from b* itself
               on each side; a goodness-of-fit test of the curve; intervals that also redraw b* from its own bootstrap.
               These summaries were chosen AFTER the test set had been scored; the calls themselves are unchanged.
  replicates   spread across independent training and evaluation sets, which the bootstrap does not include.
  conventions  how much the answer depends on where the boundary is drawn.
  confirm      the summaries above were chosen after the test set had been scored. The confirmation set (3,000 runs,
               fresh seeds) is generated only after every summary is fixed, and the frozen rules of boundary.py are
               scored on it once. The command refuses to run a second time.
"""
import argparse, hashlib, json, os, sys, time, warnings
import numpy as np, pandas as pd
from scipy.stats import chi2
from joblib import Parallel, delayed, load
from sklearn.isotonic import isotonic_regression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, KFold

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ["PYTHONPATH"] = HERE + os.pathsep + os.environ.get("PYTHONPATH", "")
import stage1 as S, boundary as B  # noqa: E402

OUT = os.path.join(HERE, "boundary_out"); ROB = os.path.join(OUT, "robust")
SEED = 20261213
N_BOOT = 2000
LN4, LN19 = float(np.log(4.0)), float(np.log(19.0))
REP_SEEDS = [53_000_000, 54_000_000, 55_000_000, 56_000_000, 57_000_000]
CONV = {4.0: (64_000_000, 74_000_000), 5.0: (65_000_000, 75_000_000), 6.0: (66_000_000, 76_000_000)}
CONV_HALF = 0.45          # half-width for the convention study: keeps the L = 6 range above the stationarity limit 1.5
N_SET = 3000
CONFIRM_SEED = 58_000_000


def ci(a):
    return [float(x) for x in np.nanpercentile(a, [2.5, 97.5])]


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"; print(line, flush=True)
    open(os.path.join(ROB, "log.txt"), "a").write(line + "\n")


# ---------------------------------------------------------------- shared pieces
def calib_boot():
    """Boundary estimates for long-run mean L = 4, 5, 6 with their bootstrap draws (same resamples as stage1.calibrate)."""
    cal = pd.read_csv(os.path.join(OUT, "runs_calib.csv")); one = cal[cal["T"] == cal["T"].min()]
    th, Lbar = one.theta.values, one.Lbar.values
    idx = np.random.default_rng(S.SEED + 1).integers(0, len(th), (N_BOOT, len(th)))
    return {c: dict(est=S.crossing(th, Lbar, c), boot=np.array([S.crossing(th[i], Lbar[i], c) for i in idx])) for c in (4.0, 5.0, 6.0)}


def sim_set(name, seed0, lo, hi):
    """Features for N_SET runs with theta uniform on [lo, hi]; cached."""
    path = os.path.join(ROB, f"runs_{name}.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    thetas = np.random.default_rng(seed0).uniform(lo, hi, N_SET)
    res = Parallel(n_jobs=S.NJ)(delayed(B.one_run)(i, th, seed0 + 1 + i, B.TS) for i, th in enumerate(thetas))
    df = pd.DataFrame([r for rows, _ in res for r in rows]); df.to_csv(path, index=False)
    return df


def fit_logistic(d, y):
    s = GridSearchCV(S.poly_pipe(LogisticRegression(max_iter=5000)), {"m__C": np.logspace(-3, 3, 13)},
                     cv=KFold(5, shuffle=True, random_state=SEED + 2), scoring="accuracy", n_jobs=S.NJ)
    return s.fit(d[S.FEATS].values, y).best_estimator_


def dq_sorted(c_sorted, dist_sorted, q):
    fit = isotonic_regression(c_sorted.astype(float)); k = np.argmax(fit >= q)
    return dist_sorted[k] if fit[k] >= q else np.nan


def summarise(preds, rules, bstar, half, bboot=None, seed=SEED + 5):
    """Range-free summaries of 0/1 calls. preds: {T: table with theta and one column per rule}.
    bboot: bootstrap draws of b*; if given, every resample also redraws the boundary."""
    width = 0.1 if half > 0.5 else 0.15
    bands = np.round(np.arange(0, half + 1e-9, width), 3)
    gof_edges = np.linspace(-half, half, 13)
    rows, boots = [], {}
    for T, pred in sorted(preds.items()):
        th = pred.theta.values; n = len(th); u = th - bstar; y = (u > 0).astype(int); dist = np.abs(u)
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, n, (N_BOOT, n))
        W = np.zeros((N_BOOT, n)); np.add.at(W, (np.arange(N_BOOT)[:, None], idx), 1.0)
        db = np.zeros(N_BOOT) if bboot is None else rng.choice(bboot, N_BOOT) - bstar          # redraw of b*, as a shift
        Yb = (u[None, :] > db[:, None]).astype(float)
        order = np.argsort(dist)
        for k in rules:
            call = pred[k].values.astype(float); c = (call == y).astype(float)
            Cb = (call[None, :] == Yb).astype(float)
            acc_b = (W * Cb).sum(1) / n
            u0, w = B.fit_curve(u, call); u0b, wb = B.fit_curve(u, call, W)
            m, mb = float(u0[0]), u0b - db; w = float(w[0]); boots[(k, T)] = wb
            row = dict(T=T, rule=k, acc=c.mean(), acc_lo=ci(acc_b)[0], acc_hi=ci(acc_b)[1],
                       bias=m, bias_lo=ci(mb)[0], bias_hi=ci(mb)[1],
                       d80=w * LN4, d80_lo=ci(wb * LN4)[0], d80_hi=ci(wb * LN4)[1],
                       d95=w * LN19, d95_lo=ci(wb * LN19)[0], d95_hi=ci(wb * LN19)[1])
            for q, lab, f in ((0.80, "80", LN4), (0.95, "95", LN19)):       # distance from b* itself needed on each side
                for side, sgn in (("safe", -1.0), ("collapse", 1.0)):
                    v = w * f + sgn * m; vb = wb * f + sgn * mb
                    row.update({f"need{lab}_{side}": v, f"need{lab}_{side}_lo": ci(vb)[0], f"need{lab}_{side}_hi": ci(vb)[1]})
                row[f"inside{lab}"] = bool(max(row[f"need{lab}_safe"], row[f"need{lab}_collapse"]) <= half)
                for sidev, side in ((0, "safe"), (1, "collapse")):          # nonparametric check
                    o = order[y[order] == sidev]; row[f"iso{lab}_{side}"] = dq_sorted(c[o], dist[o], q)
            # goodness of fit of the two-parameter curve, 12 equal bins
            p = 1 / (1 + np.exp(-(u - m) / w)); b_ = np.clip(np.digitize(u, gof_edges) - 1, 0, 11)
            nb = np.bincount(b_, minlength=12); kb = np.bincount(b_, weights=call, minlength=12); eb = np.bincount(b_, weights=p, minlength=12)
            pb = eb / nb; stat = float(((kb - eb) ** 2 / (nb * pb * (1 - pb))).sum())
            row.update(gof_chi2=stat, gof_p=float(chi2.sf(stat, 10)))
            for a, b in zip(bands[:-1], bands[1:]):                         # accuracy at fixed distances
                mk = ((dist >= a) & (dist < b + (b == bands[-1]))).astype(float)
                ab = (W * mk * Cb).sum(1) / np.maximum((W * mk).sum(1), 1)
                row.update({f"acc_{a:g}_{b:g}": float((mk * c).sum() / mk.sum()), f"acc_{a:g}_{b:g}_lo": ci(ab)[0], f"acc_{a:g}_{b:g}_hi": ci(ab)[1]})
            if k != rules[0]:
                dgap = (wb - boots[(rules[0], T)]) * LN4; lo, hi = ci(dgap)
                row.update(gap_d80=row["d80"] - [r for r in rows if r["T"] == T and r["rule"] == rules[0]][0]["d80"],
                           gap_lo=lo, gap_hi=hi, gap_exceeds=bool(lo > 0 or hi < 0))
            rows.append(row)
    slopes = {}
    ts = sorted(preds)
    for k in rules:
        for name, sel in (("all_T", ts), (f"T_ge_{B.T_ASYMPT}", [t for t in ts if t >= B.T_ASYMPT])):
            x = np.log(sel) - np.mean(np.log(sel)); Bm = np.log(np.array([boots[(k, t)] for t in sel]))
            sl = (x[:, None] * (Bm - Bm.mean(0))).sum(0) / (x ** 2).sum()
            v = np.log([r["d80"] for r in rows if r["rule"] == k and r["T"] in sel])
            slopes[f"{k}:{name}"] = dict(slope=float((x * (v - v.mean())).sum() / (x ** 2).sum()), ci=ci(sl))
    return pd.DataFrame(rows), slopes


# ---------------------------------------------------------------- commands
def cmd_summaries():
    bstar = json.load(open(os.path.join(OUT, "frozen.json")))["bstar"]; cb = calib_boot()
    assert abs(cb[5.0]["est"] - bstar) < 1e-9
    for tag in ("test", "cv"):
        preds = {T: pd.read_csv(os.path.join(OUT, f"{tag}_pred_{T}.csv")) for T in B.TS}
        tab, slopes = summarise(preds, B.RULES, bstar, B.HALF, cb[5.0]["boot"])
        tab.to_csv(os.path.join(OUT, f"robust_{tag}_summary.csv"), index=False)
        json.dump(slopes, open(os.path.join(OUT, f"robust_{tag}_slopes.json"), "w"), indent=1)
        # the prediction for the mean-L rule, summarised the same way (d80)
        if tag == "test":
            stats = pd.read_csv(os.path.join(OUT, "longrun_stats.csv")); rows = []
            for T in B.TS:
                u = preds[T].theta.values - bstar; u0, w = B.fit_curve(u, B.predict_meanL(stats, u, T))
                o = tab[(tab["T"] == T) & (tab.rule == "meanL")].iloc[0]
                rows.append(dict(T=T, d80_pred=float(w[0] * LN4), d80_obs=o.d80, d80_obs_lo=o.d80_lo, d80_obs_hi=o.d80_hi,
                                 inside=bool(o.d80_lo <= w[0] * LN4 <= o.d80_hi), bias_pred=float(u0[0]), bias_obs=o.bias))
            pd.DataFrame(rows).to_csv(os.path.join(OUT, "robust_test_theory.csv"), index=False)
        log(f"summaries ({tag}) written")
    t = pd.read_csv(os.path.join(OUT, "robust_test_summary.csv")); pd.set_option("display.width", 250)
    print(t[t.rule == "logistic"][["T", "acc", "acc_lo", "acc_hi", "bias", "bias_lo", "bias_hi", "d80", "d80_lo", "d80_hi", "need80_safe",
                                   "need80_collapse", "iso80_safe", "iso80_collapse", "need95_safe", "need95_collapse", "inside95", "gof_p",
                                   "acc_0_0.1", "acc_0.2_0.3", "acc_0.5_0.6"]].round(3).to_string(index=False))
    print(json.dumps(json.load(open(os.path.join(OUT, "robust_test_slopes.json")))))


def cmd_noise():
    """Bootstrap intervals (over runs) for the correlation time, and the boundary-free uncertainty in theta."""
    bstar = json.load(open(os.path.join(OUT, "frozen.json")))["bstar"]
    tr = pd.read_csv(os.path.join(OUT, "runs_train.csv")); one = tr[tr["T"] == B.TS[0]].sort_values("run")
    theta = one.theta.values; u = theta - bstar
    coef = np.polyfit(theta, np.log(one.Lbar.values), 3)
    D = np.load(os.path.join(OUT, "longL_train.npy")).astype(float) - np.exp(np.polyval(coef, theta))[:, None]
    n = D.shape[1]
    Sk = np.stack([(D[:, :n - k] * D[:, k:]).sum(1) for k in range(B.KMAX + 1)], axis=1)       # per-run lag sums
    cnt = n - np.arange(B.KMAX + 1)

    def tau_of(c):
        rho = c / c[0]; kpos = int(np.argmax(rho <= 0)) if (rho <= 0).any() else B.KMAX + 1
        return 0.5 + rho[1:kpos].sum()

    rng = np.random.default_rng(SEED + 9); rows = []
    for a, b in zip(B.BIN_EDGES[:-1], B.BIN_EDGES[1:]):
        m = np.where((u >= a) & (u < b + (b == B.BIN_EDGES[-1])))[0]; mid = (a + b) / 2
        c = Sk[m].sum(0) / (len(m) * cnt)
        tb = [tau_of(Sk[rng.choice(m, len(m))].sum(0) / (len(m) * cnt)) for _ in range(N_BOOT)]
        th_mid = bstar + mid; mu = np.exp(np.polyval(coef, th_mid)); slope = mu * np.polyval(np.polyder(coef), th_mid)
        row = dict(u_mid=mid, n=len(m), tau=tau_of(c), tau_lo=ci(tb)[0], tau_hi=ci(tb)[1], mu=mu, dmu_dtheta=slope)
        for T in B.TS:
            k = np.arange(1, T); sd = np.sqrt((c[0] + 2 * ((1 - k / T) * c[k]).sum()) / T)
            row[f"sigma_theta_T{T}"] = sd / abs(slope)            # sd of window-mean L converted to units of theta
        rows.append(row)
    res = pd.DataFrame(rows); res.to_csv(os.path.join(OUT, "robust_noise.csv"), index=False)
    print(res[["u_mid", "n", "tau", "tau_lo", "tau_hi", "dmu_dtheta", "sigma_theta_T25", "sigma_theta_T100", "sigma_theta_T400"]].round(3).to_string(index=False))
    log("noise written")


def cmd_replicates():
    """Five independent replications: train on set i, evaluate on set i+1 (all fresh seeds; the test set is not used)."""
    bstar = json.load(open(os.path.join(OUT, "frozen.json")))["bstar"]
    sets = [sim_set(f"rep{i}", s, bstar - B.HALF, bstar + B.HALF) for i, s in enumerate(REP_SEEDS)]
    log("replicate sets simulated")
    rows = []
    for i in range(len(sets)):
        tr, ev = sets[i], sets[(i + 1) % len(sets)]
        for T in B.TS:
            d = tr[tr["T"] == T].sort_values("run"); e = ev[ev["T"] == T].sort_values("run")
            m = fit_logistic(d, (d.theta.values > bstar).astype(int))
            u = e.theta.values - bstar; y = (u > 0).astype(int)
            for rule, call in (("logistic", m.predict(e[S.FEATS].values)), ("meanL", (e.L_mean.values < B.L_CUT).astype(int))):
                u0, w = B.fit_curve(u, call.astype(float))
                rows.append(dict(rep=i, T=T, rule=rule, acc=float((call == y).mean()), bias=float(u0[0]), d80=float(w[0] * LN4), d95=float(w[0] * LN19)))
        log(f"replicate {i} done")
    res = pd.DataFrame(rows); res.to_csv(os.path.join(OUT, "robust_replicates.csv"), index=False)
    g = res.groupby(["rule", "T"]).agg(acc_mean=("acc", "mean"), acc_sd=("acc", "std"), acc_min=("acc", "min"), acc_max=("acc", "max"),
                                       d80_mean=("d80", "mean"), d80_sd=("d80", "std"), d80_min=("d80", "min"), d80_max=("d80", "max"),
                                       bias_mean=("bias", "mean"), bias_sd=("bias", "std")).reset_index()
    sl = []
    for (rule, rep), d in res.groupby(["rule", "rep"]):
        d = d.sort_values("T"); sl.append(dict(rule=rule, rep=rep, slope_all=np.polyfit(np.log(d["T"]), np.log(d.d80), 1)[0],
                                                slope_ge50=np.polyfit(np.log(d["T"][d["T"] >= 50]), np.log(d.d80[d["T"] >= 50]), 1)[0]))
    pd.DataFrame(sl).to_csv(os.path.join(OUT, "robust_replicate_slopes.csv"), index=False)
    g.to_csv(os.path.join(OUT, "robust_replicates_summary.csv"), index=False)
    pd.set_option("display.width", 250); print(g.round(3).to_string(index=False)); print(pd.DataFrame(sl).round(3).to_string(index=False))


def cmd_conventions():
    """The study repeated with the boundary drawn at long-run mean L = 4, 5 and 6 (range b +/- 0.45, fresh seeds)."""
    cb = calib_boot(); out = []; slopes = {}
    for cut, (s_tr, s_ev) in CONV.items():
        b = cb[cut]["est"]
        tr = sim_set(f"conv{cut:g}_train", s_tr, b - CONV_HALF, b + CONV_HALF); ev = sim_set(f"conv{cut:g}_eval", s_ev, b - CONV_HALF, b + CONV_HALF)
        preds = {}
        for T in B.TS:
            d = tr[tr["T"] == T].sort_values("run"); e = ev[ev["T"] == T].sort_values("run")
            m = fit_logistic(d, (d.theta.values > b).astype(int))
            preds[T] = pd.DataFrame(dict(theta=e.theta.values, logistic=m.predict(e[S.FEATS].values), meanL=(e.L_mean.values < cut).astype(int)))
        tab, sl = summarise(preds, ["logistic", "meanL"], b, CONV_HALF, cb[cut]["boot"])
        tab.insert(0, "cut", cut); tab.insert(1, "boundary", b); out.append(tab); slopes[f"L={cut:g}"] = sl
        log(f"convention L = {cut:g}: boundary {b:.3f} [{ci(cb[cut]['boot'])[0]:.3f}, {ci(cb[cut]['boot'])[1]:.3f}] done")
    res = pd.concat(out); res.to_csv(os.path.join(OUT, "robust_conventions.csv"), index=False)
    json.dump(slopes, open(os.path.join(OUT, "robust_conventions_slopes.json"), "w"), indent=1)
    pd.set_option("display.width", 250)
    print(res[res.rule == "logistic"][["cut", "boundary", "T", "acc", "bias", "d80", "d80_lo", "d80_hi", "need80_safe", "need80_collapse", "gof_p"]].round(3).to_string(index=False))
    print(json.dumps(slopes))


def theory_table(preds, tab, bstar):
    stats = pd.read_csv(os.path.join(OUT, "longrun_stats.csv")); rows = []
    for T in B.TS:
        u = preds[T].theta.values - bstar; u0, w = B.fit_curve(u, B.predict_meanL(stats, u, T))
        o = tab[(tab["T"] == T) & (tab.rule == "meanL")].iloc[0]
        rows.append(dict(T=T, d80_pred=float(w[0] * LN4), d80_obs=o.d80, d80_obs_lo=o.d80_lo, d80_obs_hi=o.d80_hi,
                         inside=bool(o.d80_lo <= w[0] * LN4 <= o.d80_hi), bias_pred=float(u0[0]), bias_obs=o.bias))
    return pd.DataFrame(rows)


def cmd_confirm():
    """A fresh set, generated after every summary was fixed; the frozen rules are scored on it once."""
    marker = os.path.join(OUT, "CONFIRM_SCORED")
    assert not os.path.exists(marker), "the confirmation set has already been scored once; it is not scored again"
    sha = lambda f: hashlib.sha256(open(os.path.join(HERE, f), "rb").read()).hexdigest()
    open(marker, "w").write(time.strftime("%Y-%m-%d %H:%M:%S") + f" robustness.py {sha('robustness.py')} boundary.py {sha('boundary.py')}\n")
    bstar = json.load(open(os.path.join(OUT, "frozen.json")))["bstar"]; cb = calib_boot()
    ev = sim_set("confirm", CONFIRM_SEED, bstar - B.HALF, bstar + B.HALF)
    preds = {}
    for T in B.TS:
        d = ev[ev["T"] == T].sort_values("run").reset_index(drop=True)
        fitted = load(os.path.join(OUT, "models", f"frozen_{T}.joblib"))
        preds[T] = pd.DataFrame(dict(run=d.run, theta=d.theta, **B.call_rules(fitted, d)))
        preds[T].to_csv(os.path.join(OUT, f"confirm_pred_{T}.csv"), index=False)
    tab, slopes = summarise(preds, B.RULES, bstar, B.HALF, cb[5.0]["boot"])
    tab.to_csv(os.path.join(OUT, "robust_confirm_summary.csv"), index=False)
    json.dump(slopes, open(os.path.join(OUT, "robust_confirm_slopes.json"), "w"), indent=1)
    theory_table(preds, tab, bstar).to_csv(os.path.join(OUT, "robust_confirm_theory.csv"), index=False)
    # the original summaries of boundary.py as well (binned curves for the figure, overall accuracy, d95 from the midpoint)
    stats = pd.read_csv(os.path.join(OUT, "longrun_stats.csv"))
    tabs, sl = B.evaluate(preds, bstar, stats, N_BOOT)
    for k, t in tabs.items():
        t.to_csv(os.path.join(OUT, f"confirm_{k}.csv"), index=False)
    json.dump(sl, open(os.path.join(OUT, "confirm_slopes.json"), "w"), indent=1)
    log("confirmation set scored once")
    pd.set_option("display.width", 250)
    print(tab[tab.rule == "logistic"][["T", "acc", "acc_lo", "acc_hi", "bias", "bias_lo", "bias_hi", "d80", "d80_lo", "d80_hi", "need80_safe",
                                       "need80_collapse", "need95_safe", "need95_collapse", "inside95", "gof_p", "acc_0_0.1", "acc_0.2_0.3", "acc_0.5_0.6"]].round(3).to_string(index=False))
    print(json.dumps(slopes))


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["summaries", "noise", "replicates", "conventions", "all", "confirm"])
    a = ap.parse_args(); os.makedirs(ROB, exist_ok=True)
    cmds = dict(summaries=cmd_summaries, noise=cmd_noise, replicates=cmd_replicates, conventions=cmd_conventions)
    if a.command == "confirm":
        cmd_confirm()
    else:
        for c in (cmds if a.command == "all" else [a.command]):
            cmds[c]()
