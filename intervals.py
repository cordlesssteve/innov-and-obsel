#!/usr/bin/env python3
"""Intervals for quantities that boundary.py and robustness.py report without one. Run after `robustness.py confirm`.

    python3 intervals.py        # about 2 minutes; writes boundary_out/extras_*.csv and extras_slopes.json

Adds error bars only: no rule is refitted and no reported value changes. boundary.py and robustness.py are not
modified, so their recorded hashes in TEST_SCORED and CONFIRM_SCORED still match.
  extras_curvefree.csv   confirmation set: curve-free (isotonic) distance for 80% on each side, false-alarm and
                         false-safe rates, each with a bootstrap interval over confirmation runs
  extras_noise.csv       correlation time and noise/slope by bin of theta, bootstrap over training runs
  extras_noisecheck.csv  noise check (ratio of observed to predicted sd of window-mean L; its skewness) with intervals
  extras_theory.csv      noise-over-slope prediction for the mean-L rule with an interval (bootstrap over training
                         runs), and its difference from the observed width (confirmation-run bootstrap, independent)
  extras_slopes.json     slopes of the predicted width on T with intervals
  extras_median.csv      mean and median of window-mean L for training runs within 0.05 of b* (the skew behind
                         the lean toward "collapse"), with bootstrap intervals over those runs
"""
import json, os, sys, warnings
import numpy as np, pandas as pd
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import stage1 as S, boundary as B, robustness as R  # noqa: E402

OUT = R.OUT; NB = R.N_BOOT; SEED = 20261214
ci = R.ci


def curve_free(bstar):
    rows = []
    for T in B.TS:
        pred = pd.read_csv(os.path.join(OUT, f"confirm_pred_{T}.csv"))
        u = pred.theta.values - bstar; y = (u > 0).astype(int); dist = np.abs(u); n = len(u)
        idx = np.random.default_rng(SEED).integers(0, n, (NB, n))
        order = np.argsort(dist); boot_orders = S.rank_resample(order, idx)
        for rule in ("logistic", "meanL"):
            c = (pred[rule].values == y).astype(float); row = dict(T=T, rule=rule)
            for sidev, side, name in ((0, "safe", "false_alarm"), (1, "collapse", "false_safe")):
                o = order[y[order] == sidev]
                bs = np.array([R.dq_sorted(c[b[y[b] == sidev]], dist[b[y[b] == sidev]], 0.80) for b in boot_orders])
                eb = np.array([1 - c[i[y[i] == sidev]].mean() for i in idx])
                row.update({f"iso80_{side}": R.dq_sorted(c[o], dist[o], 0.80), f"iso80_{side}_lo": ci(bs)[0], f"iso80_{side}_hi": ci(bs)[1],
                            name: float(1 - c[y == sidev].mean()), f"{name}_lo": ci(eb)[0], f"{name}_hi": ci(eb)[1]})
            rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "extras_curvefree.csv"), index=False)


def training_bootstrap(bstar):
    tr = pd.read_csv(os.path.join(OUT, "runs_train.csv")); one = tr[tr["T"] == B.TS[0]].sort_values("run")
    theta = one.theta.values; u = theta - bstar; Lbar = one.Lbar.values
    coef = np.polyfit(theta, np.log(Lbar), 3)
    D = np.load(os.path.join(OUT, "longL_train.npy")).astype(float) - np.exp(np.polyval(coef, theta))[:, None]
    n = D.shape[1]
    Sk = np.stack([(D[:, :n - k] * D[:, k:]).sum(1) for k in range(B.KMAX + 1)], axis=1); cnt = n - np.arange(B.KMAX + 1)
    Lm = {T: tr[tr["T"] == T].sort_values("run").L_mean.values for T in B.TS}                  # window means
    bins = [np.where((u >= a) & (u < b + (b == B.BIN_EDGES[-1])))[0] for a, b in zip(B.BIN_EDGES[:-1], B.BIN_EDGES[1:])]
    mids = (B.BIN_EDGES[:-1] + B.BIN_EDGES[1:]) / 2
    kk = {T: np.arange(1, T) for T in B.TS}

    def tau_of(c):
        rho = c / c[0]; kpos = int(np.argmax(rho <= 0)) if (rho <= 0).any() else B.KMAX + 1
        return 0.5 + rho[1:kpos].sum()

    def stats_from(sel_bins, cf):
        """Per-bin mean, sd of a T-average, tau, noise/slope, and noise-check ratio and skewness, for given run indices."""
        mu = np.array([Lbar[m].mean() for m in sel_bins]); tau = np.zeros(len(sel_bins))
        sd = {T: np.zeros(len(sel_bins)) for T in B.TS}; ratio = {T: np.zeros(len(sel_bins)) for T in B.TS}; skew = {T: np.zeros(len(sel_bins)) for T in B.TS}
        for j, m in enumerate(sel_bins):
            c = Sk[m].sum(0) / (len(m) * cnt); tau[j] = tau_of(c)
            for T in B.TS:
                sd[T][j] = np.sqrt((c[0] + 2 * ((1 - kk[T] / T) * c[kk[T]]).sum()) / T)
                r = Lm[T][m] - np.exp(np.polyval(coef, theta[m])); s_ = r.std()
                ratio[T][j] = s_ / sd[T][j]; skew[T][j] = ((r - r.mean()) ** 3).mean() / s_ ** 3
        th = bstar + mids; slope = np.exp(np.polyval(cf, th)) * np.polyval(np.polyder(cf), th)
        return mu, sd, tau, {T: sd[T] / np.abs(slope) for T in B.TS}, ratio, skew

    conf = {T: pd.read_csv(os.path.join(OUT, f"confirm_pred_{T}.csv")) for T in B.TS}
    uc = conf[B.TS[0]].theta.values - bstar

    def predict(mu, sd):
        out = {}
        for T in B.TS:
            m_ = np.exp(np.polyval(np.polyfit(mids, np.log(mu), 3), uc)); s_ = np.exp(np.polyval(np.polyfit(mids, np.log(sd[T]), 3), uc))
            u0, w = B.fit_curve(uc, norm.cdf((B.L_CUT - m_) / s_)); out[T] = (float(u0[0]), float(w[0] * R.LN4))
        return out

    def slopes(d80, sel):
        x = np.log(sel) - np.mean(np.log(sel)); v = np.log([d80[t] for t in sel])
        return float((x * (v - v.mean())).sum() / (x ** 2).sum())

    mu0, sd0, tau0, st0, ratio0, skew0 = stats_from(bins, coef); p0 = predict(mu0, sd0)
    rng = np.random.default_rng(SEED + 1)
    bt = dict(tau=[], st={T: [] for T in B.TS}, ratio={T: [] for T in B.TS}, skew={T: [] for T in B.TS},
              d80={T: [] for T in B.TS}, bias={T: [] for T in B.TS}, sl_all=[], sl_50=[])
    ge50 = [t for t in B.TS if t >= B.T_ASYMPT]
    for _ in range(NB):
        sel = [rng.choice(m, len(m)) for m in bins]; allsel = np.concatenate(sel)
        cf = np.polyfit(theta[allsel], np.log(Lbar[allsel]), 3)
        mu, sd, tau, st, ratio, skew = stats_from(sel, cf); p = predict(mu, sd)
        bt["tau"].append(tau)
        for T in B.TS:
            bt["st"][T].append(st[T]); bt["ratio"][T].append(np.median(ratio[T])); bt["skew"][T].append(np.median(skew[T]))
            bt["bias"][T].append(p[T][0]); bt["d80"][T].append(p[T][1])
        bt["sl_all"].append(slopes({t: p[t][1] for t in B.TS}, B.TS)); bt["sl_50"].append(slopes({t: p[t][1] for t in B.TS}, ge50))
    tauB = np.array(bt["tau"])
    rows = []
    for j, mid in enumerate(mids):
        row = dict(u_mid=mid, n=len(bins[j]), tau=tau0[j], tau_lo=ci(tauB[:, j])[0], tau_hi=ci(tauB[:, j])[1])
        for T in B.TS:
            a = np.array(bt["st"][T])[:, j]; row.update({f"sigma_theta_T{T}": st0[T][j], f"sigma_theta_T{T}_lo": ci(a)[0], f"sigma_theta_T{T}_hi": ci(a)[1]})
        rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "extras_noise.csv"), index=False)
    pd.DataFrame([dict(T=T, ratio=float(np.median(ratio0[T])), ratio_lo=ci(bt["ratio"][T])[0], ratio_hi=ci(bt["ratio"][T])[1],
                       skew=float(np.median(skew0[T])), skew_lo=ci(bt["skew"][T])[0], skew_hi=ci(bt["skew"][T])[1]) for T in B.TS]
                 ).to_csv(os.path.join(OUT, "extras_noisecheck.csv"), index=False)
    # prediction against the observed width of the mean-L rule on the confirmation set (independent bootstraps)
    rows = []; rng2 = np.random.default_rng(SEED + 2)
    for T in B.TS:
        call = conf[T]["meanL"].values.astype(float); nq = len(uc)
        idx = rng2.integers(0, nq, (NB, nq)); W = np.zeros((NB, nq)); np.add.at(W, (np.arange(NB)[:, None], idx), 1.0)
        _, w = B.fit_curve(uc, call); _, wb = B.fit_curve(uc, call, W)
        obs, obs_b = float(w[0] * R.LN4), wb * R.LN4; pb = np.array(bt["d80"][T]); diff = pb - obs_b
        rows.append(dict(T=T, d80_pred=p0[T][1], d80_pred_lo=ci(pb)[0], d80_pred_hi=ci(pb)[1], d80_obs=obs, d80_obs_lo=ci(obs_b)[0], d80_obs_hi=ci(obs_b)[1],
                         diff=p0[T][1] - obs, diff_lo=ci(diff)[0], diff_hi=ci(diff)[1], exceeds=bool(ci(diff)[0] > 0 or ci(diff)[1] < 0),
                         bias_pred=p0[T][0], bias_pred_lo=ci(bt["bias"][T])[0], bias_pred_hi=ci(bt["bias"][T])[1]))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "extras_theory.csv"), index=False)
    d0 = {t: p0[t][1] for t in B.TS}
    json.dump({"predicted:all_T": dict(slope=slopes(d0, B.TS), ci=ci(bt["sl_all"])),
               f"predicted:T_ge_{B.T_ASYMPT}": dict(slope=slopes(d0, ge50), ci=ci(bt["sl_50"]))}, open(os.path.join(OUT, "extras_slopes.json"), "w"), indent=1)


def median_check(bstar, half=0.05):
    tr = pd.read_csv(os.path.join(OUT, "runs_train.csv")); rng = np.random.default_rng(SEED + 3); rows = []
    for T in B.TS:
        d = tr[tr["T"] == T]; x = d.L_mean.values[np.abs(d.theta.values - bstar) < half]
        idx = rng.integers(0, len(x), (NB, len(x))); xb = x[idx]
        rows.append(dict(T=T, n=len(x), mean=x.mean(), mean_lo=ci(xb.mean(1))[0], mean_hi=ci(xb.mean(1))[1],
                         median=float(np.median(x)), median_lo=ci(np.median(xb, axis=1))[0], median_hi=ci(np.median(xb, axis=1))[1],
                         below_cut=float((x < B.L_CUT).mean()), below_lo=ci((xb < B.L_CUT).mean(1))[0], below_hi=ci((xb < B.L_CUT).mean(1))[1]))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "extras_median.csv"), index=False)


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    bstar = json.load(open(os.path.join(OUT, "frozen.json")))["bstar"]
    curve_free(bstar); training_bootstrap(bstar); median_check(bstar)
    pd.set_option("display.width", 250)
    for f in ("extras_curvefree.csv", "extras_theory.csv", "extras_noisecheck.csv", "extras_median.csv"):
        print(pd.read_csv(os.path.join(OUT, f)).round(3).to_string(index=False))
    print(pd.read_csv(os.path.join(OUT, "extras_noise.csv"))[["u_mid", "tau", "tau_lo", "tau_hi", "sigma_theta_T100", "sigma_theta_T100_lo", "sigma_theta_T100_hi"]].round(3).to_string(index=False))
    print(open(os.path.join(OUT, "extras_slopes.json")).read())
