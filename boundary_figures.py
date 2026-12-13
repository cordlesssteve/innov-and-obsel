#!/usr/bin/env python3
"""Figures for boundary.py, drawn from the tables it writes.

    python3 boundary_figures.py cv      # out-of-fold tables (cv_*.csv)
    python3 boundary_figures.py test    # test tables (test_*.csv), after `boundary.py test`
    python3 boundary_figures.py confirm # confirmation set, after `robustness.py confirm`

Writes <tag>_fig_curves.png, <tag>_fig_resolution.png, fig_boundary.png and fig_robust.png into the output folder.
Run robustness.py first (and intervals.py for the bands on the prediction and on noise/slope).
"""
import argparse, json, os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import boundary as B          # noqa: E402
import stage1_figures as F    # noqa: E402  (style, colours, calibration figure)

T_SHOW = (5, 25, 100, 400)
LABEL = {"logistic": "logistic regression (course baseline)", "meanL": "window-mean $L<5$ (no fitting)",
         "boosting": "gradient boosting"}
COLOUR = {"logistic": F.BLUE, "meanL": F.ORANGE, "boosting": F.PURPLE}
MARK = {"logistic": "o", "meanL": "s", "boosting": "^"}


def letters(axes):
    for ax, letter in zip(axes, "ab"):
        ax.text(-0.2, 1.04, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")


def fig_curves(out, tag):
    """P(call collapse) against signed distance from the boundary: (a) course baseline, (b) mean-L rule with prediction."""
    bins = pd.read_csv(os.path.join(out, f"{tag}_bins.csv")); summ = pd.read_csv(os.path.join(out, f"{tag}_summary.csv"))
    stats = pd.read_csv(os.path.join(out, "longrun_stats.csv"))
    ts = [t for t in T_SHOW if t in set(summ["T"])]
    ramp_b = plt.cm.Blues(np.linspace(0.4, 0.95, len(ts))); ramp_o = plt.cm.Oranges(np.linspace(0.4, 0.9, len(ts)))
    u = np.linspace(-B.HALF, B.HALF, 200)
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.6), sharey=True)
    for ax, rule, ramp in ((axes[0], "logistic", ramp_b), (axes[1], "meanL", ramp_o)):
        for T, col in zip(ts, ramp):
            d = bins[(bins.rule == rule) & (bins["T"] == T)].sort_values("u_lo"); x = (d.u_lo + d.u_hi) / 2
            ax.errorbar(x, d.p_collapse, yerr=[d.p_collapse - d.p_lo, d.p_hi - d.p_collapse], fmt="o", color=col, ms=2.5, lw=0.8,
                        capsize=1.2, label=f"{T}")
            if rule == "logistic":
                s = summ[(summ.rule == rule) & (summ["T"] == T)].iloc[0]
                ax.plot(u, 1 / (1 + np.exp(-(u - s.midpoint) / (s.d95 / B.LN19))), color=col, lw=1.2)
            else:
                ax.plot(u, B.predict_meanL(stats, u, T), "--", color=col, lw=1.2)
        ax.axvline(0, color=F.GREY, lw=0.6, ls=":"); ax.axhline(0.5, color=F.GREY, lw=0.6, ls=":")
        ax.set_xlim(-B.HALF - 0.03, B.HALF + 0.03); ax.set_ylim(-0.03, 1.03)
        ax.legend(title="window $T$", loc="upper left", title_fontsize=8, handletextpad=0.2, borderaxespad=0.2)
    axes[0].set_ylabel("fraction called collapse side")
    axes[0].set_title("Logistic regression"); axes[1].set_title("Mean-$L$ rule")
    fig.supxlabel(r"distance from the boundary, $r_o/r - b^*$", fontsize=9, y=-0.06)
    axes[0].text(-0.2, 1.04, "a", transform=axes[0].transAxes, fontsize=10, fontweight="bold", va="bottom")
    axes[1].text(-0.08, 1.04, "b", transform=axes[1].transAxes, fontsize=10, fontweight="bold", va="bottom")
    fig.subplots_adjust(wspace=0.12)
    return fig


def fig_resolution(out, tag):
    """(a) d80 against window length; (b) correlation time of L against distance from the boundary (needs robustness.py)."""
    summ = pd.read_csv(os.path.join(out, f"robust_{tag}_summary.csv")); th = pd.read_csv(os.path.join(out, f"robust_{tag}_theory.csv"))
    noise = pd.read_csv(os.path.join(out, "robust_noise.csv"))
    ts = sorted(summ["T"].unique())
    fig, (a, b) = plt.subplots(1, 2, figsize=(5.5, 2.6))
    for k, off in (("boosting", 1.06), ("meanL", 0.94), ("logistic", 1.0)):
        d = summ[summ.rule == k].sort_values("T")
        a.errorbar(d["T"] * off, d.d80, yerr=[d.d80 - d.d80_lo, d.d80_hi - d.d80], color=COLOUR[k], marker=MARK[k], ms=3,
                   lw=1.8 if k == "logistic" else 1.1, capsize=1.5, label=LABEL[k], zorder=3 if k == "logistic" else 2)
    ex = os.path.join(out, "extras_theory.csv")
    if tag == "confirm" and os.path.exists(ex):          # interval of the prediction (bootstrap over training runs)
        e = pd.read_csv(ex); a.fill_between(e["T"], e.d80_pred_lo, e.d80_pred_hi, color=F.GREY, alpha=0.3, lw=0)
    a.plot(th["T"], th.d80_pred, "--", color=F.GREY, lw=1.2, label="mean-$L$ rule, predicted")
    g = th.d80_pred.iloc[-1] * 0.6 * (np.array(ts) / ts[-1]) ** -0.5
    a.plot(ts, g, ":", color=F.GREY, lw=1); a.annotate("slope $-1/2$", (ts[-2], g[-2]), xytext=(-4, -10), textcoords="offset points", fontsize=8, color=F.GREY, ha="right")
    a.set_yscale("log"); a.set_ylim(0.045, 0.6); F.t_axis(a, ts); yt = [0.05, 0.1, 0.2, 0.5]; a.set_yticks(yt); a.set_yticklabels([f"{y:g}" for y in yt]); a.minorticks_off()
    a.set_ylabel(r"$d_{80}$ (units of $r_o/r$)"); a.set_title("Width of the curve")
    b.fill_between(noise.u_mid, noise.tau_lo, noise.tau_hi, color=F.TEAL, alpha=0.25, lw=0)
    b.plot(noise.u_mid, noise.tau, "-o", color=F.TEAL, ms=3, lw=1.3)
    b.axvline(0, color=F.GREY, lw=0.6, ls=":")
    b.set_yscale("log"); b.set_ylim(5, 140); yt = [5, 10, 20, 50, 100]; b.set_yticks(yt); b.set_yticklabels([str(y) for y in yt]); b.minorticks_off()
    b.set_xlabel(r"distance from the boundary, $r_o/r - b^*$"); b.set_ylabel(r"correlation time of $L$ (time units)")
    b.set_title("Memory of the lattice length")
    fig.legend(*a.get_legend_handles_labels(), loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.04), columnspacing=1.5, handlelength=2.2)
    letters((a, b)); fig.subplots_adjust(wspace=0.4)
    return fig


def fig_robust(out):
    """(a) d80 against T with the boundary drawn at long-run mean L = 4, 5, 6; (b) boundary-free uncertainty in r_o/r."""
    cv = pd.read_csv(os.path.join(out, "robust_conventions.csv")); cv = cv[cv.rule == "logistic"]
    noise = pd.read_csv(os.path.join(out, "robust_noise.csv")); bstar = json.load(open(os.path.join(out, "frozen.json")))["bstar"]
    ts = sorted(cv["T"].unique())
    fig, (a, b) = plt.subplots(1, 2, figsize=(5.5, 2.6))
    for (cut, col, mk, off) in ((4.0, F.BROWN, "v", 0.94), (5.0, F.BLUE, "o", 1.0), (6.0, F.TEAL, "^", 1.06)):
        d = cv[cv.cut == cut].sort_values("T")
        a.errorbar(d["T"] * off, d.d80, yerr=[d.d80 - d.d80_lo, d.d80_hi - d.d80], color=col, marker=mk, ms=3, lw=1.3, capsize=1.5,
                   label=rf"$\bar L$ = {cut:g}  (boundary {d.boundary.iloc[0]:.2f})")
    a.set_yscale("log"); a.set_ylim(0.08, 1.4); F.t_axis(a, ts); yt = [0.1, 0.2, 0.5, 1.0]; a.set_yticks(yt); a.set_yticklabels([f"{y:g}" for y in yt]); a.minorticks_off()
    a.set_ylabel(r"$d_{80}$ (units of $r_o/r$)"); a.set_title("Where the boundary is drawn"); a.legend(loc="upper right", title="criterion", title_fontsize=8, borderaxespad=0.1)
    ramp = plt.cm.Greys(np.linspace(0.45, 0.9, 3))
    ex = os.path.join(out, "extras_noise.csv"); ext = pd.read_csv(ex) if os.path.exists(ex) else None
    for T, col in zip((25, 100, 400), ramp):
        if ext is not None:
            b.fill_between(bstar + ext.u_mid, ext[f"sigma_theta_T{T}_lo"], ext[f"sigma_theta_T{T}_hi"], color=col, alpha=0.25, lw=0)
        b.plot(bstar + noise.u_mid, noise[f"sigma_theta_T{T}"], "-o", color=col, ms=2.5, lw=1.2, label=f"{T}")
    b.set_ylim(0, None); b.set_xlabel(r"obsolescence ratio $r_o/r$"); b.set_ylabel(r"noise in $\bar L_T$ / slope (units of $r_o/r$)")
    b.set_title(r"Uncertainty in $r_o/r$, no boundary"); b.legend(title="window $T$", loc="upper left", title_fontsize=8, ncol=3, columnspacing=0.8, handlelength=1.2)
    letters((a, b)); fig.subplots_adjust(wspace=0.42)
    return fig


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("tag", choices=["cv", "test", "confirm"]); ap.add_argument("--out", default=os.path.join(HERE, "boundary_out"))
    a = ap.parse_args(); F.style()
    for name, f in ((f"{a.tag}_fig_curves", fig_curves(a.out, a.tag)), (f"{a.tag}_fig_resolution", fig_resolution(a.out, a.tag)),
                    ("fig_boundary", F.fig3(a.out)), ("fig_robust", fig_robust(a.out))):
        f.savefig(os.path.join(a.out, f"{name}.png")); plt.close(f); print("wrote", f"{name}.png")
