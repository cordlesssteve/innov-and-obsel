#!/usr/bin/env python3
"""Figures for stage one, drawn from the tables that stage1.py writes.

    python3 stage1_figures.py cv      # from the cross-validated tables (cv_*.csv)
    python3 stage1_figures.py test    # from the test tables (test_*.csv), after `stage1.py test`

Writes fig1_error_vs_T, fig2_boundary_distance and fig3_boundary (PNG) into the output folder.
All figures are 5.5 in wide (NeurIPS text width); smallest type 7 pt.
"""
import argparse, json, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
G, R, RD, INN = 4.0, 0.395, 0.4, 0.9
C_MF = RD / R - 2.0
BLUE, TEAL, PURPLE, ORANGE, BROWN, GREY = "#1f4e9c", "#2a9d8f", "#8e6bbf", "#e08a1e", "#8c5a3c", "#6b6b6b"
# family -> (label, colour, line style, line width)
STYLE = {"base": ("course baseline (ridge / logistic)", BLUE, "-", 2.0),
         "rf": ("random forest", TEAL, "-", 1.2), "gb": ("gradient boosting", PURPLE, "-", 1.2),
         "eq4_cal": ("Eq. 4 inversion, calibrated", ORANGE, "-", 1.2), "eq4_raw": ("Eq. 4 inversion, raw", ORANGE, "--", 1.2),
         "eq2_cal": ("Eq. 2 estimator, calibrated", BROWN, "-", 1.2), "eq2_raw": ("Eq. 2 estimator, raw", BROWN, "--", 1.2)}
Q1_KEY = {"ridge": "base", "rf": "rf", "gb": "gb", "eq4_cal": "eq4_cal", "eq4_raw": "eq4_raw", "eq2_cal": "eq2_cal", "eq2_raw": "eq2_raw"}
Q2_KEY = {"logistic": "base", "rf": "rf", "gb": "gb", "eq4_cal>b*": "eq4_cal", "eq4_raw>b*": "eq4_raw",
          "eq2_cal>b*": "eq2_cal", "eq2_raw>b*": "eq2_raw"}


def style():
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False, "axes.titlelocation": "left", "savefig.dpi": 400, "savefig.bbox": "tight",
                         "xtick.direction": "out", "ytick.direction": "out"})


def t_axis(ax, ts):
    ax.set_xscale("log"); ax.set_xticks(ts); ax.set_xticklabels([str(t) for t in ts]); ax.minorticks_off()
    ax.set_xlabel("window length $T$ (time units)")


def fig1(out, tag):
    """(a) RMSE in theta against T; (b) balanced accuracy for the side of the boundary against T."""
    q1 = pd.read_csv(os.path.join(out, f"{tag}_q1.csv")); q2 = pd.read_csv(os.path.join(out, f"{tag}_q2.csv"))
    q1 = q1[q1["mode"] == "burn"]; q2 = q2[q2["mode"] == "burn"]
    ts = sorted(q1["T"].unique())
    fig, (a, b) = plt.subplots(1, 2, figsize=(5.5, 2.75))
    for model, fam in Q1_KEY.items():
        d = q1[q1.model == model].sort_values("T"); lab, col, ls, lw = STYLE[fam]
        a.fill_between(d["T"], d.rmse_lo, d.rmse_hi, color=col, alpha=0.18, lw=0)
        a.plot(d["T"], d.rmse, ls, color=col, lw=lw, marker="o", ms=2.5, label=lab, zorder=3 if fam == "base" else 2)
    base = q1[q1.model == "ridge"].sort_values("T")
    guide = base.rmse.iloc[0] * 0.8 * (np.array(ts) / ts[0]) ** -0.5
    a.plot(ts, guide, ":", color=GREY, lw=1)
    a.annotate("slope $-1/2$", (ts[len(ts) // 2], guide[len(ts) // 2]), xytext=(-2, -9), textcoords="offset points", fontsize=8, color=GREY, ha="right")
    a.set_yscale("log"); t_axis(a, ts)
    yt = [0.1, 0.2, 0.5, 1.0]; a.set_yticks(yt); a.set_yticklabels([f"{y:g}" for y in yt]); a.minorticks_off()
    a.set_ylabel(r"RMSE of estimated $r_o/r$"); a.set_title("Error in the ratio")
    for rule, fam in Q2_KEY.items():
        d = q2[q2.rule == rule].sort_values("T"); lab, col, ls, lw = STYLE[fam]
        b.fill_between(d["T"], d.ba_lo, d.ba_hi, color=col, alpha=0.18, lw=0)
        b.plot(d["T"], d.bal_acc, ls, color=col, lw=lw, marker="o", ms=2.5, zorder=3 if fam == "base" else 2)
    t_axis(b, ts); b.set_ylim(0.48, 1.005); b.set_ylabel("balanced accuracy"); b.set_title("Side of the boundary")
    fig.legend(*a.get_legend_handles_labels(), loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.06), columnspacing=1.5, handlelength=2.2)
    for ax, letter in ((a, "a"), (b, "b")):
        ax.text(-0.2, 1.04, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")
    fig.subplots_adjust(wspace=0.38)
    return fig


def fig2(out, tag, t_show=(5, 25, 100, 400)):
    """(a) accuracy of the baseline classifier against distance from the boundary; (b) d95 against T."""
    bd = pd.read_csv(os.path.join(out, f"{tag}_q2_by_distance.csv")); q2 = pd.read_csv(os.path.join(out, f"{tag}_q2.csv"))
    q3 = pd.read_csv(os.path.join(out, f"{tag}_q3.csv"))
    bd = bd[(bd["mode"] == "burn") & (bd.rule == "logistic")]; q2 = q2[q2["mode"] == "burn"]; q3 = q3[(q3["mode"] == "burn") & (q3.d_lo < 0)]
    ts = sorted(q2["T"].unique()); t_show = [t for t in t_show if t in ts]
    ramp = plt.cm.Blues(np.linspace(0.4, 0.95, len(t_show)))
    fig, (a, b) = plt.subplots(1, 2, figsize=(5.5, 2.6))
    for T, col in zip(t_show, ramp):
        d = bd[bd["T"] == T].sort_values("d_lo"); x = np.arange(len(d))
        a.errorbar(x, d.acc, yerr=[d.acc - d.acc_lo, d.acc_hi - d.acc], color=col, lw=1.3, marker="o", ms=3, capsize=1.5, label=f"{T}")
    d = bd[bd["T"] == t_show[0]].sort_values("d_lo")
    a.axhline(0.95, color=GREY, lw=0.8, ls=":"); a.annotate("95%", (-0.35, 0.95), xytext=(0, 2), textcoords="offset points", fontsize=8, color=GREY, ha="left")
    a.set_xticks(np.arange(len(d))); a.set_xticklabels([f"{lo:g}–{hi:g}" for lo, hi in zip(d.d_lo, d.d_hi)], rotation=40, ha="right")
    a.set_xlim(-0.4, len(d) - 0.6); a.set_ylim(min(0.4, bd.acc_lo.min() - 0.03), 1.02)
    a.legend(title="window $T$", loc="lower right", title_fontsize=8)
    a.set_xlabel(r"distance from the boundary, $|r_o/r - b^*|$"); a.set_ylabel("accuracy (course baseline)")
    a.set_title("Accuracy near the boundary")
    for rule, lab, col, mk in (("logistic", "logistic (course baseline)", BLUE, "o"), ("ridge>b*", "ridge estimate vs $b^*$", TEAL, "s")):
        d = q2[q2.rule == rule].sort_values("T")
        b.errorbar(d["T"], d.d95, yerr=[d.d95 - d.d95_lo, d.d95_hi - d.d95], color=col, lw=1.3, marker=mk, ms=3, capsize=1.5, label=lab)
    q3 = q3.sort_values("T")
    b.plot(q3["T"], q3.acc_pred, "x", color=GREY, ms=5, mew=1.2, label="predicted from ridge error")
    t_axis(b, ts); b.set_ylim(0, 1.45 * np.nanmax(q2[q2.rule.isin(["logistic", "ridge>b*"])].d95_hi)); b.set_ylabel(r"$d_{95}$ (units of $r_o/r$)"); b.set_title("Distance needed for 95%")
    b.legend(loc="upper right")
    for ax, letter in ((a, "a"), (b, "b")):
        ax.text(-0.2, 1.04, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")
    fig.subplots_adjust(wspace=0.38)
    return fig


def fig3(out):
    """Long-run mean lattice length against theta in the calibration set, with b* and the mean-field values."""
    cal = pd.read_csv(os.path.join(out, "runs_calib.csv")); b = json.load(open(os.path.join(out, "boundary.json")))
    one = cal[(cal["mode"] == "burn") & (cal["T"] == cal["T"].min())]
    th = np.linspace(one.theta.min(), one.theta.max(), 200)
    fit = np.exp(np.polyval(np.polyfit(one.theta, np.log(one.Lbar), 3), th))
    mf = G * INN / (R * th * (th + C_MF))
    bs, (lo, hi) = b["Lbar_5"]["est"], b["Lbar_5"]["ci"]; eq4 = b["mean_field"]["eq4_at_L5"]; eq6 = b["mean_field"]["eq6"]
    fig, ax = plt.subplots(figsize=(3.5, 2.7))
    ax.plot(one.theta, one.Lbar, ".", color="0.72", ms=2, zorder=1, rasterized=True)
    ax.plot(th, fit, color=BLUE, lw=1.8, zorder=3); ax.plot(th, mf, "--", color=ORANGE, lw=1.3, zorder=2)
    ax.axhline(5, color=GREY, lw=0.8, ls=":")
    ax.axvspan(lo, hi, color=BLUE, alpha=0.2, lw=0); ax.axvline(bs, color=BLUE, lw=0.8)
    ax.axvline(eq4, color=ORANGE, lw=0.8)
    ax.set_xlim(1.55, 2.95); ax.set_ylim(1.5, 22); ax.set_yscale("log"); yt = [2, 5, 10, 20]; ax.set_yticks(yt); ax.set_yticklabels([str(y) for y in yt]); ax.minorticks_off()
    ax.set_xlabel(r"obsolescence ratio $r_o/r$"); ax.set_ylabel(r"long-run mean lattice length $\bar{L}$")
    ax.annotate(f"$b^*$ = {bs:.2f}", (bs, 17), xytext=(4, 0), textcoords="offset points", color=BLUE, fontsize=8, va="center")
    ax.annotate(f"Eq. 4 at\n$L$ = 5: {eq4:.2f}", (eq4, 15), xytext=(-4, 0), textcoords="offset points", color=ORANGE, fontsize=8, ha="right", va="center")
    ax.annotate("simulated (cubic fit)", (2.5, 6.3), color=BLUE, fontsize=8)
    ax.annotate("Eq. 4 (mean field)", (1.97, 2.25), color=ORANGE, fontsize=8)
    ax.annotate(f"Eq. 6 cutoff: {eq6:.2f} (off scale →)", (0.03, 0.03), xycoords="axes fraction", fontsize=8, color=GREY)
    ax.set_title("Collapse boundary: simulated against mean field")
    return fig


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("tag", choices=["cv", "test"]); ap.add_argument("--out", default=os.path.join(HERE, "stage1_out"))
    a = ap.parse_args(); style()
    for name, f in (("fig1_error_vs_T", fig1(a.out, a.tag)), ("fig2_boundary_distance", fig2(a.out, a.tag)), ("fig3_boundary", fig3(a.out))):
        f.savefig(os.path.join(a.out, f"{a.tag}_{name}.png")); plt.close(f)
        print("wrote", f"{a.tag}_{name}.png")
