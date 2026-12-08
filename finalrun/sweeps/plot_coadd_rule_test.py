"""Figures for the co-add rule test: raw average, current product and a trial product.

    python sweeps/plot_coadd_rule_test.py --trial /tmp/claude-502/ruleA/L19 --label "rule + 1900 A" --index 175 70

Top:    plain average of the staged exposures (black, scaled), the current product
        (red) and the trial product (blue), scaled to agree with the raw average
        over 1400-1470 A rest so the line region can be compared directly.
Bottom: each product divided by the raw average (same scaling).  1 = the raw
        line-to-blue-continuum contrast is kept.
Blue bars: rest range of each exposure row.  Grey bands as in plot_product_vs_raw.py.
Reads only.  Writes new files in pipeline_output/final/coadd_rule_test/plots/.
Run from finalrun/.
"""
import argparse, os, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
sys.path.insert(0, "/Users/gtr/Work/git/richardsplot"); sys.path.insert(0, ".")
import richardsplot  # noqa: house style
import matplotlib.pyplot as plt
import audit_product_vs_raw as A

OUT = os.path.join(A.FINAL, "coadd_rule_test", "plots")


def tex(s):
    return str(s).replace("_", r"\_").replace("+", r"$+$").replace("-", r"$-$").replace("[", "{[}").replace("]", "{]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trial", required=True); ap.add_argument("--label", default="trial")
    ap.add_argument("--tag", default="trial"); ap.add_argument("--index", type=int, nargs="+", required=True)
    ap.add_argument("--bin", type=float, default=1000.0)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    idx = A.index_of(); stem_of = {v: k for k, v in idx.items() if os.path.exists(os.path.join(A.REBIN, k + ".fits"))}
    q = pd.read_csv(A.QUEUE).set_index("order")
    args = argparse.Namespace(bin=a.bin, snr=5.0, edgesnr=15.0, step=1.25, errtol=3.0, side=4, level=1.15)
    live = A.REBIN
    for i in a.index:
        stem = stem_of[i]
        _, bc, _ = A.audit(stem, i, args)
        A.REBIN = a.trial
        try: _, bt, _ = A.audit(stem, i, args)
        finally: A.REBIN = live
        m = bc.merge(bt[["bin", "prod_mean"]].rename(columns={"prod_mean": "trial_mean"}), on="bin")
        u = m[(m.raw_snr > args.snr) & (m.raw_mean > 0)]
        ref = u[(u.rest_mid > 1400) & (u.rest_mid < 1470)]
        if len(ref) < 2: ref = u
        kc = np.median(ref.prod_mean / ref.raw_mean); kt = np.median(ref.trial_mean / ref.raw_mean)
        fig, (ax, ar) = plt.subplots(2, 1, figsize=(10, 6.6), sharex=True, gridspec_kw=dict(height_ratios=[2.2, 1], hspace=0.05))
        for axx in (ax, ar):
            axx.axvspan(1460, 1685, color="0.93", lw=0); axx.axvspan(1500, 1600, color="0.82", lw=0)
        ax.step(u.rest_mid, u.raw_mean, where="mid", color="k", lw=1.2, label="raw exposures, plain average")
        ax.step(u.rest_mid, u.prod_mean / kc, where="mid", color="firebrick", lw=1.0, label="current product")
        ax.step(u.rest_mid, u.trial_mean / kt, where="mid", color="royalblue", lw=1.0, label=a.label)
        pos = np.r_[u.raw_mean, (u.prod_mean / kc)[u.prod_mean > 0], (u.trial_mean / kt)[u.trial_mean > 0]]
        lo, hi = np.nanpercentile(pos, [2, 99.5]); ax.set_yscale("log")
        rows = sorted({r for rr in m.rows for r in str(rr).split()}, key=int); y0 = lo / 1.6
        for n, r in enumerate(rows):
            has = m[[r in str(x).split() for x in m.rows]]; y = y0 / (1.10 ** n)
            ax.plot([has.rest_mid.min(), has.rest_mid.max()], [y, y], color="steelblue", lw=1.4, solid_capstyle="butt")
        ax.set_ylim(y0 / (1.10 ** (len(rows) + 1)), hi * 1.6); ax.set_ylabel(r"$f_\lambda$ (raw units)")
        ax.legend(fontsize=8, frameon=False, loc="upper right")
        ar.axhline(1, color="0.4", lw=0.8, ls="--")
        ar.step(u.rest_mid, u.prod_mean / kc / u.raw_mean, where="mid", color="firebrick", lw=1.0)
        ar.step(u.rest_mid, u.trial_mean / kt / u.raw_mean, where="mid", color="royalblue", lw=1.0)
        ar.set_ylim(0, 2.6); ar.set_ylabel("product / raw"); ar.set_xlabel(r"rest wavelength (\AA)")
        x0, x1 = max(u.rest_mid.min(), 1250), min(u.rest_mid.max(), 1900)
        if x1 - x0 > 100: ar.set_xlim(x0 - 10, x1 + 10)
        ax.set_title(tex("index %03d  %s  %s  z = %.4f" % (i, q.loc[i, "name_pub"], stem.rsplit("_", 1)[1], float(q.loc[i, "z"]))), fontsize=10)
        f = os.path.join(OUT, "%03d_%s_%s.png" % (i, str(q.loc[i, "name_pub"]).replace("/", "_").replace(" ", "_"), a.tag))
        fig.savefig(f, dpi=130, bbox_inches="tight"); plt.close(fig); print("wrote", f, flush=True)


if __name__ == "__main__":
    main()
