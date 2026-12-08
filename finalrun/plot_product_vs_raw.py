"""One figure per product flagged by audit_product_vs_raw.py.

    python plot_product_vs_raw.py                every EDGE_STEP product
    python plot_product_vs_raw.py --index 62 70  the products named

Top panel:    the plain average of the staged exposures (black) and the product
              (red), both against rest wavelength, the raw scaled by one number
              so the two agree in the median.  Under them, one bar per exposure
              row showing the rest range it covers.
Bottom panel: product / raw, normalised to a median of 1.  A smooth trend is
              the continuum morph and is expected; a jump where the set of
              exposure rows changes is what the audit flags.

The grey band is the C IV measurement window (1500-1600 A); the lighter band is
the range the co-add excludes when it estimates an exposure's continuum
(1460-1685 A).  Bins are --bin km/s wide (finer than the audit's 3000).

Reads the products and the staged exposures; writes NEW files in
pipeline_output/final/product_vs_raw_plots/, named by the size of the jump.
"""
import argparse
import csv
import os
import sys
import warnings

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
sys.path.insert(0, "/Users/gtr/Work/git/richardsplot")
import richardsplot  # noqa: house style -- serif, ticks in, minor ticks
import matplotlib.pyplot as plt

import audit_product_vs_raw as A

HERE = os.path.dirname(os.path.abspath(__file__))
FINAL = os.path.join(HERE, "pipeline_output", "final")
OUT = os.path.join(FINAL, "product_vs_raw_plots")
LEDGER = "/Users/gtr/Work/git/HST-Paper/Data/decisions.csv"


def tex(s):
    return str(s).replace("_", r"\_").replace("+", r"$+$").replace("-", r"$-$").replace("[", "{[}").replace("]", "{]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=int, nargs="*", default=None)
    ap.add_argument("--bin", type=float, default=1000.0)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    d = pd.read_csv(os.path.join(FINAL, "product_vs_raw.csv"))
    d["fl"] = d["flags"].fillna("").astype(str)
    sel = d[d["index"].isin(a.index)] if a.index else d[d.fl.str.contains("EDGE_STEP")]
    sel = sel.sort_values("edge_step", ascending=False).reset_index(drop=True)
    csv.field_size_limit(10 ** 9)
    mm = {int(r["folder"][:3]): r["manmask"] for r in csv.DictReader(open(LEDGER)) if r["folder"][:3].isdigit()}
    q = pd.read_csv(os.path.join(HERE, "pipeline_output", "work_queue.csv")).set_index("order")
    nov = {}
    p = os.path.join(FINAL, "name_overrides.csv")
    if os.path.exists(p):
        nov = {int(r["row_num"]): r["name"] for r in csv.DictReader(open(p))}
    args = argparse.Namespace(bin=a.bin, snr=5.0, edgesnr=15.0, step=1.25, errtol=3.0, side=4, level=1.15)
    for rank, s in sel.iterrows():
        _, b, why = A.audit(s.stem, int(s["index"]), args)
        if b is None or "ratio" not in b:
            print("skip %s: %s" % (s.stem, why)); continue
        u = b[(b.raw_snr > args.snr) & (b.raw_mean > 0) & (b.prod_mean > 0)]
        if len(u) < 4:
            print("skip %s: too few bins" % s.stem); continue
        k = np.median(u.prod_mean / u.raw_mean)
        name = nov.get(int(q.loc[s["index"], "row_num"]), q.loc[s["index"], "name_pub"])
        fig, (ax, ar) = plt.subplots(2, 1, figsize=(10, 6.6), sharex=True,
                                     gridspec_kw=dict(height_ratios=[2.2, 1], hspace=0.05))
        for axx in (ax, ar):
            axx.axvspan(1460, 1685, color="0.93", lw=0)
            axx.axvspan(1500, 1600, color="0.82", lw=0)
        ax.step(u.rest_mid, u.raw_mean * k, where="mid", color="k", lw=1.1, label="raw exposures, plain average (scaled)")
        ax.step(u.rest_mid, u.prod_mean, where="mid", color="firebrick", lw=1.1, label="product")
        ax.set_yscale("log")
        lo, hi = np.nanpercentile(np.r_[u.raw_mean * k, u.prod_mean], [1, 99.5])
        # exposure-row coverage bars, below the spectra
        rows = sorted({r for rr in b.rows for r in str(rr).split()}, key=int)
        y0 = lo / 1.6
        for n, r in enumerate(rows):
            has = b[[r in str(x).split() for x in b.rows]]
            y = y0 / (1.12 ** n)
            ax.plot([has.rest_mid.min(), has.rest_mid.max()], [y, y], color="steelblue", lw=1.6, solid_capstyle="butt")
        ax.set_ylim(y0 / (1.12 ** (len(rows) + 1)), hi * 1.5)
        ax.set_ylabel("flux (product units)")
        ax.legend(fontsize=8, frameon=False, loc="upper right")
        ax.text(0.01, 0.97, "blue bars: rest range of each exposure row (%d)" % len(rows), transform=ax.transAxes,
                fontsize=7.5, color="steelblue", va="top")
        ar.axhline(1.0, color="0.4", lw=0.8, ls="--")
        ar.step(u.rest_mid, u.ratio, where="mid", color="k", lw=1.1)
        if np.isfinite(s.edge_at):
            ar.axvline(s.edge_at, color="firebrick", lw=0.9, ls=":")
        ar.set_ylim(max(0.0, np.nanpercentile(u.ratio, 1) - 0.15), np.nanpercentile(u.ratio, 99) + 0.2)
        ar.set_ylabel("product / raw")
        ar.set_xlabel(r"rest wavelength (\AA)" if matplotlib.rcParams["text.usetex"] else "rest wavelength (A)")
        x0, x1 = max(u.rest_mid.min(), 1250), min(u.rest_mid.max(), 1900)
        if x1 - x0 > 100:
            ar.set_xlim(x0 - 10, x1 + 10)
        t = "index %03d  %s  %s  z = %.4f  manmask %s   jump x%.2f at %.0f A" % (
            s["index"], name, s.inst, s.z, mm.get(int(s["index"]), "?"), s.edge_step, s.edge_at)
        ax.set_title(tex(t) if matplotlib.rcParams["text.usetex"] else t, fontsize=10)
        f = os.path.join(OUT, "%02d_x%.2f_%03d_%s.png" % (rank + 1, s.edge_step, s["index"],
                                                          str(name).replace("/", "_").replace(" ", "_")))
        fig.savefig(f, dpi=140, bbox_inches="tight")
        plt.close(fig)
        print("wrote", os.path.basename(f), flush=True)


if __name__ == "__main__":
    main()
