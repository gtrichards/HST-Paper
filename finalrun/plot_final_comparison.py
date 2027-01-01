"""What the redshift checking and the final fitting changed, object by object.

    PYTHONPATH=~/Work/git python plot_final_comparison.py [OUTDIR]

BEFORE is the measurements table and the 1450 A flux file as committed on
2026-11-08 (HST-Paper 339d2eb), read from git so that nothing has to be kept by
hand.  AFTER is the same two files in the working tree.  Objects are matched by
row_num.  Only objects measured (grade 2 or 3) at both dates are compared;
those measured at one date only are listed in the printed summary.

For each object the change in blueshift is split into two parts:
    redshift part = c (z_after - z_before) / (1 + z_before)
                    (raising the redshift by dv adds dv of blueshift)
    refit part    = (blueshift_after - blueshift_before) - redshift part
The equivalent width does not depend on the redshift to first order, so its
change is all refit.  The luminosity uses the formula of hst_sample.add_logL1450
without the Galactic extinction term, which is the same at both dates.

Writes, into OUTDIR (default Figures/compare_20261231 in the paper repository):
    compare1_civ_plane.png        blueshift vs EW, before and after
    compare2_blueshift_change.png change in blueshift against the redshift part
    compare3_ew_change.png        EW after vs before
    compare4_L1450_blueshift.png  blueshift vs L1450, before and after
    compare_table.csv             the numbers behind the figures
Existing files of those names are not overwritten: the script stops instead.
"""
import io
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from astropy.cosmology import FlatLambdaCDM
from richardsplot import richardsplot as rplot   # noqa: F401  (house style)

plt.rcParams['xtick.top'] = True
plt.rcParams['ytick.right'] = True

PAPER = "/Users/gtr/Work/git/HST-Paper"
BEFORE_COMMIT = "339d2eb"
C = 299792.458
COSMO = FlatLambdaCDM(H0=70, Om0=0.3)


def before(path):
    txt = subprocess.run(["git", "show", "%s:%s" % (BEFORE_COMMIT, path)], cwd=PAPER,
                         capture_output=True, text=True, check=True).stdout
    return pd.read_csv(io.StringIO(txt))


def logL(f1450, z):
    """log L_nu(1450 A) in erg/s/Hz from the observed f_lambda (erg/s/cm2/A)."""
    dl = COSMO.luminosity_distance(z).to("cm").value
    return np.log10(4 * np.pi * dl ** 2 * (1 + z) * f1450 * 1450.0 ** 2 / 2.99792458e18)


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(PAPER, "Figures", "compare_20261231")
    os.makedirs(out, exist_ok=True)
    names = ["compare1_civ_plane.png", "compare2_blueshift_change.png", "compare3_ew_change.png",
             "compare4_L1450_blueshift.png", "compare_table.csv"]
    clash = [n for n in names if os.path.exists(os.path.join(out, n))]
    if clash:
        raise SystemExit("not overwriting %s in %s; give another OUTDIR" % (clash, out))

    b = before("Data/CIV_measurements_v23.csv").merge(before("Data/HST_F1450_v23.csv"), on="row_num", how="left")
    a = pd.read_csv(os.path.join(PAPER, "Data", "CIV_measurements_v23.csv")).merge(
        pd.read_csv(os.path.join(PAPER, "Data", "HST_F1450_v23.csv")), on="row_num", how="left")
    mb, ma = b["CIVgood_manmask"].isin([2, 3]), a["CIVgood_manmask"].isin([2, 3])
    d = b[mb].merge(a[ma], on="row_num", suffixes=("_b", "_a"))
    only_b = sorted(set(b.loc[mb, "row_num"]) - set(a.loc[ma, "row_num"]))
    only_a = sorted(set(a.loc[ma, "row_num"]) - set(b.loc[mb, "row_num"]))
    d["dv_z"] = C * (d.z_a - d.z_b) / (1 + d.z_b)
    d["dblue"] = d.CIV_blue_a - d.CIV_blue_b
    d["dblue_refit"] = d.dblue - d.dv_z
    d["dlogEW"] = np.log10(d.CIV_EW_a / d.CIV_EW_b)
    d["logL_b"] = logL(d.F1450_b.values, d.z_b.values)
    d["logL_a"] = logL(d.F1450_a.values, d.z_a.values)
    d["dlogL"] = d.logL_a - d.logL_b
    g3 = (d.CIVgood_manmask_a == 3).values
    d[["row_num", "common_name_a", "z_b", "z_a", "dv_z", "CIV_blue_b", "CIV_blue_a", "dblue", "dblue_refit",
       "CIV_EW_b", "CIV_EW_a", "dlogEW", "logL_b", "logL_a", "dlogL", "CIVgood_manmask_b",
       "CIVgood_manmask_a"]].to_csv(os.path.join(out, "compare_table.csv"), index=False)

    def save(fig, name):
        fig.savefig(os.path.join(out, name), dpi=110, bbox_inches="tight")
        plt.close(fig)

    # 1. the C IV plane, before and after
    fig, ax = plt.subplots(1, 2, figsize=(17, 8), sharex=True, sharey=True)
    for k, (x, y, g, t) in enumerate([(d.CIV_blue_b, d.CIV_EW_b, d.CIVgood_manmask_b, "Before (8 November)"),
                                      (d.CIV_blue_a, d.CIV_EW_a, d.CIVgood_manmask_a, "After (final)")]):
        for grade, fc, lab in ((2, "none", "grade 2"), (3, "C0", "grade 3")):
            m = (g == grade).values
            ax[k].scatter(x[m], np.log10(y[m]), s=28, facecolors=fc, edgecolors="C0", label="%s (%d)" % (lab, m.sum()))
        ax[k].set_title(t)
        ax[k].set_xlabel("C IV blueshift (km s$^{-1}$)")
        ax[k].legend(loc="upper right")
    ax[0].set_ylabel("log C IV EW (Å)")
    fig.suptitle("%d objects measured at both dates" % len(d))
    save(fig, names[0])

    # 2. change in blueshift against the part expected from the redshift change
    fig, ax = plt.subplots(1, 2, figsize=(17, 8))
    ax[0].scatter(d.dv_z[~g3], d.dblue[~g3], s=28, facecolors="none", edgecolors="C0", label="grade 2")
    ax[0].scatter(d.dv_z[g3], d.dblue[g3], s=28, color="C0", label="grade 3")
    lim = [np.nanmin(d.dv_z) - 100, np.nanmax(d.dv_z) + 100]
    ax[0].plot(lim, lim, "k--", lw=1, label="redshift change alone")
    ax[0].set_xlabel("Redshift part of the change (km s$^{-1}$)")
    ax[0].set_ylabel("Change in C IV blueshift, after $-$ before (km s$^{-1}$)")
    ax[0].legend(loc="upper left")
    bins = np.arange(-1025, 1026, 50)
    ax[1].hist(np.clip(d.dv_z, -1000, 1000), bins=bins, histtype="step", lw=2, color="C1", label="redshift part")
    ax[1].hist(np.clip(d.dblue_refit, -1000, 1000), bins=bins, histtype="step", lw=2, color="C0", label="refit part")
    ax[1].set_yscale("log")
    ax[1].set_xlabel("Change in C IV blueshift (km s$^{-1}$; clipped at $\\pm$1000)")
    ax[1].set_ylabel("Number of objects")
    ax[1].legend(loc="upper right")
    save(fig, names[1])

    # 3. equivalent width
    fig, ax = plt.subplots(1, 1, figsize=(9, 9))
    ax.scatter(np.log10(d.CIV_EW_b[~g3]), np.log10(d.CIV_EW_a[~g3]), s=28, facecolors="none", edgecolors="C0", label="grade 2")
    ax.scatter(np.log10(d.CIV_EW_b[g3]), np.log10(d.CIV_EW_a[g3]), s=28, color="C0", label="grade 3")
    lim = [0.8, 2.8]
    ax.plot(lim, lim, "k--", lw=1)
    ax.set_xlabel("log C IV EW before (Å)")
    ax.set_ylabel("log C IV EW after (Å)")
    ax.legend(loc="upper left")
    save(fig, names[2])

    # 4. blueshift against luminosity, before and after
    fig, ax = plt.subplots(1, 2, figsize=(17, 8), sharex=True, sharey=True)
    for k, (x, y, g, t) in enumerate([(d.logL_b, d.CIV_blue_b, d.CIVgood_manmask_b, "Before (8 November)"),
                                      (d.logL_a, d.CIV_blue_a, d.CIVgood_manmask_a, "After (final)")]):
        for grade, fc, lab in ((2, "none", "grade 2"), (3, "C0", "grade 3")):
            m = (g == grade).values
            ax[k].scatter(x[m], y[m], s=28, facecolors=fc, edgecolors="C0", label=lab)
        ax[k].set_title(t)
        ax[k].set_xlabel("log $L_\\nu$(1450 Å) (erg s$^{-1}$ Hz$^{-1}$; no extinction correction)")
        ax[k].legend(loc="upper left")
    ax[0].set_ylabel("C IV blueshift (km s$^{-1}$)")
    save(fig, names[3])

    q = lambda v: tuple(np.nanpercentile(v, [16, 50, 84]))
    print("measured at both dates: %d;  before only: %d (rows %s);  after only: %d (rows %s)"
          % (len(d), len(only_b), only_b, len(only_a), only_a))
    print("redshift changed by more than 1 km/s: %d objects; |dv| > 100: %d; > 300: %d"
          % ((d.dv_z.abs() > 1).sum(), (d.dv_z.abs() > 100).sum(), (d.dv_z.abs() > 300).sum()))
    print("redshift part  (16/50/84%%): %+.0f / %+.0f / %+.0f km/s" % q(d.dv_z))
    print("refit part     (16/50/84%%): %+.0f / %+.0f / %+.0f km/s;  |refit| > 300: %d; > 1000: %d"
          % (q(d.dblue_refit) + ((d.dblue_refit.abs() > 300).sum(), (d.dblue_refit.abs() > 1000).sum())))
    print("total change   (16/50/84%%): %+.0f / %+.0f / %+.0f km/s" % q(d.dblue))
    print("log EW change  (16/50/84%%): %+.3f / %+.3f / %+.3f dex;  |change| > 0.1: %d" % (q(d.dlogEW) + ((d.dlogEW.abs() > 0.1).sum(),)))
    print("log L change   (16/50/84%%): %+.3f / %+.3f / %+.3f dex;  |change| > 0.1: %d" % (q(d.dlogL) + ((d.dlogL.abs() > 0.1).sum(),)))
    print("grade: 3->3 %d, 3->2 %d, 2->3 %d, 2->2 %d" % tuple(
        ((d.CIVgood_manmask_b == i) & (d.CIVgood_manmask_a == j)).sum() for i, j in ((3, 3), (3, 2), (2, 3), (2, 2))))
    print("figures and compare_table.csv -> %s" % out)


if __name__ == "__main__":
    main()
