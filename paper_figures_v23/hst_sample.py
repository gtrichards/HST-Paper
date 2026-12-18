"""
The adopted v23 HST sample, shared by the figure scripts in this folder.

load_adopted(data_dir) returns CIV_measurements_v23.csv restricted to the
adopted sample (CIVgood_manmask 2 or 3; 349 objects when this was written, in
November 2026 -- the count follows the table), with these columns added:

    logMBH, MBH_source_qual  -- from the old catalogue
                                HST_CIV_Sulentic2007_HSLA2018_finalprops_f2500AP.csv,
                                matched by position within 5 arcsec (NaN if the
                                object is not in the old catalogue)
    rm_classical, rm_other, rm_none -- RM-program membership from cat_flags
    mask_rm, mask_sr, mask_no_mbh -- Trevor's M_BH categories:
                                RM mass (qual < 2), scaling-relation mass
                                (qual >= 2), no mass

add_logL1450(hst, data_dir) adds F1450 (from Data/HST_F1450_v23.csv, made by
extract_f1450.py) and logLnu1450, NaN where the spectrum has no 1450 A flux.
This is the luminosity of Section 2.8 and the only place it is computed:
make_table1.py (Table 1), make_fig1_L1450.py (Figure 1), make_fig5a_6a.py and
make_fig5b_6b.py (Figures 5 and 6) all call it.

plot_hst and label_objects only draw; they compute nothing that is reported.
"""

import os
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
import astropy.units as u
from astropy.cosmology import FlatLambdaCDM

# Section 2.8's cosmology: flat Lambda-CDM, H0 = 70 km/s/Mpc, Omega_m = 0.3
# (astropy's default Tcmb0 = 0, i.e. no radiation term).
cosmo = FlatLambdaCDM(Om0=0.3, H0=70)
# REVIEW NOTE: c is rounded here (2.998e18 against 2.99792458e18 A/s) and so is
# the Mpc-to-cm factor in add_logL1450 (3.086e24 against 3.0857e24); together
# they change log L by less than 1e-4 dex.  The C IV velocities use the exact
# c (299792.458 km/s).
C_ANG = 2.998e18           # speed of light in Angstrom/s
DEREDDEN_L1450 = True   # correct log L1450 for Galactic extinction (False = undo)


def designation_to_coord(des):
    """'J000543.05-500654.5' -> SkyCoord.

    IAU designation (Jhhmmss.ss+ddmmss.s) split at the declination's sign; RA
    as h m s, Dec as d m s with the sign.  Used to cross-match by position.
    """
    s = des[1:]
    sign = "+" if "+" in s else "-"
    ra, dec = s.split(sign)
    ra = "%sh%sm%ss" % (ra[0:2], ra[2:4], ra[4:])
    dec = "%s%sd%sm%ss" % (sign, dec[0:2], dec[2:4], dec[4:])
    return SkyCoord(ra, dec)


def load_adopted(data_dir):
    """The adopted sample as a DataFrame (see the module docstring).

    data_dir: the repository's Data/ folder.  Reads CIV_measurements_v23.csv,
    keeps manmask 2 or 3, and adds the M_BH columns (by a 5-arcsec position
    match to the old catalogue) and the RM-program flags (from cat_flags).
    Used by every figure script in this folder; M_BH is not used in this paper's
    measurements.
    """
    hst = pd.read_csv(os.path.join(data_dir, "CIV_measurements_v23.csv"))
    hst = hst[hst["CIVgood_manmask"].isin([2, 3])].reset_index(drop=True)

    # M_BH from the old catalogue, matched by position
    old = pd.read_csv(os.path.join(
        data_dir, "HST_CIV_Sulentic2007_HSLA2018_finalprops_f2500AP.csv"))
    c_new = SkyCoord([designation_to_coord(d) for d in hst["designation"]])
    c_old = SkyCoord(old["_RA"].values * u.deg, old["_DE"].values * u.deg)
    idx, sep, _ = c_new.match_to_catalog_sky(c_old)
    in_old = sep < 5 * u.arcsec
    hst["logMBH"] = np.where(in_old, old["log M_BH"].values[idx], np.nan)
    hst["MBH_source_qual"] = np.where(in_old, old["MBH_source_qual"].values[idx], np.nan)

    # Trevor's three categories
    maskMBH = ~np.isnan(hst["logMBH"].values)
    hst["mask_rm"] = maskMBH & (hst["MBH_source_qual"].values < 2)
    hst["mask_sr"] = maskMBH & (hst["MBH_source_qual"].values >= 2)
    hst["mask_no_mbh"] = ~maskMBH
    print("  HST adopted: %d, in old catalogue %d, with M_BH %d (RM %d)"
          % (len(hst), in_old.sum(), maskMBH.sum(), hst["mask_rm"].sum()))

    # RM-program membership, from Table 1's catalogue bitmask (cat_flags), which
    # covers all objects -- unlike the M_BH columns above, which exist only for
    # objects in the old catalogue.  Bits: Kaspi+00 = 1, Barth+15 = 2,
    # Du+15 (SEAMBH) = 4, Bentz & Katz 15 = 8, Shen+16 (SDSS-RM) = 16.
    f = hst["cat_flags"].fillna(0).astype(int).values
    hst["rm_classical"] = (f & (1 | 2 | 8)) > 0
    hst["rm_other"] = ((f & (4 | 16)) > 0) & ~hst["rm_classical"].values
    hst["rm_none"] = ~hst["rm_classical"].values & ~hst["rm_other"].values
    print("  RM programs: classical %d, SDSS-RM/SEAMBH only %d, none %d"
          % (hst["rm_classical"].sum(), hst["rm_other"].sum(), hst["rm_none"].sum()))
    return hst


def add_logL1450(hst, data_dir):
    """log L_nu(1450 A) in erg/s/Hz, with Trevor's formula from make_fig1.py.

    hst: a DataFrame with row_num and z.  Merges F1450 (observed-frame f_lambda
    at rest 1450 A, erg/s/cm2/A, from extract_f1450.py) by row_num and computes

        L_nu(1450) = 4 pi D_L^2 (1+z) f_lambda lambda_r^2 / c,   lambda_r = 1450 A

    (Section 2.8).  Why lambda_r^2 (1+z): the flux was measured at
    lambda_obs = lambda_r (1+z), so the observed f_nu = f_lambda lambda_obs^2/c,
    and the rest-frame L_nu = 4 pi D_L^2 f_nu / (1+z) = 4 pi D_L^2 f_lambda
    lambda_r^2 (1+z) / c.  The code computes f_lambda lambda_r^2 / c first
    (fnu1450 below -- the rest-wavelength conversion, not the observed f_nu) and
    then multiplies by (1+z).

    Then, if DEREDDEN_L1450, adds the Galactic extinction correction (dex) from
    galactic_extinction.dlogL_1450 with E(B-V) from Data/EBV_SandF_v23.csv.
    Returns a new DataFrame with F1450, F1450_est, logLnu1450 and (if
    dereddened) ebv_sandf and dlogL_ext added.  Objects with no F1450 get NaN.
    """
    # F1450: observed-frame f_lambda at rest 1450 A, erg/s/cm2/A
    f1450 = pd.read_csv(os.path.join(data_dir, "HST_F1450_v23.csv"))
    hst = hst.merge(f1450, on="row_num", how="left")

    z = hst["z"].values
    # luminosity distance in cm (astropy returns Mpc)
    DLcm = cosmo.luminosity_distance(z).value * 3.086e24  # Mpc to cm

    # f_nu = f_lambda * lambda^2 / c, then L_nu = 4 pi D_L^2 f_nu (1+z)
    # f_lambda * lambda_r / (c / lambda_r) = f_lambda * lambda_r^2 / c, with
    # lambda_r = 1450 A and c in A/s: erg/s/cm2/A * A^2 / (A/s) = erg/s/cm2/Hz
    fnu1450 = hst["F1450"].values * 1450. / (C_ANG / 1450.)
    # log10 of 4 pi * f * D_L^2 * (1+z): erg/s/Hz
    hst["logLnu1450"] = (np.log10(4. * np.pi) + np.log10(fnu1450) +
                         2 * np.log10(DLcm) + np.log10(1. + z))

    # REVIEW NOTE: Section 2.8 does not describe this correction; see
    # galactic_extinction.py.
    # Galactic extinction (GTR, 2026-11-19): add 0.4 A_lambda at the observed
    # wavelength 1450(1+z) A, with E(B-V) from Schlafly & Finkbeiner (2011) and
    # the Fitzpatrick (1999) R_V = 3.1 curve -- see galactic_extinction.py.
    # The SDSS comparison luminosities (Wu & Shen 2022) are corrected for
    # Galactic extinction in their spectral fits (map and curve to be
    # confirmed; GNIRS-DQS not yet checked).  Set DEREDDEN_L1450 = False to undo.
    if DEREDDEN_L1450:
        from galactic_extinction import dlogL_1450
        ebv = pd.read_csv(os.path.join(data_dir, "EBV_SandF_v23.csv"))
        hst = hst.merge(ebv[["row_num", "ebv_sandf"]], on="row_num", how="left")
        assert hst["ebv_sandf"].notna().all(), "an object has no E(B-V)"
        hst["dlogL_ext"] = dlogL_1450(hst["ebv_sandf"].values, z)
        hst["logLnu1450"] = hst["logLnu1450"] + hst["dlogL_ext"]
    return hst


def plot_hst(ax, x, y, hst):
    """HST symbols, shared by Figures 1, 4, 5a and 6a.

    Colour = RM program: classical RM pink, SDSS-RM/SEAMBH orange, other green
    (circles for the RM groups, triangles for other).  Fill = C IV status:
    filled for Q = 3 (manmask 3), open for Q = 2 (measured with a reservation),
    matching Table 1's Q column.  hst is the table from load_adopted (rows
    aligned with x and y).  zorder: filled points by group (other at the
    bottom), then all the open points above every filled one, so the
    reservations are never hidden.
    """
    import palettable
    cs = palettable.colorbrewer.qualitative.Dark2_5.mpl_colors
    q2 = hst["CIVgood_manmask"].values == 2
    groups = [  # (mask, colour, marker, size, filled zorder, label)
        (hst["rm_classical"].values, cs[3], "o", 15, 3, "HST, classical RM"),
        (hst["rm_other"].values, cs[1], "o", 15, 4, "HST, SDSS-RM/SEAMBH"),
        (hst["rm_none"].values, cs[4], "^", 16.5, 2, "HST, other"),
    ]
    for g, col, mk, ms, zo, lab in groups:
        f, o = g & ~q2, g & q2
        ax.plot(x[f], y[f], marker=mk, markersize=ms, markerfacecolor=col,
                markeredgecolor="k", linestyle="", zorder=zo,
                label="%s (%d; %d open)" % (lab, g.sum(), o.sum()))
        ax.plot(x[o], y[o], marker=mk, markersize=0.9 * ms, markerfacecolor="w",
                markeredgecolor=col, mew=1.8, linestyle="", zorder=zo + 3,
                label="_nolegend_")
    # legend key for the open symbols
    ax.plot([], [], marker="o", markersize=12, markerfacecolor="w",
            markeredgecolor="0.3", mew=1.8, linestyle="",
            label="open: measured with a reservation (Q=2)")


#: Objects named in EVERY labeled figure, in addition to each figure's own list
#: (Table 1 row numbers): I Zw 1 (#22) and PDS 456 (#436), GTR 2026-11-03.
ALWAYS_LABEL = {22, 436}


def label_objects(ax, x, y, hst, figure, data_dir):
    """Name the objects listed for this figure in Data/labeled_objects_v23.csv.

    That list is every HST object inside a region GTR boxed by hand on the
    plain figure PNGs (2026-11-02/03); it is for reference while the figures
    are being designed, so the labels are simply put just above-right of each
    point, with no attempt to stop them overlapping.
    """
    lab = pd.read_csv(os.path.join(data_dir, "labeled_objects_v23.csv"))
    want = set(lab.loc[lab["figure"].astype(str) == figure, "row_num"]) | ALWAYS_LABEL
    m = hst["row_num"].isin(want).values
    for xi, yi, n in zip(x[m], y[m], hst["common_name"].values[m]):
        ax.annotate(n, (xi, yi), xytext=(4, 4), textcoords="offset points",
                    fontsize=9, zorder=6)
    print("  labelled %d objects (Fig %s)" % (m.sum(), figure))
