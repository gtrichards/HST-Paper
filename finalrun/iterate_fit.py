"""
Refit one spectrum under an explicit mask set, render the diagnostic figure, and
record the iteration.

This is the loop the manual-fix GUI runs interactively, made scriptable so a
mask can be proposed, applied, inspected, and revised with a written trail. Each
call writes the override used, the resulting numbers, and the figure into a
per-object iteration directory, so any measurement that ends up in the paper can
be traced back to the exact mask that produced it.

The fit goes through ICAManualFixProcessor.fit_with_overrides, the single
numerical path shared by the GUI and the batch runner, so a fit made here is
bit-for-bit what those would produce under the same override.

Masks are given as wavelength ranges (rest frame, Angstrom). Ranges from
mask_proposals.json can be pulled in wholesale with --from-proposals, optionally
including the C IV candidates it holds back, and further ranges added by hand
with --mask. Unmasking is supported the same way for the pipeline's own NAL/BAL
masks where they have overreached.

Each object's folder holds the figures themselves, with the JSON records in a
records/ subfolder, and the variant currently recommended is prefixed BEST_ so it
is identifiable without opening anything.

Where this sits in the chain (paper Sections 2.6-2.8):

  1. The co-added, rebinned product (rest-frame wavelength in Angstrom on the
     69.03 km/s grid; flux in the product's stored units, i.e. archive flux
     divided by the co-adder's "Continuum Normalisation"; Section 2.4) is read
     from the rebin tree chosen below.
  2. ICAManualFixProcessor.fit_with_overrides (ica/manual_fix.py, which calls
     ica/run_ica.py) applies the masks, morphs the spectrum to the reference
     continuum, fits the ICA components, and measures the C IV blueshift and
     EW from the reconstruction (Sections 2.6-2.7).
  3. This script adds its own checks and inputs: the C IV sub-continuum veto
     and the coverage guards (civ_subcontinuum), the monochromatic flux
     densities and their calibration (monochromatic; Section 2.8), a refusal to
     write a fit whose amplitude has collapsed, and model-vs-data diagnostics.
     It then writes one JSON record and one figure.
  4. adopt_iteration.py renames the adopted record BEST_.  The paper's numbers
     are read from those records: blueshift and EW by build_paper_table.py, the
     1450 A flux by paper_figures_v23/extract_f1450.py.

Replays: replay_fits.py calls this script with --base pointing at an adopted
record, so the same override is re-run on the current product and written as a
new iteration beside it; the adopted record is left untouched.

Nothing in this file changes the fit itself.  The numbers in a record's
"result" block come from step 2; everything else here either checks them or
records the inputs needed to turn them into a luminosity.
"""

import argparse
import csv
import json
import os
import re
import sys
import warnings
from datetime import datetime, timezone

# All warnings are silenced, including numpy's RuntimeWarnings for empty
# slices and division by zero; the code below tests np.isfinite explicitly
# wherever such a value could reach a recorded number.
warnings.filterwarnings("ignore")

import numpy as np

# The ica/ and rebinning/ packages are imported from the paper repository.
sys.path.insert(0, "/Users/gtr/Work/git/HST-Paper")

# Paths.  WORKDIR is a scratch tree of hand-built co-adds; a matching .fits
# there takes precedence over REBIN (see the choice of `path` in main()).
HERE = os.path.dirname(os.path.abspath(__file__))
OUTDIR = os.path.join(HERE, "pipeline_output")
WORKDIR = os.path.join(OUTDIR, "coadd_work")
from rebin_path import ITERDIR   # env HSTICA_ITERDIR overrides
PROPOSALS = os.path.join(OUTDIR, "mask_proposals.json")
from rebin_path import REBIN as _REBIN_DEFAULT
REBIN = _REBIN_DEFAULT


def parse_range(s):
    """Command-line "LO:HI" (rest-frame Angstrom) -> [LO, HI] as floats.

    Used as the argparse type of --mask, --unmask and --protect.
    Not called when the adopted fits are replayed (traced 2026-12-18 on three
    objects): a replay takes its masks from the record given with --base.
    """
    lo, hi = s.split(":")
    return [float(lo), float(hi)]




#: SDSS overlay for the diagnostic figure -- a consistency check only, never an
#: input to the fit.  Splicing SDSS into the co-add was tested and left off: it
#: changes the C IV measurement (index 286 moved eleven quanta on the low basis)
#: while adding only ~300 fittable pixels, because the ICA components stop at
#: 2999.9 A and the SDSS segment starts near 2800 A at these redshifts.
#:
#: What the overlay tests instead is the RECONSTRUCTION'S EXTRAPOLATION.  For
#: these objects the HST data and the SDSS spectrum do not overlap at all --
#: on index 286 the HST ends at 2325 A rest and SDSS begins at 2796 A -- but the
#: reconstruction runs to 2999.9 A, so it is predicting flux in a region where
#: SDSS has measured it.  That is the same extrapolation L2500 and the red
#: continuum anchor rest on when the HST data stop short, so the agreement is
#: worth seeing on every figure rather than inferred.
SDSS_LITE = os.path.join(HERE, "data_v23", "SDSS_spec", "lite")
SDSS_TABLE = os.path.join(HERE, "pipeline_output", "final", "sdss_spectra.csv")


def _sdss_file_for_stem(stem):
    """The SDSS spectrum belonging to this rebin stem, or None.

    Diagnostic figure only; does not affect any recorded number.  The stem is
    mapped to its work-queue index (chosen_visit_summary.csv, else
    work_queue.csv) and the index to an SDSS "lite" file (sdss_spectra.csv).
    Any failure returns None, so a missing SDSS file only drops the overlay.
    """
    try:
        import pandas as _pd
        cv = _pd.read_csv(os.path.join(HERE, "pipeline_output", "final",
                                       "chosen_visit_summary.csv"))
        hit = cv[cv["stem"].astype(str) == str(stem)]
        if len(hit):
            idx = int(hit.iloc[0]["index"])
        else:
            # chosen_visit_summary.csv is written by a batch run, so an object
            # added afterwards -- by a spectrum_overrides row, say -- is absent
            # from it and the SDSS overlay silently vanished.  Indices 365 and
            # 382 both reached GTR without their Mg II panel for this reason,
            # while check_oiii found the same spectra because it keys on the
            # index directly.  The work queue maps stems to indices for every
            # object, so fall back to it rather than give up.
            idx = None
            with open(os.path.join(HERE, "pipeline_output",
                                   "work_queue.csv"), newline="") as _f:
                for _r in csv.DictReader(_f):
                    if str(stem) in str(_r.get("stems", "")).split(";"):
                        idx = int(_r["order"])
                        break
            if idx is None:
                return None
        sd = _pd.read_csv(SDSS_TABLE)
        row = sd[sd["index"].astype("Int64") == idx]
        if not len(row):
            return None
        fn = str(row.iloc[0].get("fn_sdss") or "").strip()
        path = os.path.join(SDSS_LITE, fn)
        return path if fn and os.path.exists(path) else None
    except Exception:
        return None


def overlay_sdss(ax, stem, z, wave_ica, flux_ica):
    """Draw the SDSS spectrum rescaled onto the reconstruction. Returns a label.

    Diagnostic figure only; does not affect any recorded number (the label is
    printed on the figure, not stored in the record).  `wave_ica`, `flux_ica`
    are the reconstruction (rest-frame Angstrom, fit units); the SDSS flux is
    moved to the rest frame with this fit's z and scaled by one factor, the
    ratio of medians over the wavelengths both cover.  The returned label gives
    that factor, the range compared and the rms of the fractional difference
    after smoothing.
    """
    path = _sdss_file_for_stem(stem)
    if path is None:
        return None
    try:
        from astropy.io import fits as _f
        with _f.open(path) as h:
            d = h[1].data
            lam = 10.0 ** np.asarray(d["loglam"], float)
            fl = np.asarray(d["flux"], float)
            iv = np.asarray(d["ivar"], float)
    except Exception:
        return None
    # SDSS "loglam" is log10 of the vacuum wavelength in Angstrom, observed frame.
    rest = lam / (1.0 + float(z))
    # ivar > 0 is SDSS's own flag for a usable pixel.
    ok = np.isfinite(fl) & (iv > 0)
    if ok.sum() < 50:
        return None
    rest, fl = rest[ok], fl[ok]
    wi = np.asarray(wave_ica, float)
    fi = np.asarray(flux_ica, float)
    #: Scale on the overlap with the RECONSTRUCTION, not with the HST data --
    #: at these redshifts there is usually no HST/SDSS overlap at all.
    lo = max(rest.min(), np.nanmin(wi))
    hi = min(rest.max(), np.nanmax(wi))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi - lo < 20.0:
        return None
    ms = (rest >= lo) & (rest <= hi)
    mi = (wi >= lo) & (wi <= hi) & np.isfinite(fi)
    if ms.sum() < 20 or mi.sum() < 20:
        return None
    #: One multiplicative factor, from the medians.  Shape is then free to agree
    #: or not, which is the point; the factor itself is reported so a gross
    #: calibration mismatch is visible as well as a shape mismatch.
    num = np.nanmedian(np.interp(rest[ms], wi[mi], fi[mi]))
    den = np.nanmedian(fl[ms])
    if not np.isfinite(num) or not np.isfinite(den) or den == 0:
        return None
    k = num / den
    #: Smooth for legibility only; the residual below uses the smoothed curve
    #: too, so it measures shape agreement rather than SDSS pixel noise.
    # Boxcar width in pixels: odd, at least 3, growing with the length of the
    # spectrum (about one pixel in 450).
    n = max(3, int(round(len(rest) / 900.0)) * 2 + 1)
    sm = np.convolve(fl * k, np.ones(n) / n, mode="same") if n > 1 else fl * k
    ax.plot(rest, sm, color="#2166ac", lw=0.8, alpha=0.8, zorder=3)
    #: The panel is scaled to the HST data, which on these objects stops well
    #: short of where SDSS begins -- so without this the overlay is drawn off
    #: the right-hand edge and the check is invisible.  Extend only as far as
    #: the compared region, not to the end of the SDSS spectrum, which runs to
    #: 7000 A and would squash the UV into nothing.
    x0, x1 = ax.get_xlim()
    if hi > x1:
        ax.set_xlim(x0, hi + 0.02 * (hi - x0))
    resid = (np.interp(rest[ms], wi[mi], fi[mi]) - sm[ms]) / np.abs(num)
    return ("SDSS x %.3g over %.0f-%.0f A: rms %.0f%%"
            % (k, lo, hi, 100.0 * np.nanstd(resid)))


def civ_continuum(wave_r, flux_r,
                  cont_region=((1445.0, 1465.0), (1700.0, 1705.0)),
                  ew_region=(1500.0, 1600.0)):
    """The continuum under C IV, exactly as the measurement defines it: the
    power law through the 1445-1465 / 1700-1705 A medians (run_ica.civ_continuum,
    Rankine+20 sec 6.1; paper Section 2.7).  Until 2026-11-17 this was a
    straight line, recomputed here to avoid an indexing bug in the pipeline's
    copy that has since been fixed; it now calls the pipeline's routine, so the
    veto and the measurement use one continuum.

    wave_r, flux_r: the reconstruction, rest-frame Angstrom and fit units.
    Returns (ew, cont): `ew` a boolean array selecting the pixels in
    `ew_region`, `cont` the continuum at every pixel of `wave_r`.  Returns
    (None, None) if either continuum window holds fewer than two pixels of the
    reconstruction (run_ica.civ_continuum itself needs only one).
    """
    from ica.run_ica import civ_continuum as _cc
    c1 = (wave_r >= cont_region[0][0]) & (wave_r <= cont_region[0][1])
    c2 = (wave_r >= cont_region[1][0]) & (wave_r <= cont_region[1][1])
    if c1.sum() < 2 or c2.sum() < 2:
        return None, None
    ew = (wave_r >= ew_region[0]) & (wave_r <= ew_region[1])
    return ew, _cc(wave_r, flux_r, cont_region)


def civ_subcontinuum(res):
    """Pixels where the reconstruction sits below its continuum inside C IV.

    Any such pixel is a veto: it is negative equivalent width for an emission
    line, which is unphysical, and signals the fit has gone wrong. The reported
    CIV_EW will not show it -- the pipeline clamps each pixel's contribution at
    zero -- but the blueshift is the half-flux point of that clamped cumulative
    sum, so clamped pixels distort it.

    `res` is the dict returned by fit_with_overrides.  The test runs on the
    RECONSTRUCTION (wave_ica, flux_ica) against its own continuum, over the
    EW window 1500-1600 A.  Two coverage guards follow, on the DATA (wave_arb,
    flux_arb, mask_arb): unmasked finite pixels in 1500-1600 A, and within
    15 A of 1549.48 A.

    Returns a dict, stored in the record as "civ_subcontinuum":
      n_px        reconstruction pixels below the continuum in 1500-1600 A
      worst_frac  most negative (model - continuum)/continuum among them
      ranges      those pixels joined into [lo, hi] runs (rest Angstrom)
      ok          True only if no pixel is below, the EW is positive and both
                  guards pass; None if the continuum windows are not covered
      n_civ_px, civ_span, n_civ_core_px: the coverage counts
      no_line / no_civ_data / no_civ_at_line: set True for the failure found
    This function only records the verdict; the decision to adopt or reject a
    fit is made in review (adopt_iteration.py) and in run_batch.py's BEST_ rule.
    """
    wave_r, flux_r = np.asarray(res["wave_ica"]), np.asarray(res["flux_ica"])
    ew, cont = civ_continuum(wave_r, flux_r)
    if ew is None:
        return dict(n_px=0, worst_frac=0.0, ranges=[], ok=None)
    below = ew & (flux_r < cont)
    idx = np.flatnonzero(below)
    # Join adjacent flagged pixels into ranges: a new range starts wherever the
    # gap from the previous flagged pixel is 0.5 A or more (one pixel at C IV
    # is about 0.36 A).
    ranges = []
    for i in idx:
        if ranges and wave_r[i] - ranges[-1][1] < 0.5:
            ranges[-1][1] = float(wave_r[i])
        else:
            ranges.append([float(wave_r[i]), float(wave_r[i])])
    worst = float(np.min((flux_r[below] - cont[below]) / cont[below])) if idx.size else 0.0
    out = dict(n_px=int(idx.size), worst_frac=round(worst, 4),
               ranges=[[round(a, 2), round(b, 2)] for a, b in ranges], ok=bool(idx.size == 0))
    # A zero EW is not a clean fit, it is no measurement: get_CIV_parameters
    # returns 0 (and a sentinel blueshift of 9574.1) when the continuum windows
    # at 1445-1465 / 1700-1705 hold no data or the line is absent. Treat it as
    # a failure of its own kind so the BEST_ rule cannot pick it.
    if res.get("civ_ew", 1.0) <= 0:
        out["ok"] = False
        out["no_line"] = True

    # A measurement needs data in the window it is measured from. The veto above
    # cannot enforce that: with no observed pixels inside 1500-1600 A there is
    # nothing for the reconstruction to sit below, so it reports a clean pass on
    # a blueshift extrapolated entirely from the rest of the spectrum. Mrk 352's
    # COS spectrum ends at 1447.8 A and still returned -1255.7 km/s and EW 293.3;
    # ICA_Results_Rebin_master.csv carries 27 such rows, spanning -5165 to +5398
    # km/s, sitting in the tails of the distribution. Coverage is what disqualifies
    # these, so coverage is checked here rather than left to the reader.
    w_o = np.asarray(res.get("wave_arb", []), float)
    f_o = np.asarray(res.get("flux_arb", []), float)
    m_o = np.asarray(res.get("mask_arb", []))
    if w_o.size and w_o.size == f_o.size == m_o.size:
        usable = (w_o >= 1500) & (w_o <= 1600) & (m_o == 0) & np.isfinite(f_o)
        out["n_civ_px"] = int(usable.sum())
        if usable.any():
            out["civ_span"] = [round(float(w_o[usable].min()), 1),
                               round(float(w_o[usable].max()), 1)]
        else:
            out["civ_span"] = None
            out["ok"] = False
            out["no_civ_data"] = True
        # Pixels in the window are not the same as pixels AT the line, and the
        # check above cannot tell the difference.  Index 298 (QSO J1536+0441)
        # has 83 usable pixels inside 1500-1600 A, every one of them in a single
        # stretch at 1500.1-1528.7 A on the blue shoulder, and NONE within 15 A
        # of 1549.48: nothing from 1528.7 A to 1600 A survives.  It satisfied the
        # guard, passed the sub-continuum veto -- which can only fail where the
        # line has observed pixels to fail against -- and reported blueshifts of
        # -286.1 to -909.1 km/s across its component variants, nine quanta of
        # spread from a line shape set by the ICA components and anchored on
        # continuum 20-50 A blueward of it.  That is the Mrk 352 pattern this
        # guard was written for, reaching the same wrong end by a different
        # route.  Six objects are in this state; the five already judged are all
        # at manmask 0, so requiring coverage at the line costs no adopted fit.
        core = (np.abs(w_o - 1549.48) <= 15.0) & (m_o == 0) & np.isfinite(f_o)
        out["n_civ_core_px"] = int(core.sum())
        if usable.any() and not core.any():
            out["ok"] = False
            out["no_civ_at_line"] = True
    return out


#: The two continuum anchors are Rankine's own, as used by the sub-continuum veto
#: (cont_region below): 1445-1465 A and 1700-1705 A.  Rankine defines no window at
#: 2500 A, so 2490-2510 is ours, matched to the width of the 1450 anchor; that
#: choice is the paper's to state.
#: Each entry is (wavelength used in the luminosity, window lo, window hi), rest
#: frame, Angstrom.  Only L1450 is used in the paper (Section 2.8).
#: REVIEW NOTE: for the 1700 entry the window is 1700-1705 A but the wavelength
#: put into lambda*L_lambda is 1700.0, not the window's median (~1702.5); the
#: difference is 0.0006 dex.  L1700 is not used in the paper.
LUM_WINDOWS = ((1450.0, 1445.0, 1465.0),
               (1700.0, 1700.0, 1705.0),
               (2500.0, 2490.0, 2510.0))


#: A mask range that reaches into the 1445-1465 A window does not announce
#: itself anywhere: the fit succeeds, the veto passes, and only the luminosity
#: is wrong.  Index 457 is the case that found it -- GTR's block began at
#: 1459.24 and so cut 5.8 A out of the window, leaving the anchor 41 pixels
#: instead of 58 and log L1450 0.325 DEX LOW (45.605 against 45.930).  Moving
#: that one edge to 1465.0 also tightened the component spread from 748 to 612
#: km/s and pulled the scale from 1.17 to 1.10.
#:
#: A sweep of all 59 adopted rows whose masks touch the window put the rest in
#: proportion: the median |dlogL| from clipping them clear is 0.0012 dex and the
#: maximum 0.040, with none above 0.05.  The failure is NOT gradual -- below
#: about 2 A of overlap the anchor keeps enough pixels that its median is
#: unmoved, and 457's 5.8 A is the only case in the pass that mattered.  Hence a
#: threshold rather than a blanket warning: 2.0 A, the point the sweep shows the
#: damage starts.
ANCHOR_WINDOW = (1445.0, 1465.0)
ANCHOR_OVERLAP_WARN = 2.0


def anchor_overlap(mask_ranges, window=ANCHOR_WINDOW):
    """(total Angstroms of `mask_ranges` inside `window`, the offending ranges).

    Used only for the warning printed at the end of main(); it changes no fit
    and no recorded number.  Overlapping mask ranges are counted once each, so
    the total can exceed the true masked width if ranges overlap one another.
    """
    lo0, hi0 = window
    tot, which = 0.0, []
    for lo, hi in mask_ranges or ():
        a, b = max(float(lo), lo0), min(float(hi), hi0)
        if b > a:
            tot += b - a
            which.append([round(float(lo), 2), round(float(hi), 2)])
    return tot, which


def monochromatic(res, z, spec_path=None, windows=LUM_WINDOWS):
    """Monochromatic luminosities from the ICA reconstruction.

    Taken from the reconstruction rather than the data: the reconstruction is
    fitted only to unmasked pixels, so BAL troughs and absorption lines are
    excluded from it and it interpolates across them -- which is what makes this
    an unabsorbed continuum luminosity.

    Each wavelength is flagged as measured or extrapolated according to whether
    the object's own unmasked data reach it.  Extrapolated values are set by the
    shape of the ICA components rather than by this object, so any systematic
    error in that shape enters the luminosity and hence the luminosity dependence
    the paper is about; they should be identifiable and droppable.

    Flat LambdaCDM, H0 = 70 km/s/Mpc, Omega_m = 0.3.

    Inputs: `res` from fit_with_overrides; `z` the fit's redshift; `spec_path`
    the co-added product, read for its "Continuum Normalisation" column.

    Output, stored in the record as "monochromatic", one entry per window
    ("1450", "1700", "2500"):
      f_lambda         median of the reconstruction over the window, in the
                       product's stored flux units: the fit-unit median times
                       product_over_fit (below)
      f_lambda_fit     the same median in FIT units, as the reconstruction is
                       returned
      product_over_fit median over the window of (product flux) / (flux as
                       fitted), on the pixels the two share.  The fit
                       normalises the spectrum and multiplies it by a morph
                       coefficient (run_ica.main_ICA), so the reconstruction
                       is in fit units, while Continuum Normalisation converts
                       PRODUCT units to erg/s/cm2/A.  For most objects the two
                       units agree to 0.02 dex; where they do not, the
                       luminosity was too high by the difference until
                       2026-12-31 (up to 0.31 dex at z > 0.5; checked against
                       the archive flux on indices 464, 408, 154, with 233 as
                       an unaffected control)
      continuum_scale  median of the product's Continuum Normalisation over the
                       window, erg/s/cm2/A: what the archive flux was divided by
      f_lambda_cgs     f_lambda * continuum_scale: OBSERVED-frame f_lambda in
                       erg/s/cm2/A at observed wavelength w0*(1+z) -- this is
                       what paper_figures_v23/extract_f1450.py takes for L1450
      logL             log10 of lambda*L_lambda (= nu*L_nu) in erg/s at rest
                       wavelength w0.  NOT the paper's quantity: the paper
                       quotes L_nu (erg/s/Hz), computed outside this file
                       (extract_f1450.py, hst_sample.py) from f_lambda_cgs
      measured / covered  more than 3 unmasked finite DATA pixels in the window
      calibrated       a continuum scale was found in the window
      nearest_cont_wave, nearest_cont  the calibrated point nearest w0
    plus "_calibration": the luminosity distance and the continuum scale at the
    two ends of the calibrated range, so a luminosity outside the data can be
    extrapolated later without refitting.

    Note that f_lambda_cgs is a product of two medians over the window, not the
    median of the product; the paper's wording ("the median of the
    reconstruction ... multiplied by the stored continuum") describes this.
    Until 2026-12-31 this function took flux_ica as returned, in fit units, and
    multiplied it by the product's continuum scale; product_over_fit now puts
    the reconstruction in product units first.
    """
    out = {}
    # wi, fi: the reconstruction; wa, fa, ma: the data as fitted, and its mask
    # (non-zero = masked).  All rest-frame Angstrom.
    wi, fi = np.asarray(res["wave_ica"], float), np.asarray(res["flux_ica"], float)
    wa, ma = np.asarray(res["wave_arb"], float), np.asarray(res["mask_arb"])
    fa = np.asarray(res["flux_arb"], float)
    # The product's flux is the archive flux divided by a smooth continuum, so
    # the absolute scale comes from the "Continuum Normalisation" column the
    # co-adder records beside it (in erg/s/cm2/A, on the same rest-frame
    # wavelength grid).  Without it there is no luminosity, only a shape.  Any
    # failure to read it leaves cw = cc = None and every logL NaN.
    cw = cc = cf = None
    if spec_path and os.path.exists(spec_path):
        try:
            from astropy.io import fits as _f
            with _f.open(spec_path) as _h:
                _t = _h[1].data
                if "Continuum Normalisation" in getattr(_t, "names", []):
                    cw = np.asarray(_t["Rest-frame Wavelength"], float)
                    cc = np.asarray(_t["Continuum Normalisation"], float)
                    cf = np.asarray(_t["Coadded Flux (Arbitrary Units)"], float)
        except Exception:
            cw = cc = cf = None
    try:
        from astropy.cosmology import FlatLambdaCDM
        import astropy.units as u
        # Luminosity distance in cm.  astropy's default Tcmb0 = 0 (no radiation
        # term), which is the usual convention for this cosmology.
        dl_cm = FlatLambdaCDM(H0=70, Om0=0.3).luminosity_distance(z).to(u.cm).value
    except Exception:
        dl_cm = np.nan
    # Everything needed to compute a luminosity later, without refitting: the
    # distance, and the continuum scale at the edges of the calibrated range.
    if cw is not None and cc is not None:
        g = np.isfinite(cw) & np.isfinite(cc) & (cc != 0)
        if g.any():
            out["_calibration"] = dict(
                dl_cm=(float(dl_cm) if np.isfinite(dl_cm) else np.nan), z=float(z),
                cont_wave_min=float(np.nanmin(cw[g])), cont_wave_max=float(np.nanmax(cw[g])),
                cont_at_min=float(cc[g][np.argmin(cw[g])]),
                cont_at_max=float(cc[g][np.argmax(cw[g])]),
                cosmology="FlatLambdaCDM H0=70 Om0=0.3")
    for w0, lo, hi in windows:
        # k is the record key ("1450", ...).  `band` selects reconstruction
        # pixels in the window; with none, the entry is all NaN/False.
        k = "%d" % int(round(w0))
        g = np.isfinite(wi) & np.isfinite(fi)
        band = g & (wi >= lo) & (wi <= hi)
        if not band.any():
            out[k] = dict(f_lambda=np.nan, logL=np.nan, measured=False, covered=False,
                          calibrated=False, window=[lo, hi])
            continue
        f0 = float(np.nanmedian(fi[band]))
        # "measured" means the object's own unmasked data reach the window
        # (more than 3 pixels); otherwise f0 is the reconstruction extrapolated.
        near = (wa >= lo) & (wa <= hi) & (ma == 0) & np.isfinite(fa)
        covered = bool(near.sum() > 3)
        scale = np.nan
        near_w = near_c = np.nan
        if cw is not None:
            # The continuum scale needs more than 3 finite pixels of the
            # Continuum Normalisation column inside the window.
            m = (cw >= lo) & (cw <= hi) & np.isfinite(cc)
            if m.sum() > 3:
                scale = float(np.nanmedian(cc[m]))
            # The nearest calibrated point, whether or not the window itself is
            # covered.  NGC 4593's continuum stops at 1694 A and the 1700-1705
            # window misses it by six Angstroms -- a luminosity that could be
            # recovered by a local extrapolation, if GTR later decides the fit
            # out there is sound enough to use.
            g = np.isfinite(cw) & np.isfinite(cc) & (cc != 0)
            if g.any():
                j = int(np.argmin(np.abs(cw[g] - w0)))
                near_w = float(cw[g][j]); near_c = float(cc[g][j])
        # Why the scale is needed.  coadd.rebin divides every exposure by its
        # own continuum before combining, so the rebinned products -- and
        # therefore the reconstruction fitted to them -- carry no absolute flux
        # scale: NGC 3783's f_lambda(1450) is 3.0 in fit units where the archive
        # says 1.6e-13 erg/s/cm2/A.  (Before the co-adder recorded its
        # normalisation, multiplying the fit units by 4 pi D_L^2 gave log L =
        # 56.9 for a Seyfert that should be near 44.)  The scale is now the
        # recorded Continuum Normalisation, taken above as `scale`.
        # Where the data do not reach the window there is no continuum to scale
        # by (scale is NaN), so f_real and logL are NaN -- but the shape value
        # f0 and the nearest calibrated point are still recorded, because GTR
        # may decide an extrapolated L1700 or L2500 is good enough for an
        # object like NGC 4593 whose fit looks sound out there.
        # FIT UNITS -> PRODUCT UNITS (2026-12-31).  f0 is in fit units; `scale`
        # converts product units.  The ratio of the two is measured on the data
        # themselves: product flux over flux-as-fitted, pixel by pixel, in this
        # window.  Masked pixels are used too -- the ratio is a property of the
        # scaling, not of the fit, and flux_arb keeps the real flux there.
        units = np.nan
        if cw is not None and cf is not None:
            pf = np.interp(wa, cw, np.where(np.isfinite(cf), cf, np.nan), left=np.nan, right=np.nan)
            kk = (wa >= lo) & (wa <= hi) & np.isfinite(fa) & np.isfinite(pf) & (fa > 0) & (pf > 0)
            if kk.sum() > 3:
                units = float(np.nanmedian(pf[kk] / fa[kk]))
        f_real = f0 * units * scale if (np.isfinite(scale) and np.isfinite(units)) else np.nan
        # (1+z) IS REQUIRED HERE and was missing until 2026-10-30.
        # rebinning/coadd.py:526 writes the table as
        #     Table([final_wave/(1+z), final_flux, ...])
        # -- only the WAVELENGTH is divided.  The flux column and the
        # Continuum Normalisation that rescales it to erg/s/cm2/A are written
        # untouched, so f_real is OBSERVED-frame flux density sitting on a
        # rest-frame wavelength axis, not rest-frame flux density.  For an
        # observed f_lambda,
        #     nu_rest L_nu(rest) = 4 pi D_L^2 lambda_obs f_lambda(obs)
        #                        = 4 pi D_L^2 lambda_rest (1+z) f_lambda(obs)
        # Without the factor every monochromatic luminosity was low by
        # log10(1+z): a median of 0.116 dex over the adopted sample and 0.347
        # dex at the highest redshift, and monotonic in z, so it tilted the
        # L-z relation rather than merely offsetting it.  Found by GTR asking
        # why Figure 1 disagreed with the ledger; the figure was right.
        # lam_l is lambda*L_lambda = nu*L_nu at rest wavelength w0, in erg/s
        # (cm^2 * erg/s/cm2/A * A).  See the docstring: the paper's L_nu is
        # computed elsewhere from f_lambda_cgs.
        lam_l = (4.0 * np.pi * dl_cm ** 2 * f_real * w0 * (1.0 + z)
                 if (np.isfinite(dl_cm) and np.isfinite(f_real)) else np.nan)
        out[k] = dict(f_lambda=(f0 * units if np.isfinite(units) else np.nan), f_lambda_fit=f0,
                      product_over_fit=(units if np.isfinite(units) else np.nan), f_lambda_cgs=f_real,
                      logL=(float(np.log10(lam_l)) if (np.isfinite(lam_l) and lam_l > 0)
                            else np.nan),
                      measured=covered, covered=covered,
                      calibrated=bool(np.isfinite(scale)),
                      continuum_scale=(float(scale) if np.isfinite(scale) else np.nan),
                      nearest_cont_wave=near_w, nearest_cont=near_c,
                      window=[lo, hi])
    return out


def main():
    """Parse the override, fit, check, plot, and write one iteration record.

    Order: (1) build the mask set from --from-store, --base/--replot,
    --from-proposals and --mask/--unmask, then apply --max-width, --grow-* and
    --protect; (2) choose the spectrum tree; (3) fit via fit_with_overrides;
    (4) choose the iteration number and tag; (5) draw the diagnostic figure,
    computing the sub-continuum veto and the monochromatic block on the way;
    (6) residual and redshift diagnostics; (7) assemble the record, refuse it
    if the amplitude has collapsed, write it; (8) print a summary.
    Returns 0; exits non-zero (writing nothing) on an amplitude collapse.
    """
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("name", help="spectrum stem, e.g. 'NGC 3516_COMBINED'")
    ap.add_argument("--label", default=None, help="short tag for this iteration")
    ap.add_argument("--from-proposals", action="store_true",
                    help="start from mask_proposals.json ranges for this name")
    ap.add_argument("--include-civ", action="store_true",
                    help="also apply the C IV candidates held back in the proposals")
    ap.add_argument("--mask", action="append", default=[], type=parse_range,
                    metavar="LO:HI", help="additional mask range (repeatable)")
    ap.add_argument("--unmask", action="append", default=[], type=parse_range,
                    metavar="LO:HI", help="range to unmask (repeatable)")
    ap.add_argument("--comps", default=None, choices=[None, "low", "mod", "high"],
                    help="force a component set")
    ap.add_argument("--base", default=None,
                    help="iteration JSON to start from instead of proposals")
    ap.add_argument("--from-store", default=None, metavar="STEM",
                    help="seed from the user's curated override for STEM in "
                         "ica/manual_fix_overrides.json (all five fields, pixels included)")
    ap.add_argument("--replot", default=None, metavar="RECORD.json",
                    help="re-render an existing iteration in place from its "
                         "recorded override; adds no new iteration")
    ap.add_argument("--grow-extra", type=int, default=0, metavar="PIXELS",
                    help="widen every mask range by this many 69 km/s pixels on "
                         "each side (the user judged a 2-pixel grow too small)")
    ap.add_argument("--grow-red", type=int, default=0, metavar="PIXELS",
                    help="additionally widen every mask range redward by this many pixels")
    ap.add_argument("--protect", action="append", default=[], type=parse_range,
                    metavar="LO:HI", help="remove any mask range overlapping this "
                         "window, e.g. to keep masks off the C III] anchor")
    ap.add_argument("--max-width", type=float, default=None, metavar="ANGSTROM",
                    help="drop proposal ranges wider than this; real absorption is "
                         "narrow, a broad deficit is the model being wrong")
    args = ap.parse_args()

    # --- (1) the override -------------------------------------------------------
    # The five fields that fully determine a fit besides the spectrum itself:
    #   mask_ranges / unmask_ranges  [[lo, hi], ...] rest-frame Angstrom
    #   mask_pixels / unmask_pixels  single pixels, given by rest wavelength
    #                                (fit_with_overrides takes the nearest pixel)
    #   comps                        forced component set: "low", "mod",
    #                                "high", or None for automatic choice
    # Sources are combined in this order; --base ranges come first, then any
    # added on the command line.  An explicit --comps beats every stored one.
    mask_ranges, unmask_ranges, comps = [], [], args.comps
    mask_pixels, unmask_pixels = [], []
    if args.from_store:
        # The user's curated masks are the best available prior for an object
        # they have already worked; start there rather than from a blank slate.
        # Ranges and pixels are rest-frame wavelengths, and the combined spectrum
        # shares the lattice of its constituents, so they carry straight across.
        # The GUI writes IUE overrides to a separate store (open_fitter_iue.sh
        # points --overrides at iue/iue_overrides.json) so IUE work cannot land
        # in the 474-object HST pass.  Honour the same choice here.
        _store_path = os.environ.get(
            "HSTICA_OVERRIDES", "/Users/gtr/Work/git/HST-Paper/ica/manual_fix_overrides.json")
        store = json.load(open(_store_path))
        e = store.get(args.from_store)
        if e is None:
            sys.exit("no curated override for %r" % args.from_store)
        mask_ranges += [list(r) for r in e.get("mask_ranges", [])]
        unmask_ranges += [list(r) for r in e.get("unmask_ranges", [])]
        mask_pixels += [float(x) for x in e.get("mask_pixels", [])]
        unmask_pixels += [float(x) for x in e.get("unmask_pixels", [])]
        comps = comps or e.get("forced_components") or None
        print("   seeded from curated override for %s: %d ranges, %d pixels, %d unmask ranges, %d unmask pixels"
              % (args.from_store, len(mask_ranges), len(mask_pixels), len(unmask_ranges), len(unmask_pixels)))
    if args.replot:
        # Re-running the identical override is deterministic through the shared
        # fit path, so this reproduces the fit exactly and only the figure and
        # the derived diagnostics change.
        args.base = args.replot
    if args.base:
        b = json.load(open(args.base))["override"]
        mask_ranges = list(b.get("mask_ranges", [])) + mask_ranges
        unmask_ranges = list(b.get("unmask_ranges", [])) + unmask_ranges
        mask_pixels = list(b.get("mask_pixels", [])) + mask_pixels
        unmask_pixels = list(b.get("unmask_pixels", [])) + unmask_pixels
        comps = comps or b.get("comps_use")
    if args.from_proposals and os.path.exists(PROPOSALS):
        p = json.load(open(PROPOSALS)).get(args.name, {})
        mask_ranges += [list(r) for r in p.get("mask_ranges", [])]
        if args.include_civ:
            mask_ranges += [list(r) for r in p.get("_civ_candidates", [])]
    if args.max_width is not None:
        dropped = [r for r in mask_ranges if r[1] - r[0] > args.max_width]
        mask_ranges = [r for r in mask_ranges if r[1] - r[0] <= args.max_width]
        if dropped:
            print("   dropped %d proposal ranges wider than %.1f A: %s"
                  % (len(dropped), args.max_width,
                     ", ".join("%.0f-%.0f" % (a, b) for a, b in dropped)))
    mask_ranges += args.mask
    unmask_ranges += args.unmask

    # One rebinned pixel is 1e-4 in log10(lambda), i.e. ln(10)*1e-4 in
    # ln(lambda); times c that is 69.03 km/s.  Growing a range by n pixels
    # multiplies its ends by exp(-/+ n*STEP).
    STEP = np.log(10) / 10000.0          # one rebinned pixel, 69.03 km/s
    if args.grow_extra or args.grow_red:
        g_lo = np.exp(-STEP * args.grow_extra)
        g_hi = np.exp(STEP * (args.grow_extra + args.grow_red))
        mask_ranges = [[lo * g_lo, hi * g_hi] for lo, hi in mask_ranges]
    for plo, phi in args.protect:
        before = len(mask_ranges)
        mask_ranges = [r for r in mask_ranges if r[1] < plo or r[0] > phi]
        print("   protected %.0f-%.0f A: removed %d mask ranges" % (plo, phi, before - len(mask_ranges)))

    # --- (2) which spectrum ------------------------------------------------------
    path = WORKDIR if os.path.exists(os.path.join(WORKDIR, args.name + ".fits")) else REBIN
    # SAY WHICH SPECTRA THESE ARE.  Three trees can win here -- WORKDIR silently
    # if a matching .fits happens to sit in it, otherwise HSTICA_REBIN, otherwise
    # the v23 default -- and until 2026-11-15 the script named none of them.
    # rebin_path.describe() had existed for exactly this purpose since the module
    # was written and was called by nothing.  On that day four iterations of
    # Mrk 1502 (index 70) were written against the all-epochs v23 tree while the
    # adopted product is the hand-restricted epochs 3+4 co-add: S/N 33.2 against
    # 15.0, blueshift +1643.7 against +542.4.  Nothing on screen or in the record
    # said so.  GTR: "But the iterative fitter doesn't show the same spectrum as
    # the plots!"  open_fitter.sh pins the tree for the GUI; this is the other
    # half, for the script.
    import rebin_path as _rp
    if path == WORKDIR:
        print("rebin directory: %s   (coadd_work override -- a matching .fits "
              "is present there)" % WORKDIR)
    else:
        print(_rp.describe())

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from ica.manual_fix import ICAManualFixProcessor

    # --- (3) the fit -------------------------------------------------------------
    # res holds: z; wave_arb, flux_arb, errs_arb, mask_arb (the data as fitted:
    # rest-frame Angstrom, normalised and morphed flux, mask non-zero where
    # masked); wave_ica, flux_ica (the reconstruction on the component grid);
    # civ_blue (km/s, positive = blueshift), civ_ew (rest Angstrom); f2500.
    # The paper's luminosity is L1450 from the "monochromatic" block below, not
    # f2500.
    proc = ICAManualFixProcessor(rebin_path=path, master_mode=True)
    res = proc.fit_with_overrides(args.name, mask_ranges=mask_ranges,
                                  mask_pixels=mask_pixels, unmask_ranges=unmask_ranges,
                                  unmask_pixels=unmask_pixels, comps_use=comps)

    # --- (4) where the record goes, and its iteration number ---------------------
    from object_paths import folder_for
    d = os.path.join(ITERDIR, folder_for(args.name))
    os.makedirs(d, exist_ok=True)
    rec = os.path.join(d, "records")
    if args.replot:
        prev = json.load(open(args.replot))
        tag = os.path.basename(args.replot)[:-len(".json")]
        n = prev.get("iteration", 0)
    else:
        # Number from the HIGHEST existing iteration, not from the count: a
        # folder with a gap in it -- which happens whenever duplicate variants
        # are pruned -- otherwise reuses a number that is already taken, and two
        # files called iter05_* is a real hazard when GTR selects a fit by name.
        _n = 0
        if os.path.isdir(rec):
            for f in os.listdir(rec):
                m = re.match(r"^(?:BEST_|REJECT_ALL_)?iter(\d+)", f)
                if m and f.endswith(".json"):
                    _n = max(_n, int(m.group(1)))
        n = _n + 1
        tag = "iter%02d%s" % (n, ("_" + args.label) if args.label else "")

    # --- (5) the figure (diagnostic only) -----------------------------------------
    # The plotting below changes no recorded number, but two record entries are
    # computed in the course of it: `sub` (civ_subcontinuum) and `mono`
    # (monochromatic).
    proc.create_diagnostic_plot(
        res["wave_arb"], res["flux_arb"], res["errs_arb"], res["mask_arb"],
        res["wave_ica"], res["flux_ica"], args.name, res["spec_name"],
        res["civ_blue"], res["civ_ew"], show=False, save=False)

    sub = civ_subcontinuum(res)

    # Break the plotted data line across wavelength gaps. A combined spectrum can
    # have a large hole -- Mrk 1044 has 3103 A of nothing between its UV and
    # optical halves -- and matplotlib joins the two sides with a straight line
    # that reads as data. Inserting NaN at the gap breaks the line and touches
    # nothing else; trimming the spectrum instead would tidy the plot but move
    # f2500, since the far side anchors the continuum fit behind the morphing.
    def _break_gaps(ax, gap=20.0):
        """Insert a NaN point wherever a plotted line's x jumps by more than
        `gap` Angstrom.  Diagnostic figure only; does not affect any recorded
        number."""
        for ln in ax.get_lines():
            x, y = ln.get_xdata(), ln.get_ydata()
            if len(x) < 3 or not np.all(np.diff(x) >= 0):
                continue
            big = np.flatnonzero(np.diff(x) > gap)
            if big.size == 0:
                continue
            xi, yi = np.asarray(x, float).copy(), np.asarray(y, float).copy()
            xi = np.insert(xi, big + 1, (xi[big] + xi[big + 1]) / 2.0)
            yi = np.insert(yi, big + 1, np.nan)
            ln.set_data(xi, yi)


    # The shared plot sets the C IV panel's upper limit from the 99th percentile
    # of flux above 1400 A, which clips a sharp narrow peak off the top -- on
    # NGC 4395 the peak was not visible at all. Rescale to what is actually in
    # the window, and mark any sub-continuum stretch in red.
    fig = plt.gcf()
    for _ax in fig.axes:
        _break_gaps(_ax)
    wa, fa = np.asarray(res["wave_arb"]), np.asarray(res["flux_arb"])
    wi, fi = np.asarray(res["wave_ica"]), np.asarray(res["flux_ica"])
    ma = np.asarray(res["mask_arb"])
    win_a = (wa >= 1500) & (wa <= 1600) & np.isfinite(fa) & (ma == 0)
    win_i = (wi >= 1500) & (wi <= 1600) & np.isfinite(fi)
    if win_a.any() and win_i.any():
        top = max(np.nanmax(fa[win_a]), np.nanmax(fi[win_i]))
        bot = min(np.nanmin(fa[win_a]), np.nanmin(fi[win_i]), 0.0)
        # SHOW THE MASKED PIXELS TOO.  The limits above come from the unmasked
        # pixels only, so a masked pixel lying below them was drawn cut off at
        # the bottom edge of the panel and read as "flux = 0" (GTR on NGC 1566,
        # 2026-12-08: "If they aren't zero, then the scale should be adjusted so
        # that it doesn't appear that way").  Extend the lower limit to the
        # lowest pixel of any kind in the window -- but by no more than a
        # quarter of the panel, so one wild masked value cannot flatten the
        # line -- mark anything still off the bottom with a triangle, and draw
        # the zero level.
        win_all = (wa >= 1500) & (wa <= 1600) & np.isfinite(fa)
        bot = max(min(bot, np.nanmin(fa[win_all])), bot - 0.25 * (top - bot))
        pad = 0.06 * (top - bot)
        for ax in fig.axes:
            lo, hi = ax.get_xlim()
            if abs(lo - 1500) < 1 and abs(hi - 1600) < 1 and "Flux" in (ax.get_ylabel() or ""):
                ax.set_ylim(bot - pad, top + pad)
                ax.axhline(0.0, color="0.45", lw=0.7, ls=":", zorder=1)
                _off = win_all & (fa < bot - pad)
                if _off.any():
                    ax.plot(wa[_off], np.full(int(_off.sum()), bot - 0.6 * pad), "v", ms=4, color="0.3", zorder=6)
                for a, b in sub["ranges"]:
                    ax.axvspan(a, b, color="red", alpha=0.25, lw=0, zorder=0)
                if sub["n_px"]:
                    ax.text(0.01, 0.97,
                            "%d sub-continuum px (worst %.1f%%) -- REJECT"
                            % (sub["n_px"], 100 * sub["worst_frac"]),
                            transform=ax.transAxes, va="top", ha="left",
                            fontsize=11, color="red", weight="bold")
    # Figures sit at the top of the object's folder and the JSON records go
    # underneath in records/. The user browses these folders by flipping through
    # images, so the images are what the folder should show.
    # Mark the luminosity wavelengths on the full-range panel, so the value can be
    # checked against absorption at the point it is taken from, and print both in
    # a corner.  Green where the object's own data reach the wavelength, red where
    # the reconstruction is being extrapolated there.
    # The monochromatic block is computed here, from the same product file the
    # fit read, and stored in the record below.
    mono = monochromatic(res, res["z"], spec_path=os.path.join(path, args.name + ".fits"))
    full_ax = None
    for ax in fig.axes:
        lo, hi = ax.get_xlim()
        if (hi - lo) > 400 and "Flux" in (ax.get_ylabel() or ""):
            if full_ax is None or (hi - lo) > (full_ax.get_xlim()[1] - full_ax.get_xlim()[0]):
                full_ax = ax
    if full_ax is not None:
        lines = []
        for w0, _lo, _hi in LUM_WINDOWS:
            m = mono.get("%d" % int(w0))
            if not m:
                continue
            col = "#1a9850" if m["measured"] else "#d73027"
            lo, hi = full_ax.get_xlim()
            if lo <= w0 <= hi:
                full_ax.axvline(w0, color=col, lw=0.9, ls=":", alpha=0.75, zorder=5)
                # Mark the FLUX LEVEL that is actually used, not only where it is
                # taken from: a horizontal bar across the window at the value the
                # luminosity is computed from, so it can be compared against the
                # data there.  If a BAL or any uncorrected absorption depresses
                # the spectrum in the window, the bar sits above the data and the
                # discrepancy is visible rather than buried in a number.
                if np.isfinite(m["f_lambda"]):
                    # A point, not a bar.  A bar drawn wide enough to see would be
                    # nine times the width of Rankine's 1700-1705 window and would
                    # assert a measurement over a range that was never used -- on
                    # a figure whose purpose is checking absorption, that is the
                    # worst place to be imprecise.  The window is in the corner text.
                    full_ax.plot([w0], [m["f_lambda"]], marker="D", ms=6.5, color=col,
                                 mec="white", mew=0.9, zorder=8)
                full_ax.text(w0, full_ax.get_ylim()[1], " %d" % int(w0), color=col,
                             fontsize=8, va="top", ha="left", zorder=6)
            if np.isfinite(m["logL"]):
                lines.append("log L%d = %.2f  [%.0f-%.0f A]  %s"
                             % (int(w0), m["logL"], _lo, _hi,
                                "measured" if m["measured"] else "extrapolated"))
            elif np.isfinite(m["f_lambda"]):
                lines.append("f%d = %.3g (fit units, no continuum recorded)" % (int(w0), m["f_lambda"]))
            else:
                lines.append("log L%d --  (outside the reconstruction)" % int(w0))
        # Upper right, below the "Input Bad Pixels" legend: at the bottom of the
        # panel the box sat over Mg II 2800, which is one of the lines the fit is
        # judged by.
        _sd = overlay_sdss(full_ax, args.name, res["z"], res["wave_ica"], res["flux_ica"])
        if _sd:
            lines.append(_sd)
        full_ax.text(0.995, 0.86, "\n".join(lines), transform=full_ax.transAxes,
                     ha="right", va="top", fontsize=8,
                     bbox=dict(fc="white", ec="0.7", alpha=0.85, pad=2.5))

    os.makedirs(os.path.join(d, "records"), exist_ok=True)
    png = os.path.join(d, tag + ".png")
    plt.savefig(png, dpi=100, bbox_inches="tight")
    plt.close("all")

    # --- (6) diagnostics stored in the record ------------------------------------
    # How well the model tracks the data in each diagnostic window. C III] and
    # Mg II are the anchors; C IV is reported but must not be optimised on.
    # `rs` is (data - model)/error per pixel; for each window with at least 20
    # unmasked pixels the median and rms are recorded as the "windows" string.
    w, f, e, m = res["wave_arb"], res["flux_arb"], res["errs_arb"], np.asarray(res["mask_arb"])
    model = np.interp(w, res["wave_ica"], res["flux_ica"], left=np.nan, right=np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        rs = (f - model) / e
    windows = (("SiIV", 1360, 1440), ("CIV", 1500, 1600), ("CIII]", 1860, 1960), ("MgII", 2740, 2860))
    parts = []
    for lab, lo, hi in windows:
        sel = (w >= lo) & (w <= hi) & (m == 0) & np.isfinite(rs)
        if sel.sum() < 20:
            parts.append("%s: --" % lab)
        else:
            parts.append("%s: med %+.2f rms %.2f (n=%d)"
                         % (lab, np.median(rs[sel]), np.sqrt(np.mean(rs[sel] ** 2)), sel.sum()))
    record_windows = "  |  ".join(parts)

    # Redshift check, done on every fit rather than as a separate campaign.
    # Two estimators: the user's quick one -- the peak (not centroid) of C III],
    # smoothed first because a raw peak of noisy data is unstable -- and the
    # model-vs-data cross-correlation at the two anchors, which is the
    # differential test. Sign verified by applying a known shift: +ve means the
    # data sit redward of the model, i.e. the assumed redshift is too low by
    # that much. Caution: on NGC 3516, whose redshift NED knows to 11 km/s,
    # this reads -810 at C III] and -440 at Mg II -- the model's blend shapes
    # differ from the data's. Treat it as a flag to look, never as a correction
    # to apply, and prefer an external narrow-line redshift where one exists.
    from model_data_shift import xcorr_shift
    CIII = 1908.73

    # Pixels that are not measurements must not set an anchor. Some rebinned
    # spectra carry blocks the bad-pixel mask does not flag: Mrk 231_COS has
    # NEGATIVE errors across 1861-2341 A, which is 226 of the 228 pixels in the
    # C III] window, and NGC 985_COS and 2MASX-J00391586-5117013_COS carry
    # similar blocks just redward of it. A negative or zero error is not a
    # measurement at all, and an error orders of magnitude above the window's
    # own median is the detector falling off the end. Both are excluded here;
    # everything else the mask already handles. Note this is a change to a
    # DIAGNOSTIC only -- the fit never sees it, and no measurement moves.
    finite_e = np.isfinite(e) & (e > 0)
    usable = (m == 0) & np.isfinite(f) & finite_e

    def _anchor_ok(lo, hi):
        """Usable pixels in a window, minus any whose error is wild for it:
        more than 100 times the window's median error.  With fewer than 10
        usable pixels the selection is returned unfiltered.  Redshift
        diagnostic only; no fit or measurement uses it."""
        sel = usable & (w >= lo) & (w <= hi)
        if sel.sum() < 10:
            return sel
        med_e = float(np.median(e[sel]))
        return sel & (e <= 100.0 * med_e)

    zdiag = {}
    sel = _anchor_ok(1880, 1940)
    if sel.sum() >= 25:
        ww, ff = w[sel], f[sel]
        k = np.ones(5) / 5.0
        # 5-pixel boxcar; the two pixels at each end (where the boxcar runs off
        # the selection) are excluded from the peak search.  The window is
        # 1880-1940 A and needs 25 usable pixels.  ciii_peak_dv > 0 means the
        # smoothed data peak lies redward of 1908.73 A.
        sm = np.convolve(ff, k, mode="same")
        pk = float(ww[np.argmax(sm[2:-2]) + 2])
        zdiag["ciii_peak_dv"] = round(299792.458 * (pk - CIII) / CIII, 0)
    for lab, lo, hi in (("ciii_xcorr_dv", 1860, 1960), ("mgii_xcorr_dv", 2740, 2860)):
        ok = _anchor_ok(lo, hi)
        v, n_ = xcorr_shift(w, np.where(ok, f, np.nan), model, lo, hi)
        zdiag[lab] = None if not np.isfinite(v) else round(float(v), 0)
        # Carry the health of the anchor with the anchor. NGC 985's C III]
        # window sits at the blue edge of the COS spectrum where the errors run
        # from 0.6 to 7.4 across the window, so its +2000 km/s is a low-S/N
        # number rather than a corrupted one -- no cut fixes that, and the only
        # honest remedy is to report the S/N beside the shift.
        if ok.sum():
            zdiag[lab.replace("_dv", "_snr")] = round(float(np.median(f[ok] / e[ok])), 1)
            zdiag[lab.replace("_dv", "_npx")] = int(ok.sum())
    def _zfmt(k_, v):
        """Format one redshift-diagnostic value for the printed summary."""
        if v is None:
            return "--"
        if k_.endswith("_dv"):
            return "%+.0f km/s" % v
        return ("%.1f" % v) if k_.endswith("_snr") else "%d" % v
    zline = "   redshift check   " + "  ".join(
        "%s=%s" % (k_, _zfmt(k_, v)) for k_, v in zdiag.items())

    # --- (7) the record --------------------------------------------------------
    # "override" is everything needed, with the product file in "spectra", to
    # reproduce the fit exactly (replay_fits.py does this via --base).
    # "result" holds the C IV numbers that reach the paper.
    record = {
        "name": args.name, "iteration": n, "label": args.label,
        "when_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        # WHICH SPECTRA THIS WAS MEASURED FROM.  A record that states a blueshift
        # and an EW but not the file they came from cannot be checked by anyone
        # who was not in the room; provenance could only be recovered by refitting
        # against each candidate tree and matching the numbers.  Records written
        # before 2026-11-15 do not carry this field and their tree is unknown.
        "spectra": {"rebin_dir": os.path.abspath(path),
                    "file": os.path.abspath(
                        os.path.join(path, args.name + ".fits"))},
        "override": {"mask_ranges": mask_ranges, "unmask_ranges": unmask_ranges,
                     "mask_pixels": mask_pixels, "unmask_pixels": unmask_pixels,
                     "comps_use": comps},
        "result": {"civ_blue": res["civ_blue"], "civ_ew": res["civ_ew"],
                   "f2500": res["f2500"], "z": res["z"]},
        "monochromatic": mono,
        "plot": png,
        "windows": record_windows,
        "redshift_check_kms": zdiag,
        "civ_subcontinuum": sub,
    }
    # --- refuse to write a record whose reconstruction has collapsed ---------
    # A scale-collapsed fit is INVISIBLE to the quantities we normally check,
    # because the blueshift is a position and the EW is a ratio: both are
    # scale-invariant.  Index 233 (2MASS J11243917+4201450) produced a
    # reconstruction a MILLION times too faint on 2026-11-12 -- four rebinned
    # pixels with errors of 1e-7 carried weight ~1e12 and dragged the amplitude
    # to nothing -- and reported blue=+59.4 and EW=61.8, both perfectly
    # plausible, while log L1450 read 39.4 instead of 45.3.  The only symptoms
    # were f2500 coming out exactly 0 and the luminosity being absurd.  GTR:
    # "I don't understand what is going on in iter12.  BEST_iter10 looked fine."
    #
    # So the amplitude is checked directly, against the data the fit was made
    # from: the reconstruction's median over the 1445-1465 A anchor, divided by
    # the data's, must be of order unity.  The project's own scale test calls
    # 0.88-1.00 healthy; anything outside 0.1 to 10 is not a fit, it is a
    # failure, and writing it would put a wrong luminosity into the ledger.
    try:
        _wi, _fi = res["wave_ica"], res["flux_ica"]
        _wa, _fa, _ma = res["wave_arb"], res["flux_arb"], res["mask_arb"]
        _k = (_wi >= ANCHOR_WINDOW[0]) & (_wi <= ANCHOR_WINDOW[1])
        _j = ((_ma == 0) & np.isfinite(_fa)
              & (_wa >= ANCHOR_WINDOW[0]) & (_wa <= ANCHOR_WINDOW[1]))
        if _k.sum() > 3 and _j.sum() > 3:
            _mi, _md = float(np.nanmedian(_fi[_k])), float(np.nanmedian(_fa[_j]))
            if np.isfinite(_mi) and np.isfinite(_md) and _md != 0:
                _ratio = _mi / _md
                if not (0.1 < abs(_ratio) < 10.0):
                    sys.exit("RECONSTRUCTION AMPLITUDE COLLAPSED: model/data = "
                             "%.3g over %.0f-%.0f A (f2500 = %s).  Record NOT "
                             "written -- the blueshift and EW would look fine "
                             "and the luminosity would be wrong by orders of "
                             "magnitude.  See index 233, 2026-11-12."
                             % (_ratio, ANCHOR_WINDOW[0], ANCHOR_WINDOW[1],
                                res.get("f2500")))
    except KeyError:
        pass

    json.dump(record, open(os.path.join(d, "records", tag + ".json"), "w"), indent=1)

    # --- (8) printed summary (nothing below changes the record) -----------------
    print("%s  %s" % (args.name, tag))
    print("   residual/sigma  " + record_windows)
    print(zline)
    print("   masks: %d ranges (%.1f A total) + %d pixels   unmask: %d ranges + %d pixels   comps: %s"
          % (len(mask_ranges), sum(hi - lo for lo, hi in mask_ranges), len(mask_pixels),
             len(unmask_ranges), len(unmask_pixels), comps or "auto"))
    _anch_A, _anch_r = anchor_overlap(mask_ranges)
    if _anch_A >= ANCHOR_OVERLAP_WARN:
        print("   *** MASK EATS %.1f A OF THE 1445-1465 A LUMINOSITY ANCHOR: %s"
              % (_anch_A, " ".join("%g-%g" % (a, b) for a, b in _anch_r)))
        print("       log L1450 is measured over that window, so this biases it with no "
              "other symptom. See index 457, where 5.8 A cost 0.325 dex.")
    if sub.get("no_civ_data"):
        veto_msg = "NO DATA IN 1500-1600 A -- blueshift is extrapolated  *** REJECT ***"
    elif sub["ok"]:
        veto_msg = "none"
    elif sub.get("no_line"):
        veto_msg = "EW = 0 -- NO MEASURABLE LINE  *** REJECT ***"
    else:
        veto_msg = ("%d px, worst %.1f%% below, at %s  *** REJECT ***"
                    % (sub["n_px"], 100 * sub["worst_frac"],
                       ", ".join("%.1f-%.1f" % (a, b) for a, b in sub["ranges"][:4])))
    print("   C IV sub-continuum: %s" % veto_msg)
    if sub.get("n_civ_px") is not None:
        span = sub.get("civ_span")
        print("   C IV window coverage: %d usable px%s"
              % (sub["n_civ_px"],
                 ("  (%.1f-%.1f A)" % tuple(span)) if span else ""))
    print("   blue=%9.1f   ew=%8.2f   f2500=%.4f" % (res["civ_blue"], res["civ_ew"], res["f2500"]))
    print("   -> %s" % png)
    return 0


if __name__ == "__main__":
    sys.exit(main())
