"""Splice a second instrument's rebinned spectrum onto the chosen visit's, where
the chosen visit does not reach.

The single-visit policy picks one instrument and one epoch, which is right when
that visit is self-sufficient.  It is not right when the chosen visit is the
only spectrum carrying the red anchors and a different instrument is the only
one carrying the blue end: LEDA 50824 (index 90) is one STIS G230L exposure
running 1451-2899 A, so it has C III] and Mg II and NO Si IV at all, and only
two thirds of the 1445-1465 A window that L1450 is read from.

This is a SPLICE, not a co-addition, and the distinction is the whole point.
The donor contributes ONLY at wavelengths the chosen visit does not cover, so
no pixel is ever averaged between instruments.  Co-adding them instead would
mix STIS G230L (R~700) with COS G160M (R~16000) straight across C IV, a factor
of 23 -- the resolution mixing that displaced the line at index 17 and drove
maskNAL mad at index 28.  Measured on LEDA 50824, the co-add moved the EW from
49.1 to 33.9 and cost 15 usable C IV pixels; the splice leaves C IV at the full
280 pixels of exactly the spectrum the pass already fitted.

The donor is cross-normalised to the chosen visit on their overlap, in
continuum-normalised flux, the same way coadd_experiment.coadd does it.  Both
products are continuum-normalised by construction, so the scale is a genuine
shape mismatch rather than a unit difference; the recorded continuum is divided
by the same scale so that flux * continuum stays in erg/s/cm2/A and the
monochromatic luminosities remain measurable.  Carrying that column is why this
does not simply call coadd(): the COMBINED-era writer drops it, and the merge
came back with nan for L1450, L1700 and L2500 -- which on this object is the
entire reason for splicing.

Gaps are written as NaN flux with the bad-pixel flag set, on a contiguous
lattice, exactly as the single-spectrum rebin files carry their detector gaps.
A hole in the wavelength array itself breaks spec_morph.morph2 and
run_ica.get_ICA, both of which pair pixel i with component i (see the note in
coadd_experiment.coadd about Mrk 486).

Two rules, both GTR's, both enforced here rather than left to care:

  * The donor supplies ONLY wavelengths the chosen visit does not cover.  The
    moment it overlaps, we are co-adding across resolutions again and the rule
    stops being checkable, so an overlapping donor pixel is an error, not a
    judgement call.
  * A spliced object should carry manmask 2 unless there is a positive reason
    otherwise.  That is not enforced -- manmask is GTR's call on the figures --
    but it is printed as a reminder when a splice is built.

Which objects are spliced, and from what, is read from spectrum_overrides.csv
(`donor_inst`, `donor_epoch`, and `donor_files` / `join` as overrides), so a
splice sits in the same row as every other hand decision about which photons
enter the fit.  fit_chosen_visit.py calls build() after it rebins the chosen
visit, so there is one entry point and the spliced product cannot go stale
behind a regenerated host.

    python splice_spectra.py --index 90
"""
import argparse
import os
import sys
import glob
import shutil
import io
import contextlib
import warnings

warnings.filterwarnings("ignore")
import csv

import numpy as np
import pandas as pd
from astropy.io import fits

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, "/Users/gtr/Work/git/HST-Paper")
from rebinning import coadd as CO
from exposure_decisions import (read_exposures, per_file, assign_epochs, recommend,
                                _overrides)

C_WAVE = "Rest-frame Wavelength"
C_FLUX = "Coadded Flux (Arbitrary Units)"
C_ERRS = "Coadded Flux Errors"
C_MASK = "Bad Pixel Mask"
C_ZED = "Redshift"
C_CONT = "Continuum Normalisation"
STEP = 1e-4 * np.log(10.0)

MAST = os.path.join(HERE, "data_v23", "MAST_v23")
#: The rebinned products this reads the chosen visit from, and writes the
#: spliced product back into.  Overridable, following the same convention
#: rebin_path.py sets for the rest of the pass, so the splice can be rebuilt
#: against a corrected tree:
#:
#:     HSTICA_REBIN=.../chosen_visit/rebin_morphfix python splice_spectra.py --index 90
#:
#: which is how index 90 was rebuilt on 2026-11-03 after the morph coefficient
#: was divided out of the Continuum Normalisation column
#: (sweeps/fix_luminosity_morph.py).  The splice carries each side's continuum
#: column through unchanged rather than recomputing it, so it inherits whatever
#: the source products hold -- including, before that date, the morph factor
#: that should never have been in them.  The donor is rebinned by this script
#: itself, so a re-run picks up the corrected code for the donor and the
#: corrected tree for the host.
REBIN = os.environ.get(
    "HSTICA_REBIN", os.path.join(HERE, "pipeline_output", "chosen_visit", "rebin"))
WORK = os.path.join(HERE, "pipeline_output", "chosen_visit", "splice_work")

#: Columns of the rebinned products, and the SDSS log lattice they share.
def read(path):
    d = fits.getdata(path, 1)
    out = {c: np.asarray(d[c], float) for c in (C_WAVE, C_FLUX, C_ERRS, C_MASK, C_ZED)}
    out[C_CONT] = np.asarray(d[C_CONT], float)
    out["good"] = (np.isfinite(out[C_FLUX]) & np.isfinite(out[C_ERRS])
                   & (out[C_ERRS] > 0) & (out[C_MASK] == 0))
    return out


def _donor_files(index, name, z, inst, want_epochs, forced):
    """The donor visit's exposures, chosen by the same screening the host gets."""
    d = os.path.join(MAST, name, inst)
    if not os.path.isdir(d):
        sys.exit("no %s data for %s" % (inst, name))
    with contextlib.redirect_stdout(io.StringIO()):
        recs = recommend(assign_epochs(per_file(read_exposures(d, inst, z))))[0]
    if not want_epochs:
        sys.exit("donor_inst given without donor_epoch for index %d" % index)
    kept = [r for r in recs
            if r["epoch"] in want_epochs
            and (str(r["action"]).startswith("keep")
                 or any(r["file"].startswith(x) for x in forced))]
    if forced:
        back = [r["file"] for r in kept if not str(r["action"]).startswith("keep")]
        print("   donor override: reinstating %d exposure(s): %s"
              % (len(back), ", ".join(sorted(back)) or "none matched"))
    return [r["file"] for r in kept]


def build(index, keep_work=False, quiet=False):
    """Splice the donor named in spectrum_overrides.csv onto the chosen visit.

    Returns the path written, or None when this index has no donor.
    """
    ov = _overrides().get(index, {})
    donor_inst = ov.get("donor_inst") or ""
    if not donor_inst:
        return None
    queue = {int(r["order"]): r for r in csv.DictReader(
        open(os.path.join(HERE, "pipeline_output", "work_queue.csv")))}
    name = queue[index]["name_mast_key"]
    # pass_decisions.csv carries the adopted redshift, but it is BUILT FROM THE
    # ADOPTED RECORDS, so an object with no adopted fit is simply absent from it
    # -- index 362 raised KeyError here.  That is not an edge case any more:
    # splicing is now a way to RECOVER a manmask-0 object, and such an object by
    # definition has no adopted record.  So fall back to the work queue, which
    # covers all 474 rows and is where pass_decisions gets its own redshift
    # from.  pass_decisions is still preferred when present, because a redshift
    # revised during the pass lands there first.
    z = None
    _pd_path = os.path.join(HERE, "pipeline_output", "final", "pass_decisions.csv")
    if os.path.exists(_pd_path):
        try:
            dec = pd.read_csv(_pd_path).set_index("index")
            if index in dec.index:
                z = float(dec.loc[index, "z_adopted"])
        except Exception:
            z = None
    if z is None or not np.isfinite(z):
        z = float(queue[index]["z"])
        if not quiet:
            print("   redshift from work_queue.csv (index %d is not in "
                  "pass_decisions.csv): z = %.6f" % (index, z))
    # GTR's confirmed list is the single source of every redshift (final_redshift.py, 2026-12-06)
    from final_redshift import z_final
    _row = queue[index].get("row_num", "")
    _z0 = z
    z, _how = z_final(int(float(_row)) if str(_row).strip() not in ("", "nan") else None, _z0)
    if not quiet:
        print("   redshift %.6f [%s]%s" % (z, _how, "" if abs(z - _z0) < 1e-7 else "  (was %.6f)" % _z0))

    host_inst = ov.get("inst") or ""
    host_path = None
    # The donor normally comes from a DIFFERENT instrument, which is why this
    # loop used to skip any candidate equal to donor_inst.  That guard was too
    # strong.  Ton 469 (index 362) needs a SAME-INSTRUMENT donor: its chosen
    # visit is FOS epoch 1 (H27 + two H19, rest 1039-2141 A) and the only
    # spectrum reaching further red is the 120 s FOS PRISM in epoch 3, rest
    # 0-6524 A.  Nothing else in the archive reaches past 2141 A rest -- COS and
    # STIS all stop blueward, and COS G140L's array reaches C IV with 0.625
    # gross counts in it.  What makes a splice safe is not that the two
    # spectra come from different instruments but that THE DONOR SUPPLIES ONLY
    # WAVELENGTHS THE HOST DOES NOT COVER, which is enforced below and is
    # unaffected by the instrument names being equal.  So the requirement is
    # now that the host and donor be different EPOCHS, which is what the
    # override already specifies, and an explicit inst must be given when they
    # share an instrument so the host is never guessed.
    _same = bool(host_inst) and host_inst == donor_inst
    if donor_inst and not host_inst:
        # an unqualified same-instrument splice would resolve the host to the
        # donor's own product and splice a spectrum onto itself
        pass
    for cand in ([host_inst] if host_inst else []) + ["STIS", "COS", "FOS"]:
        p = os.path.join(REBIN, "%s_%s.fits" % (name, cand))
        if not cand or not os.path.exists(p):
            continue
        if cand == donor_inst and not (_same and cand == host_inst):
            continue
        host_path, host_inst = p, cand
        break
    if _same and not ov.get("donor_epochs", ()):
        sys.exit("index %d: a same-instrument splice must name donor_epoch" % index)
    if host_path is None:
        sys.exit("no chosen-visit spectrum for %s -- run fit_chosen_visit first" % name)

    stage = os.path.join(WORK, "%03d_stage" % index)
    out_rebin = os.path.join(WORK, "%03d_rebin" % index)
    for d in (stage, out_rebin):
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)
    files = _donor_files(index, name, z, donor_inst,
                         ov.get("donor_epochs", ()), ov.get("donor_files", ()))
    n = 0
    src = os.path.join(MAST, name, donor_inst)
    for k in files:
        root = k.replace("_c0f.fits", "").replace(".fits", "")
        for p in glob.glob(os.path.join(glob.escape(src), root + "*")):
            shutil.copy2(p, stage)
            n += 1
    print("%03d %s: donor %s epoch(s) %s -- %d exposures (%d files)"
          % (index, name, donor_inst,
             " + ".join(str(x) for x in ov.get("donor_epochs", ())), len(files), n))
    with contextlib.redirect_stdout(io.StringIO()):
        CO.rebin(name, z, donor_inst, None, data_path=stage,
                 output_dir=out_rebin, flat=True)
    donor_path = sorted(glob.glob(os.path.join(out_rebin, "*.fits")),
                        key=os.path.getmtime)[-1]

    host, donor = read(host_path), read(donor_path)
    join = ov.get("join")
    derived = float(host[C_WAVE][host["good"]].min())
    if join is None:
        join = derived
    else:
        print("   join overridden: %.2f A (the chosen visit starts at %.2f)"
              % (join, derived))
    _hg = host[C_WAVE][host["good"]]
    print("   chosen visit %s covers %.2f-%.2f A; the donor supplies only what it does not"
          % (host_inst, _hg.min(), _hg.max()))

    ref = np.log(host[C_WAVE][0])
    kh = np.rint((np.log(host[C_WAVE]) - ref) / STEP).astype(int)
    kd = np.rint((np.log(donor[C_WAVE]) - ref) / STEP).astype(int)
    for k, w, lab in ((kh, host[C_WAVE], "chosen visit"), (kd, donor[C_WAVE], "donor")):
        resid = np.abs((np.log(w) - ref) / STEP - k)
        if resid.max() > 0.05:
            sys.exit("%s is off the shared lattice by %.3f px" % (lab, resid.max()))

    dh = {int(k): v for k, v, g in zip(kh, host[C_FLUX], host["good"]) if g}
    dd = {int(k): v for k, v, g in zip(kd, donor[C_FLUX], donor["good"]) if g}
    shared = set(dh) & set(dd)
    r = np.array([dh[k] / dd[k] for k in shared if dd[k] != 0])
    r = r[np.isfinite(r) & (r > 0)]
    if r.size >= 20:
        scale = float(np.median(r))
        print("   overlap %d px; donor scaled by %.4f" % (r.size, scale))
    elif not shared:
        # Genuinely disjoint, which is a different situation from a thin or
        # corrupt overlap.  Ton S 210 (index 97) is the case: COS ends at
        # 1622 A and the STIS E230M donor begins at 1778, a 156 A gap, so
        # there is nothing to measure a scale on.  Both products are
        # continuum-normalised by construction -- coadd.rebin divides every
        # exposure by its own fitted continuum before combining -- so their
        # normalised fluxes are already on a common scale and 1.0 is the
        # honest default.  It is an ASSUMPTION rather than a measurement, and
        # it is announced as one; the recorded continuum still carries each
        # side's own absolute calibration, so the luminosities are unaffected.
        scale = 1.0
        _hw = host[C_WAVE][host["good"]]
        _dwa = donor[C_WAVE][donor["good"]]
        _gap = max(_dwa.min() - _hw.max(), _hw.min() - _dwa.max(), 0.0)
        print("   NO OVERLAP: the two do not share a single pixel, %.1f A apart. "
              "Both are continuum-normalised, so the donor is taken at scale 1.0 "
              "-- ASSUMED, not measured." % _gap)
    else:
        # Overlapping but barely, or overlapping on junk: that is a symptom, not
        # a case to paper over with a default.
        sys.exit("only %d usable overlap pixels of %d shared -- too few to "
                 "cross-normalise, and the two are not disjoint"
                 % (r.size, len(shared)))

    # GTR's rule, stated as the code: the donor supplies exactly those pixels the
    # chosen visit does not have.  Expressed on the shared lattice rather than as
    # a wavelength cut, because the donor is not always blueward -- Ton S 210
    # (index 97) splices STIS E230M at 1778-2527 A onto a COS visit that stops at
    # 1622, entirely redward, where LEDA 50824 (index 90) splices COS below a
    # STIS visit that starts at 1451.  A donor pixel landing on a host pixel
    # would mean two instruments averaged at one wavelength, which is the
    # resolution mixing this whole arrangement exists to avoid.
    have = set(kh[host["good"]].tolist())
    take = donor["good"] & np.array([int(k) not in have for k in kd])
    if join is not None and ov.get("join") is not None:
        # An explicit join restricts the donor further: use it only where the
        # chosen visit's own edge is junk and the donor should stop short of it.
        take &= (donor[C_WAVE] < join)
    if not take.any():
        sys.exit("the donor covers nothing the chosen visit does not already have")
    clash = set(kd[take].tolist()) & have
    if clash:
        sys.exit("donor and chosen visit both cover %d pixel(s) -- "
                 "the donor must supply only what the chosen visit does not" % len(clash))
    _dw = donor[C_WAVE][take]
    _side = ("blueward" if _dw.max() < host[C_WAVE][host["good"]].min()
             else "redward" if _dw.min() > host[C_WAVE][host["good"]].max()
             else "around")
    print("   donor contributes %d px over %.1f-%.1f A (%s the chosen visit), "
          "none shared with it" % (int(take.sum()), _dw.min(), _dw.max(), _side))

    k_all = np.concatenate([kd[take], kh[host["good"]]])
    f_all = np.concatenate([donor[C_FLUX][take] * scale, host[C_FLUX][host["good"]]])
    e_all = np.concatenate([donor[C_ERRS][take] * scale, host[C_ERRS][host["good"]]])
    c_all = np.concatenate([donor[C_CONT][take] / scale, host[C_CONT][host["good"]]])
    o = np.argsort(k_all)
    k_all, f_all, e_all, c_all = k_all[o], f_all[o], e_all[o], c_all[o]

    full = np.arange(k_all.min(), k_all.max() + 1)
    wave = np.exp(ref + full * STEP)
    at = np.searchsorted(full, k_all)

    def lift(src_arr):
        out = np.full(full.size, np.nan)
        out[at] = src_arr
        return out

    flux, errs, cont = lift(f_all), lift(e_all), lift(c_all)
    mask = np.where(np.isfinite(flux), 0.0, 1.0)
    zz = float(host[C_ZED][0])

    cols = fits.ColDefs([
        fits.Column(name=C_WAVE, format="D", array=wave),
        fits.Column(name=C_FLUX, format="D", array=flux),
        fits.Column(name=C_ERRS, format="D", array=errs),
        fits.Column(name=C_MASK, format="D", array=mask),
        fits.Column(name=C_ZED, format="D", array=np.full(wave.size, zz)),
        fits.Column(name=C_CONT, format="D", array=cont)])
    out_path = os.path.join(REBIN, "%s_SPLICE.fits" % name)
    fits.HDUList([fits.PrimaryHDU(),
                  fits.BinTableHDU.from_columns(cols)]).writeto(out_path, overwrite=True)
    g = mask == 0
    print("   -> %s   %.1f-%.1f A, z = %s" % (os.path.basename(out_path),
                                              wave.min(), wave.max(), zz))
    if not quiet:
        for lab, lo, hi in (("SiIV", 1380, 1420), ("L1450", 1445, 1465),
                            ("CIV", 1500, 1600), ("L1700", 1700, 1705),
                            ("CIII]", 1860, 1960), ("L2500", 2490, 2510),
                            ("MgII", 2740, 2860)):
            sel = (wave >= lo) & (wave <= hi) & g
            # Say which spectrum actually supplied the band, by looking at the
            # lattice rather than at a wavelength cut -- the donor may sit either
            # side of the chosen visit, or fill a hole inside its range.
            _ks = set(np.rint((np.log(wave[sel]) - ref) / STEP).astype(int).tolist())
            _nh = len(_ks & set(kh[host["good"]].tolist()))
            _nd = len(_ks & set(kd[take].tolist()))
            src_lab = ("chosen visit" if _nd == 0 else
                       "DONOR" if _nh == 0 else
                       "%d from the chosen visit, %d from the donor" % (_nh, _nd))
            print("      %-7s %4d usable px   (%s)" % (lab, int(sel.sum()), src_lab))
        # A hole can open at the join when the donor's own coverage stops short
        # of where the chosen visit begins: on index 90 COS's G160M segment gap
        # sits at 1447.0-1453.7 A, inside the L1450 window.
        hole = (wave >= donor[C_WAVE][take].max()) & (wave < derived) & (~g)
        if hole.any():
            print("      NOTE: %d px hole at the join, %.1f-%.1f A"
                  % (int(hole.sum()), wave[hole].min(), wave[hole].max()))
        print("      manmask: a spliced object should be 2 unless there is a "
              "positive reason otherwise (GTR, 2026-10-06).")
    if not keep_work:
        shutil.rmtree(WORK, ignore_errors=True)
    return out_path


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", type=int, nargs="+", default=None)
    ap.add_argument("--keep-work", action="store_true",
                    help="leave the staged and rebinned donor files in place")
    a = ap.parse_args()
    spliced = sorted(i for i, v in _overrides().items() if v.get("donor_inst"))
    for i in (a.index if a.index is not None else spliced):
        if i not in spliced:
            print("%03d: no donor named in spectrum_overrides.csv" % i)
            continue
        build(i, keep_work=a.keep_work)
    return 0


if __name__ == "__main__":
    sys.exit(main())
