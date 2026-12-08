"""Scratch test of the TARGETED rule.  Touches no product.

Rule T: an exposure row keeps its own continuum, exactly as now, unless it has
less than MIN_FREE Angstrom (observed) of line-free coverage -- pixels outside
spec_morph.emission_lines2 -- which is the half-width of the running-median
window the continuum is built with.  Such a row cannot constrain its own
continuum (index 062: COS G160M segment A at z = 0.049 has 1-64 line-free
pixels, at one edge), so it is divided instead by the continuum of the
combination of all rows in calibrated flux units, C(lambda), from pass 1.
Rows observed on other dates are not separated in this test; the output says
how many dates each object has.

(The docstring below describes rule H, the earlier variant in which EVERY row
used C(lambda); select it with RULE=H in the environment.)

Scratch test of the per-visit rule, for SINGLE-VISIT objects.

Rule H: every exposure row of a visit is divided by ONE continuum, estimated
from the combination of that visit's rows in calibrated flux units, instead of
by a continuum estimated from the row alone.  Rows of different visits would
keep separate continua (as now), so this script only handles objects whose
staged exposures share one observation date; for those the rule is:

  pass 1  co-add the rows with no continuum division (a constant) and take
          spec_morph.cont_filtered of that co-add  ->  C(lambda)
  pass 2  the normal co-add, with each row divided by C(lambda) in place of
          its own continuum; everything downstream unchanged.

    python sweeps/coadd_rule_test_visit.py OUTDIR "Mrk 1253_COS" ...
Run from finalrun/.  Writes products to OUTDIR and OUTDIR/rule_H.csv.
"""
import sys, os, io, contextlib, argparse, warnings, glob
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from astropy.table import Table
from astropy.io import fits
sys.path.insert(0, "/Users/gtr/Work/git/HST-Paper"); sys.path.insert(0, ".")
from rebinning import coadd as CO, spec_morph
import audit_product_vs_raw as A

OUT = sys.argv[1]; LIVE = A.REBIN
orig_cf, orig_m2 = spec_morph.cont_filtered, spec_morph.morph2
K = 1e-15
RULE = os.environ.get("RULE", "T"); MIN_FREE = float(os.environ.get("MIN_FREE", "100"))
BORROWED = []


class Stop(Exception):
    pass


def dates(d, inst):
    out = set()
    for f in glob.glob(os.path.join(d, "*.fits")):
        try:
            h0, h1 = fits.getheader(f, 0), (fits.getheader(f, 1) if inst != "FOS" else {})
            out.add(str(h1.get("DATE-OBS") or h0.get("TDATEOBS") or h0.get("DATE-OBS"))[:10])
        except Exception:
            pass
    return out


def build(base, z, inst, d, outdir):
    store = {}
    def cf1(wave, flux, zz, Id, **kw):                    # pass 1: constant
        return np.full(len(wave), K) if "halfwidth" in kw else orig_cf(wave, flux, zz, Id)
    def m2_capture(wave, flux, errs, zz, Id):
        store["w"] = np.array(wave, float); store["c"] = orig_cf(wave, flux, zz, Id) * K
        raise Stop()
    spec_morph.cont_filtered, spec_morph.morph2 = cf1, m2_capture
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            CO.rebin(base, z, inst, None, data_path=d, output_dir=outdir, flat=True)
    except Stop:
        pass
    finally:
        spec_morph.cont_filtered, spec_morph.morph2 = orig_cf, orig_m2
    def cf2(wave, flux, zz, Id, **kw):                    # pass 2: the visit continuum
        if "halfwidth" in kw:
            vis = np.interp(wave, store["w"], store["c"], left=np.nan, right=np.nan)
            if RULE == "H":
                return vis
            w = np.asarray(wave, float); em = np.asarray(spec_morph.emission_lines2(w / (1 + zz)), bool)
            free = float((~em & np.isfinite(flux)).sum() * np.median(np.diff(w))) if len(w) > 1 else 0.0
            BORROWED.append(free < MIN_FREE)
            return vis if free < MIN_FREE else orig_cf(wave, flux, zz, Id, **kw)
        return orig_cf(wave, flux, zz, Id)
    spec_morph.cont_filtered = cf2
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            CO.rebin(base, z, inst, None, data_path=d, output_dir=outdir, flat=True)
    finally:
        spec_morph.cont_filtered = orig_cf


idx = A.index_of()
args = argparse.Namespace(bin=3000.0, snr=8.0, edgesnr=15.0, step=1.25, errtol=3.0, side=4, level=1.15)
cur = pd.read_csv("pipeline_output/final/product_vs_raw.csv").set_index("stem")
stems = sys.argv[2:] or [s for s in sorted(os.path.basename(p)[:-5] for p in glob.glob(os.path.join(LIVE, "*.fits"))) if not s.endswith("_SPLICE") and s in idx]
rows = []
for stem in stems:
    base, inst = stem.rsplit("_", 1); i = idx[stem]; d = os.path.join(A.STAGE, "%03d_%s" % (i, inst))
    if not os.path.isdir(d): continue
    r = dict(index=i, stem=stem, inst=inst, cvb_cur=cur.civ_vs_blue.get(stem, np.nan), level_cur=cur.level_change.get(stem, np.nan))
    try:
        dd = dates(d, inst); r["n_dates"] = len(dd)
        if len(dd) != 1 and RULE == "H":
            r["why"] = "more than one date: %s" % sorted(dd)
        else:
            del BORROWED[:]
            z = float(np.nanmedian(Table.read(os.path.join(LIVE, stem + ".fits"))["Redshift"]))
            build(base, z, inst, d, OUT)
            A.REBIN = OUT
            try: s, b, why = A.audit(stem, i, args)
            finally: A.REBIN = LIVE
            r.update(rows=len(BORROWED), borrowed=int(sum(BORROWED)))
            if s: r.update(cvb_H=s["civ_vs_blue"], level_H=s["level_change"])
            t0, t1 = Table.read(os.path.join(LIVE, stem + ".fits")), Table.read(os.path.join(OUT, stem + ".fits"))
            f0, f1 = np.asarray(t0["Coadded Flux (Arbitrary Units)"], float), np.asarray(t1["Coadded Flux (Arbitrary Units)"], float)
            w = np.asarray(t1["Rest-frame Wavelength"], float)
            if len(f0) == len(f1):
                k = (w > 1500) & (w < 1600) & np.isfinite(f0) & np.isfinite(f1) & (f0 > 0); c = (w > 1400) & (w < 1470) & np.isfinite(f0) & np.isfinite(f1) & (f0 > 0)
                if k.sum() > 20 and c.sum() > 10: r["rel_H"] = float(np.median(f1[k] / f0[k]) / np.median(f1[c] / f0[c]))
    except Exception as ex:
        r["why"] = "%s: %s" % (type(ex).__name__, str(ex)[:120])
    rows.append(r); print({k: (round(float(v), 2) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()}, flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "rule_%s.csv" % RULE), index=False)
print("DONE", len(rows))
