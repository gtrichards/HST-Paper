"""Scratch, touches no product.  Rule A plus a restriction on which co-add pixels
may anchor the continuum in the morph step:
  L  not beyond 2150 A observed for COS (G140L "flux calibrated up to 2150 A", COS IHB Table 5.3 fn 4)
  V  only pixels the co-add itself carries with a positive error"""
import sys, os, io, contextlib, argparse, warnings, glob
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from astropy.table import Table
sys.path.insert(0, "/Users/gtr/Work/git/HST-Paper"); sys.path.insert(0, ".")
from rebinning import coadd as CO, spec_morph
from rebinning import small_pix_filter as SPF
import audit_product_vs_raw as A
ROOT = "/tmp/claude-502/ruleA"; LIVE = A.REBIN
orig_cf, orig_m2 = spec_morph.cont_filtered, spec_morph.morph2
def rule_a(wave, flux, z, Identifier, **kw):
    if "halfwidth" in kw: return np.full(len(wave), 1e-15)
    return orig_cf(wave, flux, z, Identifier)
MODE = {"m": None, "inst": None}
def morph2(wave, flux, errs, z, Identifier):
    f = np.array(flux, float)
    if MODE["m"] == "L" and MODE["inst"] == "COS": f[np.asarray(wave) > 2150.0] = np.nan
    if MODE["m"] == "V": f[~(np.isfinite(errs) & (np.asarray(errs) > 0))] = np.nan
    if MODE["m"] == "L19" and MODE["inst"] == "COS" and MODE.get("g140l"): f[np.asarray(wave) > 1900.0] = np.nan
    if MODE["m"] == "S":
        # anchor only where the co-add is detected: median flux/error over a 101-pixel window > 1
        import pandas as _pd
        e = np.asarray(errs, float); sn = np.where(np.isfinite(e) & (e > 0), f / np.where(e > 0, e, np.nan), np.nan)
        rs = _pd.Series(sn).rolling(101, center=True, min_periods=20).median().values
        f[~(rs > 1.0)] = np.nan
    keep = spec_morph.cont_filtered
    spec_morph.cont_filtered = lambda w, fl, zz, Id, **kw: orig_cf(w, f if len(fl) == len(f) else fl, zz, Id)
    try:
        _, coeff = orig_m2(wave, flux, errs, z, Identifier)
    finally:
        spec_morph.cont_filtered = keep
    return np.asarray(flux, float) * coeff, coeff
idx = A.index_of()
args = argparse.Namespace(bin=3000.0, snr=8.0, edgesnr=15.0, step=1.25, errtol=3.0, side=4, level=1.15)
stems = sys.argv[2:] if len(sys.argv) > 2 else [s for s in sorted(os.path.basename(p)[:-5] for p in glob.glob(os.path.join(LIVE, "*.fits"))) if not s.endswith("_SPLICE") and s in idx]
modes = sys.argv[1].split(",")
cur = pd.read_csv("pipeline_output/final/product_vs_raw.csv").set_index("stem")
rows = []
for stem in stems:
    base, inst = stem.rsplit("_", 1); i = idx[stem]; d = os.path.join(A.STAGE, "%03d_%s" % (i, inst))
    if not os.path.isdir(d): continue
    r = dict(index=i, stem=stem, inst=inst, cvb_cur=cur.civ_vs_blue.get(stem, np.nan), level_cur=cur.level_change.get(stem, np.nan))
    try:
        z = float(np.nanmedian(Table.read(os.path.join(LIVE, stem + ".fits"))["Redshift"]))
        for m in modes:
            from astropy.io import fits as _fits
            _g = {_fits.getheader(x, 0).get("OPT_ELEM") for x in glob.glob(os.path.join(d, "*_x1d.fits"))} if inst == "COS" else set()
            MODE.update(m=m, inst=inst, g140l=(_g == {"G140L"})); spec_morph.cont_filtered = rule_a; spec_morph.morph2 = morph2
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    CO.rebin(base, z, inst, None, data_path=d, output_dir=os.path.join(ROOT, m), flat=True)
            finally:
                spec_morph.cont_filtered = orig_cf; spec_morph.morph2 = orig_m2
            A.REBIN = os.path.join(ROOT, m)
            try: s, b, why = A.audit(stem, i, args)
            finally: A.REBIN = LIVE
            if s: r.update({"cvb_" + m: s["civ_vs_blue"], "level_" + m: s["level_change"]})
            t0 = Table.read(os.path.join(LIVE, stem + ".fits")); t1 = Table.read(os.path.join(ROOT, m, stem + ".fits"))
            f0, f1 = np.asarray(t0["Coadded Flux (Arbitrary Units)"], float), np.asarray(t1["Coadded Flux (Arbitrary Units)"], float)
            w = np.asarray(t1["Rest-frame Wavelength"], float)
            if len(f0) == len(f1):
                k = (w > 1500) & (w < 1600) & np.isfinite(f0) & np.isfinite(f1) & (f0 > 0); c = (w > 1400) & (w < 1470) & np.isfinite(f0) & np.isfinite(f1) & (f0 > 0)
                if k.sum() > 20 and c.sum() > 10: r["rel_" + m] = float(np.median(f1[k] / f0[k]) / np.median(f1[c] / f0[c]))
    except Exception as ex:
        r["why"] = "%s: %s" % (type(ex).__name__, str(ex)[:100])
    rows.append(r); print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(ROOT, "variants_%s.csv" % "_".join(modes)), index=False)
print("DONE", len(rows))
