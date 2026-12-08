"""Rebuild products into a SCRATCH folder with the reduction code as it stands,
and compare each with the live product and with its raw exposures.

    python sweeps/coadd_rule_check.py OUTDIR                 every product
    python sweeps/coadd_rule_check.py OUTDIR "Mrk 1253_COS"  the ones named
    HSTICA_SHARED_CONTINUUM=0 python sweeps/coadd_rule_check.py OUTDIR ...
                                    the previous behaviour (must reproduce the live products)

Touches nothing under pipeline_output/chosen_visit.  Writes OUTDIR/*.fits and
OUTDIR/check.csv with, per product:
  same        the scratch product equals the live one (flux, rtol 1e-6)
  rows, short rows read, and rows whose continuum was taken from their visit
  cvb_live, cvb_new    line contrast against the raw exposures (1 = kept);
                       audit_product_vs_raw's civ_vs_blue
  rel         (C IV window / 1400-1470 A) of the scratch product over the live one
Run from finalrun/.
"""
import sys, os, io, re, contextlib, argparse, warnings, glob
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from astropy.table import Table
sys.path.insert(0, "/Users/gtr/Work/git/HST-Paper"); sys.path.insert(0, ".")
from rebinning import coadd as CO
import audit_product_vs_raw as A

OUT = sys.argv[1]; LIVE = A.REBIN
os.makedirs(OUT, exist_ok=True)
idx = A.index_of()
args = argparse.Namespace(bin=3000.0, snr=8.0, edgesnr=15.0, step=1.25, errtol=3.0, side=4, level=1.15)
cur = pd.read_csv("pipeline_output/final/product_vs_raw.csv").set_index("stem")
stems = sys.argv[2:] or [s for s in sorted(os.path.basename(p)[:-5] for p in glob.glob(os.path.join(LIVE, "*.fits")))
                         if not s.endswith("_SPLICE") and s in idx]
rows = []
for stem in stems:
    base, inst = stem.rsplit("_", 1); i = idx[stem]; d = os.path.join(A.STAGE, "%03d_%s" % (i, inst))
    if not os.path.isdir(d): continue
    r = dict(index=i, stem=stem, inst=inst, cvb_live=cur.civ_vs_blue.get(stem, np.nan))
    try:
        z = float(np.nanmedian(Table.read(os.path.join(LIVE, stem + ".fits"))["Redshift"]))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            CO.rebin(base, z, inst, None, data_path=d, output_dir=OUT, flat=True)
        m = re.search(r"(\d+) of (\d+) rows have .* \((\d+) visit", buf.getvalue())
        r.update(short=int(m.group(1)) if m else 0, visits_used=int(m.group(3)) if m else 0)
        A.REBIN = OUT
        try: s, b, why = A.audit(stem, i, args)
        finally: A.REBIN = LIVE
        if s: r.update(rows=s["n_rows"], cvb_new=s["civ_vs_blue"], level_new=s["level_change"])
        t0, t1 = Table.read(os.path.join(LIVE, stem + ".fits")), Table.read(os.path.join(OUT, stem + ".fits"))
        f0, f1 = np.asarray(t0["Coadded Flux (Arbitrary Units)"], float), np.asarray(t1["Coadded Flux (Arbitrary Units)"], float)
        r["same"] = bool(len(f0) == len(f1) and np.allclose(f0, f1, rtol=1e-6, equal_nan=True))
        w = np.asarray(t1["Rest-frame Wavelength"], float)
        if len(f0) == len(f1):
            k = (w > 1500) & (w < 1600) & np.isfinite(f0) & np.isfinite(f1) & (f0 > 0)
            c = (w > 1400) & (w < 1470) & np.isfinite(f0) & np.isfinite(f1) & (f0 > 0)
            if k.sum() > 20 and c.sum() > 10: r["rel"] = float(np.median(f1[k] / f0[k]) / np.median(f1[c] / f0[c]))
    except Exception as ex:
        r["why"] = "%s: %s" % (type(ex).__name__, str(ex)[:120])
    rows.append(r); print({k: (round(float(v), 3) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()}, flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "check.csv"), index=False)
print("DONE", len(rows))
