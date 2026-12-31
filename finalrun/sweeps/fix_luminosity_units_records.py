"""Put the luminosities in the adopted fit records into the product's flux units.

    python sweeps/fix_luminosity_units_records.py            report only, write nothing
    python sweeps/fix_luminosity_units_records.py --apply    save a copy of the records, then write

WHY.  iterate_fit.monochromatic computed

    f_real = f0 * scale          f0    = median(flux_ica) in the window, FIT units
                                 scale = median(Continuum Normalisation) there,
                                         which converts PRODUCT units to erg/s/cm2/A

The fit normalises the spectrum and multiplies it by a morph coefficient
(run_ica.main_ICA), so fit units are not always product units.  For most
objects they agree to 0.02 dex; for some they do not, and every luminosity of
those objects was too high by the difference: up to 0.31 dex at 1450 A, all at
z > 0.5 (found 2026-12-31; checked against the archive flux on indices 464,
408 and 154, with 233 as an unaffected control).  iterate_fit.monochromatic was
corrected the same day and now records the ratio as `product_over_fit`.

WHAT THIS DOES.  Like fix_luminosity_morph_records.py it does not re-derive the
formula.  For every object at manmask 2 or 3 with an adopted (BEST_) record, in
the HST tree and in the IUE tree, it

  1. repeats the adopted fit in memory, with the record's own masks and
     component choice, and REFUSES the object unless the blueshift and EW come
     back equal to the recorded ones (0.05 km/s, 0.005 A): that proves the
     spectrum as fitted here is the one the record was made from;
  2. measures, per window, product_over_fit = median(product flux / flux as
     fitted) over the pixels the two share (iterate_fit.monochromatic does the
     measuring, so the rule lives in one place);
  3. multiplies f_lambda_cgs by it and adds its log10 to logL; sets f_lambda to
     the product-unit value and keeps the fit-unit value as f_lambda_fit.

Nothing else in a record changes: not the fit, the masks, the blueshift, the EW
or the figure.  The values replaced are kept in the record under
"monochromatic_before_units_fix".  Figures are NOT redrawn, so a luminosity
printed on an existing figure is the old one.

Before writing, every record to be changed is copied to
pipeline_output/archive_pre_lumunits_<date>_<time>/<tree>/<folder>/.
Running it again changes nothing (a record that already has product_over_fit is
skipped).
"""
import argparse
import contextlib
import csv
import glob
import io
import json
import os
import shutil
import sys
import time
import warnings

warnings.filterwarnings("ignore")
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = "/Users/gtr/Work/git/HST-Paper"
LEDGER = os.path.join(REPO, "Data", "decisions.csv")
TREES = (("hst", os.path.join(HERE, "pipeline_output", "chosen_visit", "fits"),
          os.path.join(HERE, "pipeline_output", "chosen_visit", "rebin")),
         ("iue", os.path.join(HERE, "iue", "fits"), os.path.join(HERE, "iue", "rebin")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    sys.path.insert(0, REPO); sys.path.insert(0, HERE)
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    with contextlib.redirect_stdout(io.StringIO()):
        import iterate_fit as IF
        from ica.manual_fix_gui import _make_processor
    csv.field_size_limit(10 ** 9)
    mm = {r["folder"][:3]: r["manmask"] for r in csv.DictReader(open(LEDGER))}
    snap = os.path.join(HERE, "pipeline_output", "archive_pre_lumunits_" + time.strftime("%Y%m%d_%H%M"))
    proc, rows, n_done, n_skip, n_refused = {}, [], 0, 0, 0
    for i in sorted(mm):
        if mm[i] not in ("2", "3"):
            continue
        best = None
        for tree, fits_dir, rebin in TREES:
            d = glob.glob(os.path.join(fits_dir, "%s_*" % i))
            # an index can have a second folder left from an earlier choice of
            # visit (018, 046, 054, 090); look for the adopted record in all of them
            best = sorted(b for f in d for b in glob.glob(os.path.join(f, "records", "BEST_*.json")))
            if best:
                break
        if not best:
            print("%s  no adopted record -- skipped" % i); n_skip += 1; continue
        rec = json.load(open(best[0]))
        mono = rec.get("monochromatic") or {}
        if any(isinstance(v, dict) and "product_over_fit" in v for v in mono.values()):
            n_skip += 1; continue                      # already corrected
        o = rec.get("override") or {}
        if rebin not in proc:
            with contextlib.redirect_stdout(io.StringIO()):
                proc[rebin] = _make_processor(rebin)
        comps = o.get("comps_use") if o.get("comps_use") not in (None, "auto") else None
        with contextlib.redirect_stdout(io.StringIO()):
            x = proc[rebin].fit_for_gui(rec["name"], o.get("mask_ranges"), o.get("mask_pixels"), comps,
                                        o.get("unmask_ranges"), o.get("unmask_pixels"))
            new = IF.monochromatic(x, rec["result"]["z"], spec_path=os.path.join(rebin, rec["name"] + ".fits"))
        if abs(x["civ_blue"] - rec["result"]["civ_blue"]) > 0.05 or abs(x["civ_ew"] - rec["result"]["civ_ew"]) > 0.005:
            print("%s  REFUSED: refit %.1f / %.2f, record %.1f / %.2f" % (i, x["civ_blue"], x["civ_ew"],
                  rec["result"]["civ_blue"], rec["result"]["civ_ew"])); n_refused += 1; continue
        before, row = {}, [i, tree, mm[i]]
        for k, v in mono.items():
            if not isinstance(v, dict) or k not in new or "f_lambda" not in v:
                continue
            r = new[k].get("product_over_fit")
            before[k] = {q: v.get(q) for q in ("f_lambda", "f_lambda_cgs", "logL")}
            ok = r is not None and np.isfinite(r) and r > 0
            # the fit-unit median must be the one the record holds, or the ratio does not belong to it
            if ok and v.get("f_lambda") is not None and np.isfinite(v["f_lambda"]) and \
                    abs(new[k]["f_lambda_fit"] / v["f_lambda"] - 1) > 1e-6:
                print("%s  REFUSED window %s: fit-unit median %.6g, record %.6g" % (i, k, new[k]["f_lambda_fit"], v["f_lambda"]))
                ok = False
            v["f_lambda_fit"] = v.get("f_lambda")
            v["product_over_fit"] = float(r) if ok else float("nan")
            if ok:
                v["f_lambda"] = v["f_lambda_fit"] * r
                for q in ("f_lambda_cgs",):
                    if v.get(q) is not None and np.isfinite(v[q]):
                        v[q] = v[q] * r
                if v.get("logL") is not None and np.isfinite(v["logL"]):
                    v["logL"] = v["logL"] + float(np.log10(r))
            elif v.get("logL") is not None and np.isfinite(v["logL"]):
                print("%s  window %s: no pixels to measure the ratio; value left as it was" % (i, k))
            if k in ("1450", "1700"):
                row += [before[k]["logL"], v.get("logL")]
        rec["monochromatic_before_units_fix"] = before
        rec["monochromatic_units_fix"] = ("2026-12-31 sweeps/fix_luminosity_units_records.py: f_lambda_cgs multiplied by "
                                          "product_over_fit and logL raised by its log10; fit, masks, blueshift and EW unchanged")
        rows.append(row)
        if a.apply:
            dst = os.path.join(snap, tree, os.path.basename(os.path.dirname(os.path.dirname(best[0]))))
            os.makedirs(dst, exist_ok=True)
            shutil.copy2(best[0], dst)
            tmp = best[0] + ".tmp"
            json.dump(rec, open(tmp, "w"), indent=1)
            os.replace(tmp, best[0])
        n_done += 1
    d = [(r[0], r[4] - r[3]) for r in rows if len(r) > 4 and r[3] is not None and r[4] is not None and np.isfinite(r[3]) and np.isfinite(r[4])]
    v = np.array([x[1] for x in d])
    print("\n%d records %s, %d skipped (already corrected or no adopted record), %d refused" %
          (n_done, "WRITTEN" if a.apply else "would be written", n_skip, n_refused))
    if len(v):
        print("log L1450 change: median %+.4f, min %+.3f, max %+.3f; beyond 0.05 dex: %d; beyond 0.10 dex: %d"
              % (np.median(v), v.min(), v.max(), (np.abs(v) > 0.05).sum(), (np.abs(v) > 0.10).sum()))
    if a.apply and n_done:
        print("copies of the records as they were: %s" % snap)


if __name__ == "__main__":
    main()
