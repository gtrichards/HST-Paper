"""Write the fit GTR saved in the fitter as a new iteration, and report how firm it is.

    python review_fit.py INDEX [--label gtr_maskfix] [--store pipeline_output/final/review_overrides.json]

One step of the review, the same every time:
  1. read the object's entry in the fitter's store and say how it differs from
     the adopted (BEST_) record;
  2. refit with exactly that entry through iterate_fit.py, writing
     iterNN_<label> beside the untouched BEST_;
  3. refit, without writing anything, under each component set (automatic,
     low, mod, high) with the saved masks, with the adopted masks and with none;
  4. compare the saved fit's reconstruction with the unmasked data in Si IV,
     C IV, He II and the 1445-1465 A continuum window;
  5. for the saved masks, say how well EACH component set fits the line: the
     mean residual (data minus reconstruction, in units of its own error) in
     the blue wing, 1500 A to line centre, and in the red wing, line centre to
     1600 A.  A set that leaves residuals of opposite sign in the two wings has
     put the line in the wrong place, and its blueshift is not another vote
     (GTR on index 217, 2026-12-12: "clearly wrong, not just another vote to
     consider").
Nothing is adopted; use adopt_iteration.py for that.
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import warnings

warnings.filterwarnings("ignore")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FITS = os.path.join(HERE, "pipeline_output", "chosen_visit", "fits")
REBIN = os.path.join(HERE, "pipeline_output", "chosen_visit", "rebin")
REPO = "/Users/gtr/Work/git/HST-Paper"
KEYS = ("mask_ranges", "mask_pixels", "unmask_ranges", "unmask_pixels")


def brief(o):
    return ", ".join("%d %s" % (len(o.get(k) or []), k) for k in KEYS if o.get(k)) + \
        ("; comps %s" % (o.get("forced_components") or o.get("comps_use") or "auto"))


def scatter(x):
    d = np.diff(x)
    return 1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("index", type=int)
    ap.add_argument("--label", default="gtr_maskfix")
    ap.add_argument("--store", default=os.path.join(HERE, "pipeline_output", "final", "review_overrides.json"))
    a = ap.parse_args()
    d = glob.glob(os.path.join(FITS, "%03d_*" % a.index))[0]
    best = sorted(glob.glob(os.path.join(d, "records", "BEST_*.json")) or glob.glob(os.path.join(d, "records", "REJECT_ALL_*.json")))
    rec = json.load(open(best[0]))
    name, ov = rec["name"], (rec.get("override") or {})
    st = json.load(open(a.store)).get(name, {})
    print("%03d  %s" % (a.index, name))
    print("  adopted  %s: blue %.1f, EW %.2f   [%s]" % (os.path.basename(best[0])[:-5], rec["result"]["civ_blue"], rec["result"]["civ_ew"], brief(ov)))
    print("  saved    [%s]" % brief(st))
    same = all((ov.get(k) or []) == (st.get(k) or []) for k in KEYS) and \
        (ov.get("comps_use") or None) == (st.get("forced_components") or None)
    if same:
        print("  THE SAVED ENTRY IS IDENTICAL TO THE ADOPTED FIT'S MASKS -- nothing new was saved for this object.")
    env = dict(os.environ, PYTHONPATH=REPO, HSTICA_REBIN=REBIN, HSTICA_ITERDIR=FITS, HSTICA_OVERRIDES=a.store)
    cmd = [sys.executable, os.path.join(HERE, "iterate_fit.py"), name, "--label", a.label]
    if st:
        cmd += ["--from-store", name]
    r = subprocess.run(cmd, cwd=HERE, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit("iterate_fit failed:\n" + r.stderr[-600:])
    keep = [l for l in r.stdout.splitlines() if l.startswith(name) or l.strip().startswith(("residual", "masks:", "C IV", "blue=", "***", "log L", "->"))]
    print("\n".join("  " + l.strip() for l in keep))

    sys.path.insert(0, REPO)
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        from ica.manual_fix_gui import _make_processor
        p = _make_processor(REBIN)

    def fit(o, c):
        with contextlib.redirect_stdout(io.StringIO()):
            return p.fit_for_gui(name, o.get("mask_ranges"), o.get("mask_pixels"), c, o.get("unmask_ranges"), o.get("unmask_pixels"))

    wings = []
    print("\n  blueshift (km/s) / EW (A) under each component set:")
    print("  %-22s %-16s %-16s %-16s %-16s" % ("masks", "automatic", "low", "mod", "high"))
    res = None
    for lab, o in (("saved", st), ("adopted", ov), ("none", {})):
        cells = []
        for c in (None, "low", "mod", "high"):
            try:
                x = fit(o, c)
                cells.append("%7.1f /%7.1f" % (x["civ_blue"], x["civ_ew"]))
                if lab == "saved" and c is not None:
                    w_, f_, e_, m_ = x["wave_arb"], x["flux_arb"], x["errs_arb"], x["mask_arb"]
                    md = np.interp(w_, x["wave_ica"], x["flux_ica"])
                    ok = np.isfinite(f_) & (e_ > 0) & (m_ == 0)
                    row = [c]
                    for a0, b0 in ((1500.0, 1549.48), (1549.48, 1600.0), (1250.0, 1700.0)):
                        k_ = ok & (w_ > a0) & (w_ < b0)
                        if k_.sum() < 8:
                            row += [np.nan, np.nan]; continue
                        rr_ = f_[k_] - md[k_]; s_ = scatter(f_[k_])
                        row += [rr_.mean() / (s_ / np.sqrt(k_.sum())), np.std(rr_) / s_]
                    wings.append(row)
                # the line check below is made on the fit as saved: its forced
                # component set if it has one, the automatic choice otherwise
                if lab == "saved" and c == (st.get("forced_components") or None):
                    res = x
            except Exception as ex:
                cells.append("failed")
        print("  %-22s %-16s %-16s %-16s %-16s" % (lab, *cells))
    if wings:
        print("\n  how each component set fits the line, saved masks (mean residual in sigma; + = data above the reconstruction):")
        print("  %-6s %10s %10s   %s" % ("set", "blue wing", "red wing", "residual scatter / pixel noise, 1250-1700 A"))
        for c, b1, _, r1, _, _, a2 in wings:
            flag = "   <- opposite signs: line misplaced" if np.isfinite(b1) and np.isfinite(r1) and b1 * r1 < 0 and min(abs(b1), abs(r1)) > 2.5 else ""
            print("  %-6s %+10.1f %+10.1f   %.2f%s" % (c, b1, r1, a2, flag))
    if res is None:
        return
    w, f, e, m = res["wave_arb"], res["flux_arb"], res["errs_arb"], res["mask_arb"]
    mod = np.interp(w, res["wave_ica"], res["flux_ica"])
    g = np.isfinite(f) & (e > 0) & (m == 0)
    print("\n  saved fit against the unmasked data:")
    print("  %-24s %5s  %10s  %-18s %s" % ("region", "px", "model/data", "mean residual", "residual scatter / pixel noise"))
    for lab, lo, hi in (("Si IV 1380-1420", 1380, 1420), ("continuum 1445-1465", 1445, 1465), ("C IV 1500-1600", 1500, 1600),
                        ("He II 1625-1655", 1625, 1655), ("C III] 1880-1930", 1880, 1930)):
        k = g & (w > lo) & (w < hi)
        if k.sum() < 8:
            print("  %-24s %5d  (not covered)" % (lab, k.sum())); continue
        rr = f[k] - mod[k]; s = scatter(f[k])
        print("  %-24s %5d  %10.2f  %+.2f +/- %.2f      %.2f" % (lab, k.sum(), mod[k].mean() / f[k].mean(), rr.mean(), s / np.sqrt(k.sum()), np.std(rr) / s))


if __name__ == "__main__":
    main()
