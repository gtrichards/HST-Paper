"""Move each adopted fit's hand masks to where the masked pixels are now.

    python shift_masks.py                 compute, write the store and the table
    python shift_masks.py --replay LABEL  ... and refit every measured object with
                                          the moved masks as iterNN_LABEL (BEST_ untouched)

WHY.  A hand mask is recorded as rest wavelengths.  It marks pixels of the
spectrum as it was when the mask was drawn, and the replay applies it at the
same numbers whatever has happened to the spectrum since.  Two things have
moved spectra under their masks:

  1. THE PLACEMENT FIX (2026-11-17).  Until then every exposure row that did
     not start at the co-add's bluest pixel was placed one pixel (69.03 km/s)
     too far blue.  The data moved one pixel redward when that was corrected;
     masks drawn before it did not.
  2. REDSHIFT.  The rest wavelength of an observed pixel is lambda_obs/(1+z).
     When z changes, every feature moves in the rest frame and the mask does not.

Both are exact, so the masks are moved by arithmetic rather than redrawn:

  placement   for a mask drawn before the fix, shift it redward by s pixels,
              lambda -> lambda * 10**(0.0001 * s), where s is 0 or 1 and is
              MEASURED for that mask: the product from just before the fix
              (archive_pre_place_*) is compared with the product from just
              after (archive_pre_restage_*, else archive_pre_final_*) over
              +/- --half pixels around the mask, at shifts 0 and 1, and the
              shift with the smaller mean squared difference is taken.  If
              there are too few common pixels there, the object's value over
              1480-1620 A is used.
  redshift    lambda -> lambda * (1 + z_fit) / (1 + z_now), z_fit being the
              redshift recorded in the adopted fit and z_now the product's.

A mask is "drawn before the fix" if its adopted record is dated before
FIX_UTC.  Fits adopted since (the re-adoptions of December) were made on
current data and are left exactly as they are.

Reads   the adopted (BEST_) record of every object at manmask 2 or 3
        (HST-Paper/Data/decisions.csv), the current products, the two snapshots
Writes  pipeline_output/final/maskfix_overrides.json   masks for every such object,
                                                        moved where needed
        pipeline_output/final/mask_shift.csv            what was done to each
Nothing else is changed without --replay.

--tree iue (2026-12-30) does the same for the IUE objects: adopted records in
iue/fits, products in iue/rebin, and it writes iue/maskfix_overrides.json and
iue/mask_shift.csv.  Only the REDSHIFT move applies there.  The snapshots hold no
IUE products, so no placement shift is measured, and none is needed: every IUE
product that has a November copy (iue/rebin_premorph) is identical to the
current one in the observed frame at zero shift (checked 2026-12-30; 3C 120 is
the one whose data differ, and that is not a one-pixel shift).
"""
import argparse
import csv
import glob
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
from astropy.table import Table

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "pipeline_output")
FITS = os.path.join(OUT, "chosen_visit", "fits")
REBIN = os.path.join(OUT, "chosen_visit", "rebin")
FINAL = os.path.join(OUT, "final")
LEDGER = "/Users/gtr/Work/git/HST-Paper/Data/decisions.csv"
PY = sys.executable
FIX_UTC = "2026-11-18T02:56"          # archive_pre_place_20261117_2156, local time, in UTC
STEP = 1e-4                            # one pixel in log10(lambda)
C = 299792.458
KEYS = ("mask_ranges", "mask_pixels", "unmask_ranges", "unmask_pixels")


def snap(pattern):
    d = sorted(glob.glob(os.path.join(OUT, pattern)))
    return os.path.join(d[0], "rebin") if d else None


def spectrum(path):
    t = Table.read(path)
    return (np.asarray(t["Rest-frame Wavelength"], float),
            np.asarray(t["Coadded Flux (Arbitrary Units)"], float),
            float(np.nanmedian(np.asarray(t["Redshift"], float))))


def on_grid(w, f, w0, n):
    """Flux on an n-pixel log grid starting at w0 (NaN where there is none)."""
    x = np.full(n, np.nan)
    i = np.round((np.log10(w) - np.log10(w0)) / STEP).astype(int)
    k = (i >= 0) & (i < n) & np.isfinite(f)
    x[i[k]] = f[k]
    return x


def measured_shift(pre, post, lo, hi):
    """0 or 1: pixels the data between lo and hi moved redward at the fix; None if it cannot be told."""
    n = int(round(np.log10(hi / lo) / STEP)) + 1
    a, b = on_grid(pre[0], pre[1], lo, n), on_grid(post[0], post[1], lo, n)
    score = []
    for s in (0, 1):
        y = np.roll(a, s)
        g = np.isfinite(y) & np.isfinite(b)
        g[:s] = False
        score.append(np.mean((y[g] - b[g]) ** 2) if g.sum() >= 20 else np.nan)
    if not np.isfinite(score).all():
        return None
    return int(np.argmin(score))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", default=None, metavar="LABEL")
    ap.add_argument("--half", type=int, default=40, help="pixels either side of a mask used to measure its placement shift")
    ap.add_argument("--tree", default="hst", choices=["hst", "iue"], help="which set of fits: the HST chosen visits (default) or the IUE objects")
    a = ap.parse_args()
    global FITS, REBIN, FINAL
    pre_dir = snap("archive_pre_place_*")
    post_dirs = [d for d in (snap("archive_pre_restage_*"), snap("archive_pre_final_*")) if d]
    if a.tree == "iue":
        FITS, REBIN, FINAL = (os.path.join(HERE, "iue", x) for x in ("fits", "rebin", ""))
        FINAL = os.path.join(HERE, "iue")
        pre_dir, post_dirs = None, []          # redshift move only; see the docstring
    csv.field_size_limit(10 ** 9)
    mm = {int(r["folder"][:3]): int(float(r["manmask"])) for r in csv.DictReader(open(LEDGER)) if r["folder"][:3].isdigit()}
    store, rows, names = {}, [], []
    for d in sorted(glob.glob(os.path.join(FITS, "[0-9][0-9][0-9]_*"))):
        i = int(os.path.basename(d)[:3])
        best = sorted(glob.glob(os.path.join(d, "records", "BEST_*.json")))
        if mm.get(i) not in (2, 3) or not best:
            continue
        rec = json.load(open(best[0]))
        name, ov = rec["name"], (rec.get("override") or {})
        prod = os.path.join(REBIN, name + ".fits")
        if not os.path.exists(prod):
            continue
        z_fit = rec["result"].get("z")
        z_now = spectrum(prod)[2]
        fz = (1 + z_fit) / (1 + z_now) if z_fit is not None else 1.0
        before = str(rec.get("when_utc", "")) < FIX_UTC
        pre = post = None
        if before and pre_dir and os.path.exists(os.path.join(pre_dir, name + ".fits")):
            for pd_ in post_dirs:
                if os.path.exists(os.path.join(pd_, name + ".fits")):
                    pre, post = spectrum(os.path.join(pre_dir, name + ".fits")), spectrum(os.path.join(pd_, name + ".fits"))
                    break
        s_obj = measured_shift(pre, post, 1480.0, 1620.0) if pre else 0
        s_obj = 0 if s_obj is None else s_obj
        # the snapshots are in the product's redshift frame of that date; the masks are in the fit's
        to_snap = (1 + z_fit) / (1 + pre[2]) if pre and z_fit is not None else 1.0

        def place(lo, hi):
            if not pre:
                return 0
            c = 0.5 * (lo + hi) * to_snap
            w = max(a.half, int(round(np.log10(hi / lo) / STEP)) if hi > lo else 0)
            s = measured_shift(pre, post, c * 10 ** (-STEP * w), c * 10 ** (STEP * w))
            return s_obj if s is None else s

        new, moved_p, n = {}, 0, 0
        for k in KEYS:
            v = ov.get(k) or []
            if not v:
                continue
            if k.endswith("ranges"):
                out = []
                for lo, hi in v:
                    s = place(lo, hi); moved_p += s; n += 1
                    g = 10 ** (STEP * s) * fz
                    out.append([lo * g, hi * g])
            else:
                out = []
                for x in v:
                    s = place(x, x); moved_p += s; n += 1
                    out.append(x * 10 ** (STEP * s) * fz)
            new[k] = out
        if ov.get("comps_use") and ov["comps_use"] != "auto":
            new["forced_components"] = ov["comps_use"]
        if new:
            store[name] = new
        names.append((i, name))
        rows.append(dict(index=i, stem=name, adopted_record=os.path.basename(best[0])[:-5], record_utc=str(rec.get("when_utc", ""))[:16],
                         drawn_before_fix=before, z_fit=z_fit, z_now=z_now,
                         z_shift_px=(C * (z_now - z_fit) / (1 + z_fit) / 69.03 if z_fit is not None else 0.0) * -1.0,
                         placement_px_civ=s_obj, n_masks=n, n_moved_by_placement=moved_p,
                         changed=bool(n and (moved_p or abs(fz - 1) > 1e-7))))
    json.dump(store, open(os.path.join(FINAL, "maskfix_overrides.json"), "w"), indent=1, sort_keys=True)
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(FINAL, "mask_shift.csv"), index=False)
    print("%d measured objects; %d have masks; masks moved in %d (placement in %d, redshift in %d)"
          % (len(t), int((t.n_masks > 0).sum()), int(t.changed.sum()),
             int((t.n_moved_by_placement > 0).sum()), int(((t.n_masks > 0) & (t.z_shift_px.abs() > 1e-3)).sum())))
    print("z_shift_px is the mask's move in pixels, positive = redward")
    if not a.replay:
        return 0
    env = dict(os.environ, PYTHONPATH="/Users/gtr/Work/git/HST-Paper", HSTICA_REBIN=REBIN, HSTICA_ITERDIR=FITS,
               HSTICA_OVERRIDES=os.path.join(FINAL, "maskfix_overrides.json"))
    done = failed = 0
    for i, name in names:
        cmd = [PY, os.path.join(HERE, "iterate_fit.py"), name, "--label", a.replay]
        if name in store:
            cmd += ["--from-store", name]
        r = subprocess.run(cmd, cwd=HERE, env=env, capture_output=True, text=True)
        if r.returncode != 0:
            print("  %03d  %-30s FAILED\n%s" % (i, name[:30], r.stderr[-300:]), flush=True); failed += 1; continue
        line = [l for l in r.stdout.splitlines() if l.strip().startswith("blue=")]
        print("  %03d  %-30s %s" % (i, name[:30], line[-1].strip() if line else "ok"), flush=True); done += 1
    print("\nreplayed %d   failed %d" % (done, failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
