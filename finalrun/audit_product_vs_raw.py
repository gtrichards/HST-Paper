"""Compare every rebinned product with a plain average of the exposures it was built from.

    python audit_product_vs_raw.py            all products
    python audit_product_vs_raw.py --name "Mrk 1253_COS"

Reads only; changes nothing.

WHY.  rebinning.coadd divides each exposure by its own continuum before
co-adding, and that continuum is estimated only from pixels outside the
emission-line windows (C IV: 1460-1685 A rest).  An exposure or detector
segment lying almost wholly inside a window has no continuum pixels, so its
scale is set by a sliver at its edge or by its own median.  Index 062
(Mrk 1253, COS G160M, z = 0.049) showed the result on 2026-12-07: everything
from C IV redward was 0.38 of its true level relative to the blue continuum,
and the fit could not be made to work.  Separately, index 220 showed one
stripe whose quoted errors were 12 times smaller than its pixel scatter.

WHAT IT MEASURES, per product, in observed-wavelength bins of --bin km/s:

  ratio(bin) = mean product flux / mean raw flux, the raw mean being a plain
               average over the staged exposures as rebinning.read_spec_data
               returns them (the same reader the co-add uses), good pixels only.
               The ratio is divided by its own median, so 1.0 means "the
               product has the shape of the raw data".  Only bins where the
               raw mean is measured to better than --snr are used.

  civ_vs_blue  median ratio over 1500-1600 A rest / median over 1400-1470 A
  civ_vs_red   median ratio over 1500-1600 A rest / median over 1600-1720 A
  step_max     the largest jump in ratio between adjacent usable bins, as a
               factor >= 1, and step_at, its rest wavelength
  r_lo, r_hi   5th and 95th percentile of the ratio over the usable bins
  err_lo, err_hi  5th and 95th percentile over bins of
               (pixel-to-pixel scatter of the product) / (its quoted error).
               Near 1 where the errors describe the noise.  Below 1 is
               expected where the 69 km/s grid oversamples the instrument
               (neighbouring pixels are then correlated); far above 1 means
               the errors are too small.

  edge_step    the largest such jump between adjacent bins that (a) are fed by
               different sets of exposure rows -- a detector-segment or grating
               boundary -- (b) both have raw S/N above --edgesnr and (c) lie at
               1350-1750 A rest; edge_at is its rest wavelength.

HOW TO READ IT.  The product is NOT meant to equal the raw shape: the co-add
morphs the continuum to a reference (Rankine's prescription), so the ratio
varies smoothly with wavelength by design, and civ_vs_blue / civ_vs_red /
r_lo / r_hi are recorded for inspection, not flagged.  The co-add is also a
weighted median, which sits below the mean in low-count data.  What the morph
cannot produce is a jump at a row boundary, and that is the flag.

ROW SUPPORT.  For every exposure row that carries C IV (>= 20 good pixels at
1500-1600 A rest), the number and extent of its good pixels outside the
emission-line windows, and whether it has any blueward of 1500 A and any
redward of 1600 A.  Written to product_vs_raw_rows.csv.

LEVEL CHANGE.  level_change is the red-side over blue-side median ratio across
a row boundary at 1400-1720 A rest, each median over up to --side bins; the
largest departure from 1 is kept, with level_at its wavelength.  This is the
number to judge by: it is the factor by which the product's level shifts
across the boundary relative to the raw data, and a single absorption line
cannot move it.

FLAGS (thresholds are arguments):
  LEVEL       level_change outside 1/--level .. --level
  CIV_ROWS_ONE_SIDED  every row carrying C IV has continuum pixels on one side
                      of the line only, or none: its scale is extrapolated
  SOME_ONE_SIDED      some but not all such rows are one-sided
  EDGE_STEP   edge_step > --step
  ERR_SMALL   err_hi > --errtol

Writes pipeline_output/final/product_vs_raw.csv (one row per product) and
product_vs_raw_bins.csv (every bin), and prints the flagged products.
"""
import argparse
import glob
import os
import sys
import warnings
import io
import contextlib

import numpy as np
import pandas as pd
from astropy.table import Table

warnings.filterwarnings("ignore")
sys.path.insert(0, "/Users/gtr/Work/git/HST-Paper")
from rebinning import read_spec_data as RSD   # noqa: E402
from rebinning import spec_morph              # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REBIN = os.path.join(HERE, "pipeline_output", "chosen_visit", "rebin")
STAGE = os.path.join(HERE, "pipeline_output", "chosen_visit", "stage")
QUEUE = os.path.join(HERE, "pipeline_output", "work_queue.csv")
FINAL = os.path.join(HERE, "pipeline_output", "final")
C = 299792.458


def scatter(x):
    """Pixel-to-pixel noise from first differences (robust)."""
    d = np.diff(x)
    return 1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2.0)


def index_of():
    q = pd.read_csv(QUEUE)
    out = {}
    for _, r in q.iterrows():
        for st in str(r["stems"]).split(";"):
            if st and st != "nan":
                out[st] = int(r["order"])
    return out


def audit(stem, idx, a):
    base, inst = stem.rsplit("_", 1)
    d = os.path.join(STAGE, "%03d_%s" % (idx, inst))
    if not os.path.isdir(d):
        return None, None, "no stage directory"
    t = Table.read(os.path.join(REBIN, stem + ".fits"))
    z = float(np.nanmedian(np.asarray(t["Redshift"], float)))
    pw = np.asarray(t["Rest-frame Wavelength"], float) * (1 + z)
    pf = np.asarray(t["Coadded Flux (Arbitrary Units)"], float)
    pe = np.asarray(t["Coadded Flux Errors"], float)
    pg = np.isfinite(pf) & np.isfinite(pe) & (pe > 0)
    if pg.sum() < 50:
        return None, None, "product has < 50 good pixels"
    with contextlib.redirect_stdout(io.StringIO()):
        W, F, E, M = RSD.read_data_flat(base, d, inst, z)
    # Continuum support of each exposure row that covers C IV: the co-add scales
    # a row by a continuum estimated from its pixels OUTSIDE the emission-line
    # windows (spec_morph.emission_lines2).  A row with few such pixels, all at
    # one edge, has an unreliable scale -- the mechanism behind index 062.
    sup = []
    for i in range(len(W)):
        w = np.asarray(W[i], float)
        g = (np.asarray(M[i]) == 0) & np.isfinite(F[i]) & (w > 0)
        rest = w / (1 + z)
        nciv = int((g & (rest > 1500) & (rest < 1600)).sum())
        if g.sum() < 20 or nciv < 0.3 * (g & (rest > 1400) & (rest < 1700)).sum() or nciv < 20:
            continue
        em = np.asarray(spec_morph.emission_lines2(rest), bool)
        c = g & ~em
        sup.append(dict(stem=stem, index=idx, row=i, rest_lo=float(rest[g].min()), rest_hi=float(rest[g].max()),
                        good_px=int(g.sum()), cont_px=int(c.sum()), cont_frac=float(c.sum()) / g.sum(),
                        cont_A=float(np.ptp(rest[c])) if c.sum() > 1 else 0.0,
                        cont_blue=bool((c & (rest < 1500)).any()), cont_red=bool((c & (rest > 1600)).any())))
    audit.rows_support.extend(sup)
    lo, hi = pw[pg].min(), pw[pg].max()
    nb = int(np.log(hi / lo) / (a.bin / C))
    if nb < 4:
        return None, None, "range too short"
    edges = lo * np.exp(np.arange(nb + 1) * a.bin / C)
    rows = []
    for b in range(nb):
        e0, e1 = edges[b], edges[b + 1]
        k = pg & (pw >= e0) & (pw < e1)
        if k.sum() < 8:
            continue
        vals, npx, ids = [], 0, []
        for i in range(len(W)):
            w = np.asarray(W[i], float)
            g = (np.asarray(M[i]) == 0) & (w >= e0) & (w < e1) & np.isfinite(F[i])
            if g.sum() >= 8:
                f = np.asarray(F[i], float)[g]
                vals.append((f.mean(), scatter(f) / np.sqrt(g.sum())))
                npx += int(g.sum())
                ids.append(str(i))
        if not vals:
            continue
        rm = float(np.mean([v[0] for v in vals]))
        re = float(np.sqrt(np.sum([v[1] ** 2 for v in vals])) / len(vals))
        sc = scatter(pf[k])
        rows.append(dict(stem=stem, index=idx, bin=b, obs_lo=e0, obs_hi=e1,
                         rest_mid=0.5 * (e0 + e1) / (1 + z), n_exp=len(vals), rows=" ".join(ids), raw_px=npx,
                         raw_mean=rm, raw_snr=rm / re if re > 0 else np.nan,
                         prod_mean=float(pf[k].mean()), prod_px=int(k.sum()),
                         err_ratio=sc / float(np.median(pe[k]))))
    if not rows:
        return None, None, "no overlapping bins"
    b = pd.DataFrame(rows)
    b["ratio"] = b.prod_mean / b.raw_mean
    use = (b.raw_snr > a.snr) & (b.raw_mean > 0) & (b.prod_mean > 0)
    if use.sum() < 4:
        return None, b, "fewer than 4 bins above S/N %.0f" % a.snr
    b["ratio"] /= np.median(b.ratio[use])
    u = b[use]

    def med(x0, x1):
        s = u[(u.rest_mid >= x0) & (u.rest_mid < x1)]
        return float(np.median(s.ratio)) if len(s) >= 2 else np.nan

    civ, blue, red = med(1500, 1600), med(1400, 1470), med(1600, 1720)
    r = u.ratio.values
    adj = np.diff(u["bin"].values) == 1                      # adjacent in wavelength, not merely in the table
    jumps = np.where(adj, np.maximum(r[1:] / r[:-1], r[:-1] / r[1:]), 1.0)
    j = int(np.argmax(jumps)) if len(jumps) else 0
    # The 062 signature: a jump between adjacent, well-measured bins, near C IV,
    # where the set of contributing exposure rows changes (a segment or grating
    # boundary).  The morph is smooth and cannot make one.
    rw, rm_, sn = u.rows.values, u.rest_mid.values, u.raw_snr.values
    edge = np.array([adj[i] and rw[i] != rw[i + 1] and min(sn[i], sn[i + 1]) > a.edgesnr
                     and 1350 < rm_[i] < 1750 for i in range(len(jumps))], bool)
    ej = np.where(edge, jumps, 1.0)
    je = int(np.argmax(ej)) if len(ej) else 0
    # LEVEL CHANGE across a row boundary: the median ratio over the (up to)
    # --side usable bins on each side of every place the set of contributing
    # rows changes, at 1400-1720 A rest.  A median over several bins ignores a
    # single absorption line or spike, which the adjacent-bin jump does not.
    bn = u["bin"].values
    lev, lev_at = 1.0, np.nan
    for i in range(len(r) - 1):
        if rw[i] == rw[i + 1] or not (1400 < rm_[i] < 1720):
            continue
        i0, i1 = max(0, i - a.side + 1), min(len(r) - 1, i + a.side)
        L, R = r[i0:i + 1], r[i + 1:i1 + 1]
        if len(L) < 2 or len(R) < 2 or bn[i] - bn[i0] > 2 * a.side or bn[i1] - bn[i + 1] > 2 * a.side:
            continue
        v = float(np.median(R) / np.median(L))
        if abs(np.log(v)) > abs(np.log(lev)):
            lev, lev_at = v, float(0.5 * (rm_[i] + rm_[i + 1]))
    one_sided = [x for x in sup if not (x["cont_blue"] and x["cont_red"])]
    s = dict(stem=stem, index=idx, inst=inst, z=z, n_rows=len(W), n_bins=int(use.sum()),
             civ_rows=len(sup), civ_rows_one_sided=len(one_sided),
             civ_rows_no_cont=sum(1 for x in sup if x["cont_px"] == 0),
             min_cont_frac=min([x["cont_frac"] for x in sup]) if sup else np.nan,
             civ_vs_blue=civ / blue, civ_vs_red=civ / red,
             step_max=float(jumps[j]) if len(jumps) else np.nan,
             step_at=float(0.5 * (u.rest_mid.values[j] + u.rest_mid.values[j + 1])) if len(jumps) else np.nan,
             level_change=lev, level_at=lev_at,
             edge_step=float(ej[je]) if len(ej) else np.nan,
             edge_at=float(0.5 * (rm_[je] + rm_[je + 1])) if len(ej) and ej[je] > 1 else np.nan,
             r_lo=float(np.percentile(r, 5)), r_hi=float(np.percentile(r, 95)),
             err_lo=float(np.percentile(u.err_ratio, 5)), err_hi=float(np.percentile(u.err_ratio, 95)))
    fl = []
    if np.isfinite(s["edge_step"]) and s["edge_step"] > a.step:
        fl.append("EDGE_STEP")
    if not (1 / a.level < lev < a.level):
        fl.append("LEVEL")
    if sup and len(one_sided) == len(sup):
        fl.append("CIV_ROWS_ONE_SIDED")       # every row carrying C IV has continuum on one side only, or none
    elif one_sided:
        fl.append("SOME_ONE_SIDED")
    if s["err_hi"] > a.errtol:
        fl.append("ERR_SMALL")
    s["flags"] = ";".join(fl)
    return s, b, ""


audit.rows_support = []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default=None)
    ap.add_argument("--bin", type=float, default=3000.0, help="bin width, km/s")
    ap.add_argument("--snr", type=float, default=8.0, help="minimum S/N of the raw bin mean")
    ap.add_argument("--edgesnr", type=float, default=15.0, help="minimum raw S/N of both bins at an edge step")
    ap.add_argument("--side", type=int, default=4, help="bins on each side for level_change")
    ap.add_argument("--level", type=float, default=1.15, help="LEVEL tolerance (factor)")
    ap.add_argument("--step", type=float, default=1.25, help="EDGE_STEP tolerance (factor)")
    ap.add_argument("--errtol", type=float, default=3.0, help="ERR_SMALL tolerance")
    a = ap.parse_args()
    idx = index_of()
    stems = sorted(os.path.basename(p)[:-5] for p in glob.glob(os.path.join(REBIN, "*.fits")))
    if a.name:
        stems = [s for s in stems if s == a.name]
    summ, bins, skipped = [], [], []
    for st in stems:
        if st.endswith("_SPLICE") or st not in idx:
            skipped.append((st, "splice or not in work queue"))
            continue
        try:
            s, b, why = audit(st, idx[st], a)
        except Exception as ex:
            s, b, why = None, None, "%s: %s" % (type(ex).__name__, str(ex)[:100])
        if b is not None:
            bins.append(b)
        if s is None:
            skipped.append((st, why))
        else:
            summ.append(s)
            if s["flags"] or a.name:
                print("%03d %-40s rows %d/%d one-sided  civ/blue %5.2f civ/red %5.2f edge step %4.2f at %4.0f  ratio %4.2f-%4.2f  err %4.2f-%5.2f  %s"
                      % (s["index"], st, s["civ_rows_one_sided"], s["civ_rows"], s["civ_vs_blue"], s["civ_vs_red"], s["edge_step"], s["edge_at"],
                         s["r_lo"], s["r_hi"], s["err_lo"], s["err_hi"], s["flags"]), flush=True)
    d = pd.DataFrame(summ)
    if not a.name:
        d.sort_values("index").to_csv(os.path.join(FINAL, "product_vs_raw.csv"), index=False)
        pd.concat(bins).to_csv(os.path.join(FINAL, "product_vs_raw_bins.csv"), index=False)
        pd.DataFrame(audit.rows_support).to_csv(os.path.join(FINAL, "product_vs_raw_rows.csv"), index=False)
    print("\n%d products audited, %d skipped" % (len(d), len(skipped)))
    if len(d):
        for f in ("LEVEL", "EDGE_STEP", "CIV_ROWS_ONE_SIDED", "SOME_ONE_SIDED", "ERR_SMALL"):
            print("  %-18s %d" % (f, int(d["flags"].astype(str).str.contains(f).sum())))
    for s_ in skipped:
        print("  skipped %-44s %s" % s_)


if __name__ == "__main__":
    main()
