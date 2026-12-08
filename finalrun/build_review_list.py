"""The review list after a rebuild: every measured object, adopted fit against its replay.

    python build_review_list.py --label shared --snap pipeline_output/archive_pre_shared_YYYYMMDD_HHMM

One row per object that carries a measurement (manmask 2 or 3 in
HST-Paper/Data/decisions.csv; excluded objects are left out).  It replaces
build_review_queue.py, which compared against the fits adopted in November
and so went stale once fits were re-adopted.

For each object:
  blue_adopted, ew_adopted, D_adopted   the adopted (BEST_) fit, as it stood
                                        when the rebuild began
  blue_latest, ew_latest, D_latest      the same masks replayed on the rebuilt
                                        product (iterNN_<label>)
  product_change   (median over 1500-1600 A) / (median over 1400-1470 A) of the
                   rebuilt product divided by the same for the snapshot
                   product; 1 = the line region did not change relative to the
                   blue continuum.  Blank if the grids differ.
  readopted        date the object was last re-adopted (final/adoption_log.csv)

All four inputs are files on disk:
  final/<label>_diff.csv          the replay ledger (diff_nread.py)
  <snap>/rebin, chosen_visit/rebin   the products before and after
  HST-Paper/Data/decisions.csv    manmask
  final/adoption_log.csv          re-adoptions

GROUPS, which set the order (rank):
  1 data   product_change differs from 1 by more than --tol (default 10%)
  2 fit    not in group 1, and the replay moved by a pixel (69.03 km/s) or
           more in blueshift, or by more than 0.03 in D_CIV, or 10% in EW
  3 same   everything else
Within a group, by the size of the change in D_CIV.

Writes final/review_list_<label>.csv, in the column layout make_zfix_compare.py reads.
"""
import argparse, csv, os
import numpy as np, pandas as pd
from astropy.table import Table
from build_review_queue import dciv, folder_of, FINAL, HERE

LEDGER = "/Users/gtr/Work/git/HST-Paper/Data/decisions.csv"
REBIN = os.path.join(HERE, "pipeline_output", "chosen_visit", "rebin")


def line_over_blue(path):
    t = Table.read(path)
    w = np.asarray(t["Rest-frame Wavelength"], float); f = np.asarray(t["Coadded Flux (Arbitrary Units)"], float)
    e = np.asarray(t["Coadded Flux Errors"], float); g = np.isfinite(f) & (e > 0)
    a, b = g & (w > 1500) & (w < 1600), g & (w > 1400) & (w < 1470)
    return float(np.median(f[a]) / np.median(f[b])) if a.sum() > 20 and b.sum() > 10 else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True); ap.add_argument("--snap", required=True)
    ap.add_argument("--tol", type=float, default=0.10)
    a = ap.parse_args()
    csv.field_size_limit(10 ** 9)
    mm = {int(r["folder"][:3]): int(float(r["manmask"])) for r in csv.DictReader(open(LEDGER)) if r["folder"][:3].isdigit()}
    q = pd.read_csv(os.path.join(HERE, "pipeline_output", "work_queue.csv")).set_index("order")
    d = pd.read_csv(os.path.join(FINAL, "%s_diff.csv" % a.label)).drop_duplicates("spectrum")
    re = {}
    p = os.path.join(FINAL, "adoption_log.csv")
    if os.path.exists(p):
        for r in csv.DictReader(open(p)):
            re[int(r["index"])] = r["when"][:10]
    out = []
    for _, r in d.iterrows():
        i = int(r.order)
        if mm.get(i) not in (2, 3):
            continue
        try:
            pc = line_over_blue(os.path.join(REBIN, r.spectrum + ".fits")) / line_over_blue(os.path.join(a.snap, "rebin", r.spectrum + ".fits"))
        except Exception:
            pc = np.nan
        D0, D1 = dciv(r.blue_before, r.ew_before), dciv(r.blue_after, r.ew_after)
        dD = D1 - D0 if np.isfinite(D0) and np.isfinite(D1) else np.nan
        dq = (r.blue_after - r.blue_before) / 69.03
        dew = (r.ew_after / r.ew_before - 1) if r.ew_before else np.nan
        data = np.isfinite(pc) and abs(pc - 1) > a.tol
        fit = abs(dq) >= 1 or (np.isfinite(dD) and abs(dD) > 0.03) or (np.isfinite(dew) and abs(dew) > 0.10) or not np.isfinite(dD)
        group = 1 if data else (2 if fit else 3)
        why = ["data: line region x%.2f relative to the blue continuum" % pc] if data else []
        if fit:
            why.append("fit: %+.1f px, EW %+.0f%%, dD %+.3f" % (dq, 100 * dew, dD))
        if i in re:
            why.append("re-adopted %s" % re[i])
        out.append(dict(index=i, v22_row=int(q.loc[i, "row_num"]), name_pub=q.loc[i, "name_pub"], folder=folder_of(i), mm=mm[i],
                        blue_adopted=r.blue_before, ew_adopted=r.ew_before, D_adopted=D0,
                        blue_latest=r.blue_after, ew_latest=r.ew_after, D_latest=D1, dD=dD, d_quanta=dq,
                        veto_adopted=r.veto_before, veto_latest=r.veto_after, product_change=pc,
                        readopted=re.get(i, ""), group=group, latest_label=a.label, reasons="; ".join(why)))
    o = pd.DataFrame(out)
    o["key"] = o.dD.abs().fillna(9)
    o = o.sort_values(["group", "key"], ascending=[True, False]).drop(columns="key").reset_index(drop=True)
    o.insert(0, "rank", np.arange(1, len(o) + 1))
    f = os.path.join(FINAL, "review_list_%s.csv" % a.label)
    o.to_csv(f, index=False)
    print("%d measured objects -> %s" % (len(o), f))
    for g, name in ((1, "data changed"), (2, "fit moved, data did not"), (3, "unchanged")):
        print("  group %d  %-24s %d" % (g, name, int((o.group == g).sum())))
    print("  in the ledger at manmask 2/3 but with no replay:", sorted(set(i for i, m in mm.items() if m in (2, 3)) - set(o["index"]))[:40])


if __name__ == "__main__":
    main()
