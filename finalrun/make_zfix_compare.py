"""Adopted fit above its latest replay, one figure per object in the review queue.

    python make_zfix_compare.py [--label zfix] [--only-moved]

TOP row is the adopted record (BEST_*, or REJECT_ALL_* for an exclusion) in
pipeline_output/chosen_visit/fits/<folder>/.  BOTTOM row is the replay of that
same record -- same masks and components -- written by the rollout chain as
iterNN_<label> in the same folder.  For label zfix (2026-12-06) the replay is
on products rebuilt at the redshifts of redshift_check/rules_final.json, so a
difference is the sum of every correction since the fit was adopted.

Layout is that of make_review_compare.py: the source figures are cut into
their panels and the two versions stacked on common axes, C IV zoom first.

Reads   pipeline_output/final/review_queue.csv   (build_review_queue.py)
Writes  pipeline_output/final/<label>_compare/*.png and <label>_compare.csv

File names sort into review order:
    1_moved_rRRR_III_name.png   I Zw 1 (index 70), the re-staged objects and
                                every object the redshift stage flagged
    2_rest_rRRR_III_name.png    everything else
RRR is the queue rank and III the pipeline index.  Nothing existing is
overwritten except this script's own output folder.
"""
import argparse
import glob
import json
import os

import pandas as pd

from make_review_compare import build

FITS = "pipeline_output/chosen_visit/fits"
QUEUE = "pipeline_output/final/review_queue.csv"
C_KMS = 299792.458


def record(folder, patterns):
    """(png, record) for the first record matching one of the patterns."""
    for pat in patterns:
        js = sorted(glob.glob(os.path.join(FITS, folder, "records", pat + ".json")))
        if js:
            png = js[-1].replace("/records/", "/")[:-5] + ".png"
            if os.path.exists(png):
                return png, json.load(open(js[-1]))
    return None, None


def fmt(x, f="%.0f"):
    return "--" if x is None or pd.isna(x) else f % x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="zfix")
    ap.add_argument("--only-moved", action="store_true")
    a = ap.parse_args()
    out = "pipeline_output/final/%s_compare" % a.label
    os.makedirs(out, exist_ok=True)
    q = pd.read_csv(QUEUE)
    rows, skipped = [], []
    for _, r in q.sort_values("rank").iterrows():
        why = "" if pd.isna(r.reasons) else str(r.reasons)
        moved = int(r["index"]) == 70 or "redshift:" in why or "re-staged" in why
        if a.only_moved and not moved:
            continue
        old_png, old = record(r.folder, ("BEST_*", "REJECT_ALL_*"))
        new_png, new = record(r.folder, ("iter*_%s" % a.label,))
        if not old_png or not new_png:
            skipped.append((int(r["index"]), r.folder,
                            "no adopted figure" if not old_png else "no %s replay" % a.label))
            continue
        zo, zn = old["result"].get("z"), new["result"].get("z")
        ob, oe = old["result"]["civ_blue"], old["result"]["civ_ew"]
        nb, ne = new["result"]["civ_blue"], new["result"]["civ_ew"]
        dvz = C_KMS * (zn - zo) / (1 + zo) if zo is not None and zn is not None else None
        veto = new.get("civ_subcontinuum") or {}
        cap = ("rank %d   index %03d   %s   manmask %s     blueshift %s -> %s km/s     "
               "EW %s -> %s A     D_CIV %s -> %s"
               % (r["rank"], r["index"], r.name_pub, fmt(r.mm, "%d"), fmt(ob), fmt(nb),
                  fmt(oe, "%.1f"), fmt(ne, "%.1f"),
                  fmt(r.D_adopted, "%.3f"), fmt(r.D_latest, "%.3f")))
        sub = ("TOP adopted (%s)    BOTTOM %s replay, same masks     z %s -> %s (%s km/s)     "
               "veto: %s     %s"
               % (os.path.basename(old_png)[:-4], a.label, fmt(zo, "%.5f"), fmt(zn, "%.5f"),
                  fmt(dvz, "%+.0f"),
                  "pass" if veto.get("ok") else "REJECT %s px" % veto.get("n_px", "?"),
                  why[:110]))
        name = "%s_r%03d_%03d_%s.png" % ("1_moved" if moved else "2_rest", r["rank"], r["index"],
                                         str(r.name_pub).replace("/", "_").replace(" ", "_"))
        build(old_png, new_png, cap, os.path.join(out, name), subtitle=sub)
        rows.append(dict(file=name, rank=r["rank"], index=r["index"], name_pub=r.name_pub,
                         manmask=r.mm, moved=moved, z_adopted=zo, z_replay=zn, dv_z_kms=dvz,
                         blue_adopted=ob, blue_replay=nb, ew_adopted=oe, ew_replay=ne,
                         D_adopted=r.D_adopted, D_replay=r.D_latest,
                         adopted_record=os.path.basename(old_png)[:-4],
                         replay_record=os.path.basename(new_png)[:-4], reasons=why))
    d = pd.DataFrame(rows)
    d.to_csv("pipeline_output/final/%s_compare.csv" % a.label, index=False)
    print("%d figures -> %s   (%d moved, %d rest)"
          % (len(d), out, int(d.moved.sum()), int((~d.moved).sum())))
    for s in skipped:
        print("  skipped  %03d %-40s %s" % s)


if __name__ == "__main__":
    main()
