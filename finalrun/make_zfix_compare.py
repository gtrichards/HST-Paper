"""Adopted fit above its latest replay, one figure per object in the review queue.

    python make_zfix_compare.py [--label zfix] [--only-moved]

TOP row, labelled BEFORE, is the previously adopted record (BEST_*, or
REJECT_ALL_* for an exclusion) in pipeline_output/chosen_visit/fits/<folder>/,
shown as the figure saved when it was fitted: the data, redshift and plot
scales are those of that date.  BOTTOM row, labelled NOW, is the replay of that
same record -- same masks and components -- on the current data, written by
the rollout chain as iterNN_<label> in the same folder.  If the object has
already been re-adopted from a fit made on the current data (see
final/adoption_log.csv) the top row shows that fit and says so.  For label zfix (2026-12-06) the replay is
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
import csv
import glob
import json
import os

import pandas as pd

from PIL import Image, ImageDraw

from make_review_compare import PANELS, TARGET_W, MAX_H, PAD, LABEL, _font, crop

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


def build(old_png, new_png, caption, out_path, subtitle, top_label, bottom_label):
    """make_review_compare.build, with each row named on every panel."""
    a, b = Image.open(old_png).convert("RGB"), Image.open(new_png).convert("RGB")
    cuts = [(t, crop(a, xs, ys), crop(b, xs, ys)) for t, xs, ys in PANELS]
    asp = [max(p.width / p.height, q.width / q.height) for _, p, q in cuts]
    h = min(int((TARGET_W - PAD * (len(cuts) + 1)) / sum(asp)),
            (MAX_H - 2 * LABEL - 3 * PAD - 60) // 2)
    cols = [(t, p.resize((int(p.width * h / p.height), h), Image.LANCZOS),
             q.resize((int(q.width * h / q.height), h), Image.LANCZOS)) for t, p, q in cuts]
    W = PAD * (len(cols) + 1) + sum(max(p.width, q.width) for _, p, q in cols)
    canvas = Image.new("RGB", (W, 58 + 2 * (LABEL + h) + 2 * PAD), "white")
    d = ImageDraw.Draw(canvas)
    d.text((PAD, 8), caption, fill="black", font=_font(24))
    d.text((PAD, 36), subtitle, fill="#666666", font=_font(17))
    x = PAD
    for n, (t, p, q) in enumerate(cols):
        y = 58
        last = n == len(cols) - 1      # the widest panel carries the long label
        d.text((x, y), "BEFORE   " + t + ("     " + top_label if last else ""),
               fill="#1f4e79", font=_font(17))
        canvas.paste(p, (x, y + LABEL))
        y2 = y + LABEL + h + PAD
        d.text((x, y2), "NOW   " + t + ("     " + bottom_label if last else ""),
               fill="#7f2704", font=_font(17))
        canvas.paste(q, (x, y2 + LABEL))
        x += max(p.width, q.width) + PAD
    canvas.save(out_path)


def name_overrides():
    """row_num -> the name the paper uses (final/name_overrides.csv)."""
    p = "pipeline_output/final/name_overrides.csv"
    if not os.path.exists(p):
        return {}
    return {int(r["row_num"]): r["name"] for r in csv.DictReader(open(p))}


def fmt(x, f="%.0f"):
    return "--" if x is None or pd.isna(x) else f % x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="zfix")
    ap.add_argument("--only-moved", action="store_true")
    ap.add_argument("--queue", default=QUEUE,
                    help="the list to follow: review_queue.csv (build_review_queue.py) or "
                         "review_list_<label>.csv (build_review_list.py)")
    a = ap.parse_args()
    out = "pipeline_output/final/%s_compare" % a.label
    os.makedirs(out, exist_ok=True)
    q = pd.read_csv(a.queue)
    rows, skipped = [], []
    names = name_overrides()
    for _, r in q.sort_values("rank").iterrows():
        why = "" if pd.isna(r.reasons) else str(r.reasons)
        # a review list carries its own grouping; the November queue is grouped by its reasons
        moved = (int(r["group"]) < 3) if "group" in q.columns else \
            (int(r["index"]) == 70 or "redshift:" in why or "re-staged" in why)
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
        name = names.get(int(r.v22_row), r.name_pub)
        on_current = "_%s" % a.label in os.path.basename(old_png)
        cap = ("rank %d   index %03d   %s   manmask %s     blueshift %s -> %s km/s     "
               "EW %s -> %s A     D_CIV %s -> %s"
               % (r["rank"], r["index"], name, fmt(r.mm, "%d"), fmt(ob), fmt(nb),
                  fmt(oe, "%.1f"), fmt(ne, "%.1f"),
                  fmt(r.D_adopted, "%.3f"), fmt(r.D_latest, "%.3f")))
        sub = ("z %s -> %s (%s km/s)     veto now: %s     %s"
               % (fmt(zo, "%.5f"), fmt(zn, "%.5f"), fmt(dvz, "%+.0f"),
                  "pass" if veto.get("ok") else "REJECT %s px" % veto.get("n_px", "?"),
                  why[:150]))
        top = ("RE-ADOPTED fit, already on current data (%s)" if on_current
               else "previously adopted fit, data as then (%s)") % os.path.basename(old_png)[:-4]
        bottom = "the earlier adopted masks, current data (%s)" % os.path.basename(new_png)[:-4]
        fname = "%s_r%03d_%03d_%s.png" % ("1_moved" if moved else "2_rest", r["rank"], r["index"],
                                         str(r.name_pub).replace("/", "_").replace(" ", "_"))
        build(old_png, new_png, cap, os.path.join(out, fname), sub, top, bottom)
        rows.append(dict(file=fname, rank=r["rank"], index=r["index"], name_pub=r.name_pub, name=name,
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
