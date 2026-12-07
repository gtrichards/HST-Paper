"""Adopt one fit iteration as an object's BEST_, and log it.

    python adopt_iteration.py INDEX ITER [--note "why"] [--dry-run]
    python adopt_iteration.py 70 41 --note "GTR 2026-12-07: likes iter41 best"
    python adopt_iteration.py 220 7 --reject --note "GTR 2026-12-07: manmask 0"

In pipeline_output/chosen_visit/fits/<INDEX>_*/ the adopted fit is the one
whose figure and record carry the prefix BEST_.  This moves that prefix: the
current BEST_ (or REJECT_ALL_) figure and record go back to their plain
iterNN_ names, and iteration ITER gets the prefix.  Nothing is deleted and no
fit is rerun, so the step is undone by running it again with the old number.

With --reject the chosen iteration gets the prefix REJECT_ALL_ instead: the
object is excluded (manmask 0 in Data/decisions.csv, which is edited separately)
and this fit is the one kept on show for the exclusion.  ITER may be the
currently adopted one.

Every adoption is appended to pipeline_output/final/adoption_log.csv with the
old and new record names and their blueshift and EW, so the list of what was
changed in a review, by whom and why, can be rebuilt from that file.
Run only on GTR's say for the object named.
"""
import argparse
import csv
import glob
import json
import os
import time

FITS = "pipeline_output/chosen_visit/fits"
LOG = "pipeline_output/final/adoption_log.csv"
PREFIXES = ("BEST_", "REJECT_ALL_")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("index", type=int)
    ap.add_argument("iter", type=int)
    ap.add_argument("--note", default="")
    ap.add_argument("--reject", action="store_true",
                    help="mark ITER as REJECT_ALL_ (object excluded) instead of BEST_")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    folders = glob.glob(os.path.join(FITS, "%03d_*" % a.index))
    if len(folders) != 1:
        raise SystemExit("index %03d: expected one folder, found %s" % (a.index, folders))
    d = folders[0]
    prefix = "REJECT_ALL_" if a.reject else "BEST_"
    new = [f for p in ("",) + PREFIXES
           for f in glob.glob(os.path.join(d, "records", "%siter%02d_*.json" % (p, a.iter)))]
    if len(new) != 1:
        raise SystemExit("iteration %02d: expected one record, found %s" % (a.iter, new))
    new_file_tag = os.path.basename(new[0])[:-5]          # as it is on disk now
    new_tag = new_file_tag
    for p in PREFIXES:
        if new_tag.startswith(p):
            new_tag = new_tag[len(p):]
    if new_file_tag == prefix + new_tag:
        raise SystemExit("%s already carries %s" % (new_tag, prefix))
    if not os.path.exists(os.path.join(d, new_file_tag + ".png")):
        raise SystemExit("no figure for %s" % new_file_tag)
    new_res = json.load(open(new[0]))["result"]
    old = [f for p in PREFIXES for f in glob.glob(os.path.join(d, "records", p + "*.json"))]
    if len(old) > 1:
        raise SystemExit("more than one adopted record: %s" % old)
    moves, old_tag, old_res = [], "", {}
    if old:
        old_tag = os.path.basename(old[0])[:-5]
        old_res = json.load(open(old[0]))["result"]
        plain = old_tag
        for p in PREFIXES:
            if plain.startswith(p):
                plain = plain[len(p):]
        for sub, ext in (("records", ".json"), ("", ".png")):
            src = os.path.join(d, sub, old_tag + ext)
            if os.path.exists(src):
                moves.append((src, os.path.join(d, sub, plain + ext)))
    for sub, ext in (("records", ".json"), ("", ".png")):
        moves.append((os.path.join(d, sub, new_tag + ext),
                      os.path.join(d, sub, prefix + new_tag + ext)))
    for src, dst in moves:
        if os.path.exists(dst) and dst not in {s_ for s_, _ in moves}:
            raise SystemExit("would overwrite %s" % dst)
    for src, dst in moves:
        print("%s  ->  %s" % (os.path.relpath(src, d), os.path.relpath(dst, d)))
        if not a.dry_run:
            os.rename(src, dst)
    if a.dry_run:
        return
    first = not os.path.exists(LOG)
    with open(LOG, "a", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        if first:
            w.writerow(["when", "index", "folder", "old_record", "new_record", "blue_old",
                        "blue_new", "ew_old", "ew_new", "z_old", "z_new", "note"])
        w.writerow([time.strftime("%Y-%m-%dT%H:%M:%S"), a.index, os.path.basename(d),
                    old_tag, prefix + new_tag, old_res.get("civ_blue", ""),
                    new_res["civ_blue"], old_res.get("civ_ew", ""), new_res["civ_ew"],
                    old_res.get("z", ""), new_res.get("z", ""), a.note])
    print("%s%s for index %03d; logged in %s" % (prefix, new_tag, a.index, LOG))


if __name__ == "__main__":
    main()
