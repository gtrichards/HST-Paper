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

BESTOLD.  When a fit is adopted, the FIGURE of the fit it replaces is also
copied to BESTOLD_<its name>.png in the same folder, so the old and the new
adopted figures sit together in a file listing and can be flipped between.
It is a copy of the figure only: the replaced fit's own figure and record stay
under their plain names, no record is called BESTOLD, and no script reads the
copy.  A folder holds one BESTOLD at a time -- the fit replaced by the most
recent adoption.  `adopt_iteration.py --backfill` makes the copies for
adoptions already in the log.

--tree iue (2026-12-30) does the same in iue/fits/<INDEX>_*/ for the IUE
objects; the adoption is logged in the same file, where the folder name
(..._IUE) shows which set it belongs to.

Every adoption is appended to pipeline_output/final/adoption_log.csv with the
old and new record names and their blueshift and EW, so the list of what was
changed in a review, by whom and why, can be rebuilt from that file.
Run only on GTR's say for the object named.
"""
import argparse
import csv
import filecmp
import glob
import json
import os
import shutil
import time

FITS = "pipeline_output/chosen_visit/fits"
LOG = "pipeline_output/final/adoption_log.csv"
PREFIXES = ("BEST_", "REJECT_ALL_")


def mark_old(d, old_plain, dry=False):
    """Copy the replaced fit's figure to BESTOLD_<name>.png, dropping any earlier BESTOLD."""
    src = os.path.join(d, old_plain + ".png")
    if not os.path.exists(src):
        print("no figure %s: BESTOLD not written" % os.path.relpath(src, d))
        return
    dst = os.path.join(d, "BESTOLD_" + old_plain + ".png")
    for f in glob.glob(os.path.join(d, "BESTOLD_*.png")):
        if f != dst:
            print("earlier %s removed (a copy)" % os.path.basename(f))
            if not dry:
                os.remove(f)
    print("%s  copied to  %s" % (old_plain + ".png", os.path.basename(dst)))
    if not dry:
        shutil.copy2(src, dst)


def backfill(dry=False):
    """BESTOLD for the most recent adoption of each index already in the log."""
    last = {}
    for r in csv.DictReader(open(LOG)):
        last[int(r["index"])] = r
    for i, r in sorted(last.items()):
        if not r["new_record"].startswith("BEST_") or not r["old_record"]:
            continue                      # an exclusion, or nothing was replaced
        plain = r["old_record"]
        for p in PREFIXES:
            if plain.startswith(p):
                plain = plain[len(p):]
        print("%03d:" % i, end=" ")
        mark_old(os.path.join(FITS, r["folder"]), plain, dry)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("index", type=int, nargs="?")
    ap.add_argument("iter", type=int, nargs="?")
    ap.add_argument("--backfill", action="store_true",
                    help="write BESTOLD_ figures for the adoptions already in the log, then stop")
    ap.add_argument("--note", default="")
    ap.add_argument("--reject", action="store_true",
                    help="mark ITER as REJECT_ALL_ (object excluded) instead of BEST_")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--tree", default="hst", choices=["hst", "iue"],
                    help="which set of fits: the HST chosen visits (default) or the IUE objects (iue/fits)")
    a = ap.parse_args()
    global FITS
    if a.tree == "iue":
        FITS = "iue/fits"
    if a.backfill:
        return backfill(a.dry_run)
    if a.index is None or a.iter is None:
        ap.error("INDEX and ITER are required")
    folders = glob.glob(os.path.join(FITS, "%03d_*" % a.index))
    if len(folders) > 1:
        # An index can have a second folder left from an earlier choice of
        # visit (018, 046, 054, 090).  The object's fits are in the one that
        # holds its adopted record.
        held = [f for f in folders
                if glob.glob(os.path.join(f, "records", "BEST_*.json"))
                or glob.glob(os.path.join(f, "records", "REJECT_ALL_*.json"))]
        if len(held) == 1:
            folders = held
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
    # Some folders hold the adopted fit twice, as BEST_x and as an identical
    # plain x (67 of them on 2026-12-08).  Un-prefixing BEST_x would then land
    # on an existing file: if the two are byte-identical the prefixed copy is
    # simply removed, which leaves exactly what a rename would; if they differ,
    # stop, because something would be lost.
    dup = set()
    for src, dst in moves:
        if os.path.exists(dst) and dst not in {s_ for s_, _ in moves}:
            if filecmp.cmp(src, dst, shallow=False):
                dup.add(src)
            else:
                raise SystemExit("would overwrite %s (differs from %s)" % (dst, src))
    for src, dst in moves:
        if src in dup:
            print("%s  is identical to the existing  %s : prefixed copy removed"
                  % (os.path.relpath(src, d), os.path.relpath(dst, d)))
            if not a.dry_run:
                os.remove(src)
            continue
        print("%s  ->  %s" % (os.path.relpath(src, d), os.path.relpath(dst, d)))
        if not a.dry_run:
            os.rename(src, dst)
    if old and not a.reject:
        mark_old(d, plain, a.dry_run)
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
