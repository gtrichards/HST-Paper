"""What to look at next in the review.

    python review_next.py [--list pipeline_output/final/review_list_maskfix.csv] [-n 10]

Reads the review list and final/adoption_log.csv.  An object counts as decided
once it appears in the adoption log (adopted or excluded).  Prints how many are
decided in each group and the next undecided objects in list order, each with
its index, name and comparison figure.

    python review_next.py --tidy

also moves the comparison figures of decided objects into a done/ subfolder of
the figure folder, so that the folder shows only what is left to decide.  It
moves files and deletes nothing; move one back by hand to undo.
"""
import argparse, csv, glob, os, shutil
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
FINAL = os.path.join(HERE, "pipeline_output", "final")
GROUPS = {1: "data changed", 2: "fit moved, data did not", 3: "moved less than thresholds"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", default=os.path.join(FINAL, "review_list_maskfix.csv"))
    ap.add_argument("-n", type=int, default=10)
    ap.add_argument("--tidy", action="store_true", help="move decided objects' figures into <figures>/done/")
    a = ap.parse_args()
    o = pd.read_csv(a.list)
    label = str(o.latest_label.iloc[0])
    done = {}
    for r in csv.DictReader(open(os.path.join(FINAL, "adoption_log.csv"))):
        done[int(r["index"])] = (r["when"][:10], r["new_record"])
        # an adoption that was withdrawn (its log note says UNDOING) puts the
        # object back in the list: index 352, adopted by mistake on 2026-12-16
        if "UNDOING" in str(r.get("note", "")):
            done.pop(int(r["index"]), None)
    o["decided"] = [i in done for i in o["index"]]
    if a.tidy:
        figs = os.path.join(FINAL, "%s_compare" % label)
        os.makedirs(os.path.join(figs, "done"), exist_ok=True)
        moved = 0
        for _, r in o[o.decided].iterrows():
            for f in glob.glob(os.path.join(figs, "*_r%03d_%03d_*" % (r["rank"], r["index"]))):
                shutil.move(f, os.path.join(figs, "done", os.path.basename(f)))
                moved += 1
        print("moved %d figure(s) of decided objects to %s/done/" % (moved, os.path.basename(figs)))
    for g, name in GROUPS.items():
        k = o.group == g
        print("group %d  %-26s %3d decided of %3d" % (g, name, int((k & o.decided).sum()), int(k.sum())))
    todo = o[~o.decided].head(a.n)
    print("\nnext, in list order (INDEX is the number to give):")
    print("  INDEX  name                       group  adopted -> replay (km/s)      EW adopted -> replay (A)   figure")
    for _, r in todo.iterrows():
        f = glob.glob(os.path.join(FINAL, "%s_compare" % label, "*_r%03d_%03d_*" % (r["rank"], r["index"])))
        print("  %03d    %-26s %d      %8.0f -> %-8.0f        %7.1f -> %-7.1f       %s"
              % (r["index"], str(r.name_pub)[:26], r.group, r.blue_adopted, r.blue_latest, r.ew_adopted, r.ew_latest,
                 os.path.basename(f[0]) if f else "(no figure)"))
    if len(todo):
        r = todo.iloc[0]
        f = glob.glob(os.path.join(FINAL, "%s_compare" % label, "*_r%03d_%03d_*" % (r["rank"], r["index"])))
        if f:
            print('\nopen "%s"' % f[0])


if __name__ == "__main__":
    main()
