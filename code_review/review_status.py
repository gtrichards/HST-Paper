"""Which files have been reviewed, and has any of them changed since?

Reads code_review/manifest.csv (what must be reviewed) and
code_review/review_log.csv (what has been).  For every manifest file it prints
one of:

    not reviewed        no entry in review_log.csv
    reviewed            unchanged since the commit the reviewer read
    reviewed, comments  changed since, but only in comments/docstrings
                        (check_comments_only.py) -- no re-review needed
    RE-REVIEW           the code has changed since the commit the reviewer read
and then warns if Trevor's external CIV_Distance code no longer matches its
reviewed copy (check_external.py).

Run from the repository root:
    python code_review/review_status.py            # packet A only
    python code_review/review_status.py --all      # every packet
"""
import argparse
import csv
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_comments_only import code_only

HERE = os.path.dirname(os.path.abspath(__file__))


def git_show(rev, path):
    """The text of `path` at commit `rev`, or None if it did not exist there."""
    r = subprocess.run(["git", "show", "%s:%s" % (rev, path)], capture_output=True, text=True)
    return r.stdout if r.returncode == 0 else None


def status(path, rev):
    """Compare the working-tree file with the version the reviewer read."""
    then = git_show(rev, path)
    if then is None:
        return "?? (not in %s)" % rev
    now = open(path).read()
    if now == then:
        return "reviewed"
    return "reviewed, comments" if code_only(now) == code_only(then) else "RE-REVIEW"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--all", action="store_true", help="every packet, not only packet A")
    a = ap.parse_args()
    manifest = list(csv.DictReader(open(os.path.join(HERE, "manifest.csv"))))
    log = list(csv.DictReader(open(os.path.join(HERE, "review_log.csv"))))
    # latest review of each file (the log is appended to in date order)
    last = {}
    for row in log:
        last[row["file"]] = row
    for m in manifest:
        if not a.all and m["packet"] != "A":
            continue
        f = m["file"]
        if not os.path.isfile(f):            # directories, globs and notes
            print("%-2s %-45s %s" % (m["packet"], f, m["status"]))
            continue
        if f in last:
            r = last[f]
            s = "%-20s %s %s (%s)" % (status(f, r["commit_reviewed"]), r["reviewer"], r["date"], r["commit_reviewed"])
        else:
            s = "not reviewed"
        print("%-2s %-45s %s" % (m["packet"], f, s))

    # Trevor's CIVfunctions.py runs from an external clone, not from the
    # review copy in code_review/external/: check that the two still agree.
    r = subprocess.run([sys.executable, os.path.join(HERE, "check_external.py")],
                       capture_output=True, text=True)
    if r.returncode != 0:
        print("\nWARNING: the CIV_Distance code or data that runs differs from "
              "the reviewed copy:\n" + r.stdout + r.stderr)


if __name__ == "__main__":
    main()
