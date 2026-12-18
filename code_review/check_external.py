"""Check the review copy of Trevor's CIVfunctions.py against the code that runs.

The paper's scripts import CIVfunctions.py, and read data/bestfit.npy and
scalers/scaler_logEW.save, from a clone of
https://github.com/RichardsGroup/CIV_Distance (default ~/Work/git/CIV_Distance).
The reviewed, commented copy is code_review/external/CIVfunctions.py.  This
script checks that:

  1. the clone's CIVfunctions.py has the same code as the review copy
     (syntax trees compared with comments and docstrings removed, as in
     check_comments_only.py);
  2. the two data files have the SHA-256 recorded below, i.e. are the files
     of commit cb2b69f that the review describes;
and prints the scaler's parameters so they can be compared with the review
copy's docstring.

Usage, from the repository root:
    python code_review/check_external.py [path/to/CIV_Distance]
Exit status 1 if anything differs.
"""
import hashlib
import os
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_comments_only import code_only

# SHA-256 of the files at RichardsGroup/CIV_Distance commit cb2b69f
DATA_SHA256 = {
    "data/bestfit.npy":
        "66feeb105ce123472ff4048c467a6d6eb2b6095854efb7a065de2b97b106880b",
    "scalers/scaler_logEW.save":
        "6f316123ebb9c08046b4601cd6d982ad040053962da4d429522d5074b2696e0c",
}
REVIEW_COPY = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "external", "CIVfunctions.py")


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def main():
    repo = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/Work/git/CIV_Distance")
    ok = True

    with open(REVIEW_COPY) as f:
        reviewed = code_only(f.read())
    with open(os.path.join(repo, "CIVfunctions.py")) as f:
        running = code_only(f.read())
    same = reviewed == running
    ok &= same
    print(("same code  " if same else "CHANGED    ") + "CIVfunctions.py")

    for rel, want in DATA_SHA256.items():
        match = sha256(os.path.join(repo, rel)) == want
        ok &= match
        print(("same file  " if match else "CHANGED    ") + rel)

    import joblib
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")      # scikit-learn version warning
        s = joblib.load(os.path.join(repo, "scalers/scaler_logEW.save"))
    print(f"scaler: {type(s).__name__}  data_min_ = {s.data_min_}  data_max_ = {s.data_max_}")
    print(f"        scale_ = {s.scale_}  min_ = {s.min_}")

    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
