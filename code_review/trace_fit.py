"""Record which lines of the pipeline run when one adopted fit is replayed.

Used on 2026-12-18 to decide which functions belong in code review packet A
(the fit and the C IV measurement): a function that never runs when an
adopted fit is remade does not produce a number in the paper.  The result is
code_review/traced_functions.csv.

It runs finalrun/iterate_fit.py exactly as finalrun/replay_fits.py does
(``iterate_fit.py NAME --base RECORD --label LABEL``) under Python's standard
``trace`` module, and saves {file: set of executed line numbers} as a pickle.
Set HSTICA_ITERDIR to a scratch directory so the replay writes nowhere else,
and HSTICA_REBIN to the products the record was fitted on:

    HSTICA_ITERDIR=/tmp/iter \\
    HSTICA_REBIN=.../pipeline_output/chosen_visit/rebin \\
    python code_review/trace_fit.py OUT.pkl "QSO B1011-040_COS" \\
        --base .../067_QSO_B1011-040_COS/records/BEST_iter11_maskfix.json --label trace

Traced objects: index 067 QSO B1011-040 (COS), 308 4C 61.20 (FOS), 059 Mrk 142
(STIS).  The COS and FOS replays reproduced their adopted blueshift and EW
exactly.
"""
import os
import pickle
import runpy
import sys
import trace

#: The working copy of finalrun/, where iterate_fit.py is run from.
FIN = "/Users/gtr/Work/projects/hstica/finalrun"
sys.path.insert(0, FIN)
sys.path.insert(0, "/Users/gtr/Work/git/HST-Paper")
os.chdir(FIN)

out = sys.argv[1]
argv = sys.argv[2:]
# count=1 records how often each line runs; library code (the Python
# installation itself) is ignored, so only our files are counted.
tr = trace.Trace(count=1, trace=0, ignoredirs=[sys.prefix, sys.base_prefix])
sys.argv = [os.path.join(FIN, "iterate_fit.py")] + argv
try:
    tr.runfunc(runpy.run_path, sys.argv[0], run_name="__main__")
except SystemExit:
    pass
counts = tr.results().counts          # {(filename, line number): times run}
keep = {}
for (f, ln), n in counts.items():
    if f.startswith(("/Users/gtr/Work/git/HST-Paper", FIN)):
        keep.setdefault(f, set()).add(ln)
pickle.dump(keep, open(out, "wb"))
