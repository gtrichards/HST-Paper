# Code review: every line that produces a number in the paper

This paper's code was written with an AI assistant (Claude).  Every line that
produces a number in the paper must therefore be read and checked by a person
before submission.  This folder organises that review.

## What to review

`manifest.csv` lists the files, grouped in packets by the part of the paper
they implement:

| Packet | What | Paper | Status |
|---|---|---|---|
| A | ICA fit, C IV measurement, luminosity, C IV distance | §2.6–2.8 | **ready now** |
| B | Systemic-redshift rules | §2.5 | after GTR has read §2.5 |
| C | Retrieval from MAST and SDSS | §2.1–2.2 | after GTR has read §2.2 |
| D | Choice of exposures, reduction, co-addition | §2.3–2.4 | wait: still changing |
| E | Tables, figures, the MAST query | — | wait: rebuilt after the fit review |
| X | Exploratory and diagnostic scripts | — | not reviewed: no paper number comes from them |

Packet A includes Trevor McCaffrey's `CIVfunctions.py` (the C IV distance;
github.com/RichardsGroup/CIV_Distance, cited as CIVDistance).  The paper's
scripts import it from a clone of that repository, unmodified; the file to
read is the commented review copy `code_review/external/CIVfunctions.py`.
First run `python code_review/check_external.py`: it confirms that the review
copy has the same code as the clone, and that the curve and scaler files are
the ones the review describes (commit cb2b69f).

Within packet A, `traced_functions.csv` says which functions actually run when
an adopted fit is remade (traced on three objects with `trace_fit.py`; the COS
and FOS replays reproduced the adopted blueshift and EW exactly).  Functions
marked `no` are not part of the measurement and carry a docstring line saying
so; they need no review.

## How to review a file

1. Read the paper section the manifest names (`section2_draft2.tex` on Overleaf).
2. Note the commit you are reading: `git rev-parse --short HEAD`.
3. Read every line of every function marked `yes`.  Check:
   - that the code does what the paper says, and what its own comments say;
   - units and frames at each step (rest or observed wavelength; fit units or
     erg s⁻¹ cm⁻² Å⁻¹), and constants against their sources (Rankine et al.
     2020; Fitzpatrick 1999; Schlafly & Finkbeiner 2011);
   - array indexing, window edges (inclusive or exclusive), off-by-one errors,
     masks applied the right way round, NaNs;
   - anything you cannot follow from the comments: that is a finding too.
4. Comments beginning `REVIEW NOTE:` mark known questions.  Check them first
   and say whether you agree.
5. **Do not edit the code.**  Write your findings down (file, line, what is
   wrong or unclear) and send them to GTR.
6. Add one row to `review_log.csv`:
   `file,functions,reviewer,commit_reviewed,date,verdict,notes`
   with `functions` = `all` or a list, and `verdict` = `ok` or `issues`.

## Keeping the review valid

`python code_review/review_status.py` lists every packet-A file as *not
reviewed*, *reviewed*, *reviewed, comments* (changed since, but only in
comments) or **RE-REVIEW** (the code has changed since the reviewed commit).
The test is `check_comments_only.py`, which compares Python's parsed syntax
tree with comments and docstrings removed; it is also how the commenting pass
of 2026-12-18 was shown to leave the code unchanged.

Run both from the repository root with the project's Python environment.
