"""
C IV distance, with the best-fit curve optionally extended past its high-EW end.

Trevor McCaffrey's curve (CIV_Distance/data/bestfit.npy) is fitted to SDSS
quasars and stops at log EW = 2.50 (EW = 316 A), blueshift 50 km/s, which is
D_CIV = 0.  Sixteen of our HST objects have higher EW; with the curve as it is
they all project onto that end and get D_CIV = 0, whatever their EW
(Mrk 1310 at 1139 A and Mrk 352 at 321 A come out the same).

With EXTEND_CURVE = True the curve is continued straight up from its end, at
blueshift 50 km/s (over its last 200 points the curve is within 1 degree of
vertical), to log EW = EXT_TOP, at the curve's own point spacing.  Distances
are then measured exactly as before -- Trevor's CIV_distance() on the
lengthened curve -- and the length of the extension is subtracted, so that
D_CIV = 0 stays at the old end of the curve:

  * every object that projects onto the original curve keeps its value
    (checked in civ_distance below);
  * objects beyond the end get D_CIV < 0, measured along the extension in the
    same scaled units.

REVERSIBLE: set EXTEND_CURVE = False to get Trevor's values back everywhere.
civ_distance here is called by make_table1.py (Table 1), make_fig5a_6a.py and
make_fig5b_6b.py (Figure 6), and finalrun/build_review_queue.py (ordering the
review only).  Trevor's repository and curve are not modified.  Table 1's CSV
carries both values (CIV_dist and CIV_dist_trevor).

This implements Section 2.7's C IV distance paragraph (the extension, drawn
dashed in Figure 4).  The distance itself -- projecting each object onto the
curve and measuring arc length along it -- is computed by
CIVfunctions.CIV_distance in Trevor's published repository
(~/Work/git/CIV_Distance; the paper cites it as CIVDistance).  That code is
called here, not copied.  A commented review copy is
code_review/external/CIVfunctions.py (packet A); check_external.py confirms
that it matches the clone imported here.  In outline it (1) scales
both axes with the saved MinMaxScaler, (2) projects each point orthogonally
onto the curve, (3) walks along the curve from its first point, summing
segment lengths in scaled units, and returns, for each point, the mean of the
running sum before and after the segment its projected log EW falls in.

Inputs and units throughout: blueshift in km/s (positive = blueshifted, the
convention of Section 2.7), log EW = log10 of the rest-frame EW in Angstroms.
D_CIV is dimensionless (arc length in the scaled plane).
"""

import os
import sys
import numpy as np

# Trevor's repository: CIVfunctions.py, data/bestfit.npy (the curve),
# scalers/scaler_logEW.save (the axis scaling).  Must end in "/" because the
# paths below are built by string concatenation.
CIVDIST_DIR = os.path.expanduser("~/Work/git/CIV_Distance/")
sys.path.insert(0, CIVDIST_DIR)
from CIVfunctions import CIV_distance

EXTEND_CURVE = True     # False = Trevor's curve unchanged
EXT_TOP = 3.5           # log EW the extension reaches (sample max is 3.06)


def bestfit_curve():
    """Trevor's curve, (blueshift, log EW), from the high-EW end down.

    An (N, 2) array (N = 52920): column 0 blueshift in km/s, column 1 log10
    EW in A.  Row 0 is the high-EW end (blueshift ~50 km/s, log EW 2.50), where
    D_CIV = 0; the last row is the low-EW end (blueshift ~6000 km/s, log EW
    ~1.12).  log EW decreases monotonically along it, which CIV_distance
    relies on.
    """
    return np.load(CIVDIST_DIR + "data/bestfit.npy")


def extension():
    """The vertical extension above the curve's end, top first.

    Returns (points, length): the extension's points (blueshift, log EW) and
    its length in the scaled units D_CIV is measured in.

    The points lie at the blueshift of the curve's end, bf[0, 0] (~50 km/s),
    from log EW = EXT_TOP down to (but not including) the curve's end,
    bf[0, 1] = 2.50, spaced like the curve's own last 200 points.  `length` is
    the arc length, in the scaler's units, from the top point down to the
    curve's first point bf[0] (the join is included, by appending bf[:1]), so
    that subtracting it from a distance measured along [extension + curve]
    puts zero back at bf[0].

    REVIEW NOTE: scalers/scaler_logEW.save is a scikit-learn MinMaxScaler
    pickled with scikit-learn 0.24.1; loading it with a newer version emits
    InconsistentVersionWarning.  MinMaxScaler.transform is x * scale_ + min_,
    so the result is not expected to depend on the version, but the reviewer
    may want to confirm the loaded scale_ and min_ against Trevor's.
    """
    import joblib
    bf = bestfit_curve()
    scaler = joblib.load(CIVDIST_DIR + "scalers/scaler_logEW.save")
    # median spacing in log EW of the curve's first 200 points
    step = np.median(np.abs(np.diff(bf[:200, 1])))          # curve's own spacing
    y = np.arange(EXT_TOP, bf[0, 1], -step)                 # from the top down
    # constant blueshift = that of the curve's end: a vertical line
    pts = np.column_stack([np.full(len(y), bf[0, 0]), y])
    # scale extension + the curve's first point to the units CIV_distance uses,
    # then sum the Euclidean lengths of consecutive segments
    s = scaler.transform(np.vstack([pts, bf[:1]]))
    length = float(np.sum(np.hypot(*np.diff(s, axis=0).T)))
    return pts, length


def civ_distance(blueshift, log_ew):
    """D_CIV for arrays of blueshift (km/s) and log10 EW (A).

    Uses the extended curve when EXTEND_CURVE is True, Trevor's otherwise.

    blueshift: km/s (positive = blueshift); log_ew: log10(EW / A); equal-length
    arrays.  Returns an array of D_CIV, one per object, in the scaled units of
    CIVfunctions.CIV_distance.  With the extension, objects that project onto
    the original curve get exactly Trevor's value (asserted below) and objects
    beyond its high-EW end get D_CIV < 0.
    """
    data = np.column_stack([blueshift, log_ew])
    bf = bestfit_curve()
    d_trevor = CIV_distance(data, bf, path=CIVDIST_DIR)
    assert len(d_trevor) == len(data), "CIV_distance dropped a point"
    if not EXTEND_CURVE:
        return d_trevor
    pts, length = extension()
    # same measurement along [extension, then Trevor's curve]; the walk now
    # starts at the top of the extension
    d = CIV_distance(data, np.vstack([pts, bf]), path=CIVDIST_DIR)
    assert len(d) == len(data), "CIV_distance dropped a point"
    # shift the zero back to the end of Trevor's curve
    d = d - length
    # objects on the original curve must keep Trevor's value.  Objects that
    # project onto the curve's very end get d_trevor ~ 0 there, so they are
    # excluded from the comparison (> 1e-3) -- those are the ones the
    # extension exists to separate.
    on_curve = d_trevor > 1e-3
    assert np.allclose(d[on_curve], d_trevor[on_curve], atol=2e-4), \
        "extension changed a value on the original curve"
    return d
