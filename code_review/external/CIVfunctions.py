"""REVIEW COPY of Trevor McCaffrey's CIVfunctions.py (C IV distance).

WHERE THE CODE THAT RUNS LIVES
    The paper's scripts do NOT import this file.  They import the original,
    unmodified, from a clone of https://github.com/RichardsGroup/CIV_Distance
    (cited in the paper as CIVDistance) at ~/Work/git/CIV_Distance, commit
    cb2b69f (2021-07-13).  This copy exists only so that it can carry review
    comments without touching Trevor's repository.  The code below is
    identical to that file; only comments and this docstring were added.
    code_review/check_external.py proves it (syntax trees compared with
    comments and docstrings removed) and also checks the SHA-256 of the two
    data files the function reads.  Run that check before you start.

HOW THE PAPER CALLS IT
    Only CIV_distance() is called, always with the defaults step=1,
    logEW=True, perp_dist=False, by paper_figures_v23/civ_distance_ext.py
    (the D_CIV in Table 1 and Figure 6) and make_table1.py / make_table2.py
    (Trevor's unextended value, kept for comparison).  The arguments are
        data_original: (N, 2) array, column 0 = C IV blueshift in km/s
                       (positive = blueshifted), column 1 = log10(EW / A),
                       rest frame;
        fit_original:  data/bestfit.npy, (52920, 2), the same two columns,
                       or that curve with civ_distance_ext's vertical
                       extension stacked on top of it;
        path:          the repository directory, ending in "/".
    So for review purposes the following are NOT on the paper's path and
    need no review: the logEW=False branch (and scalers/scaler_linEW.save),
    the step > 1 branch of ind_projcut, and the perp_dist outputs.

WHAT IT COMPUTES (the paper's definition, Section 2.7)
    1. Scale both axes with a saved scikit-learn MinMaxScaler
       (scalers/scaler_logEW.save).  Its parameters, read 2026-12-18:
           data_min_ = [-1198.42 km/s, 1.0000 dex]
           data_max_ = [ 6374.30 km/s, 2.6783 dex]
       i.e. x_scaled = (x - data_min_) / (data_max_ - data_min_), so one
       scaled unit is 7572.7 km/s of blueshift and 1.678 dex of log EW.
       D_CIV is therefore an arc length in these dimensionless units.
    2. Replace each object by the nearest POINT of the curve (squared
       Euclidean distance in the scaled plane).
    3. Walk along the curve from its first row (the high-EW end), summing
       segment lengths, and stop at the segment whose log-EW range contains
       the projected point's log EW.  Return the mean of the running sum
       before and after that segment.

FACTS A REVIEWER CAN CHECK (measured 2026-12-18 on bestfit.npy)
    * The curve's scaled log EW is strictly decreasing along all 52920 rows
      (no ties), as the walk in step 3 requires.  civ_distance_ext's
      extension keeps this: it is vertical, decreasing from log EW 3.5 to
      just above 2.50.
    * Total length 1.3587 scaled units; median segment 2.9e-5, largest
      segment 1.1e-3.
"""
import numpy as np
import joblib

def project(data, fit, perp_dist=False):
    #Use: Project scattered data (data) onto a line of best fit (fit)
    #Returns: 2-D array of (x,y) locations on the line of your orthogonal projection (and optionally the orthogonal distances from said line)

    #data: 2-D (N by 2) array of your data in some x-y space
    #fit: 2-D (N by 2) array of coordinates along your line of best fit
    #perp_dist: Bool; if True, also return the data points' perpendicular distances from the best-fit curve

    # REVIEW: both arrays arrive here already scaled (CIV_distance step 1),
    # so the distances below are in scaled units, not km/s and dex.

    # REVIEW NOTE: this is the nearest curve POINT (vertex), not the foot of
    # the perpendicular onto the curve's segments.  With 52920 points the
    # difference is at most half a segment along the curve: typically
    # 1.4e-5 scaled units, at most 5.5e-4 (the largest segment), against a
    # curve 1.36 units long.

    locs = [] #this will contain xy locations along the best-fit curve corresponding to each data point's orthogonal projection onto said curve - python list faster than numpy array
    perp_distances = [] #to save perp distances from curve in

    #Loop through each data point and compare with locations along fit
    for scat in data:
        r2 = (scat[0]-fit[:,0])**2 + (scat[1]-fit[:,1])**2      #dist^2 of scat from each point along fit
        # REVIEW: np.argmin returns the FIRST index if two curve points are
        # equally near (equal distances are not expected for real data).
        delta = [fit[np.argmin(r2), 0], fit[np.argmin(r2), 1]]  #save point along fit where dist^2 was minimum
        locs.append(delta)

        # REVIEW: lines from here to the end of the loop compute only the
        # signed perpendicular distance, which the paper does not use
        # (perp_dist=False in every call).
        #Which side of the curve is this data point on?
        if (scat[1] >= fit[np.argmin(r2), 1]):
            side = 1.
        else:
            side = -1.
        perp_distances.append(np.sqrt(r2.min()) * side)

    if perp_dist:
        return np.array(locs), np.array(perp_distances)
    # REVIEW: the paper's path returns here: an (N, 2) array of curve points,
    # in scaled units, one per object and in the same order.
    return np.array(locs)


def CIV_distance(data_original, fit_original, step=1, logEW=True, path="./", perp_dist=False):
    #fit: N-by-2 array containing coordinates of points along best fit line
    #data: N-by-2 [[x,y]] array of data
    #NOTE: This really just caters to this situation (assumes monotonically decreasing fit_original)
    # REVIEW: "monotonically decreasing" means column 1 (log EW) decreases
    # from the first row to the last.  Verified for bestfit.npy (see the
    # module docstring); step 3 below silently drops an object otherwise,
    # which is why civ_distance_ext asserts that no object was dropped.

    #Since we'll be manipulating the input arrays, work with copies
    data = data_original.copy()
    fit = fit_original.copy()

    #1) Scale all the data equally
    # REVIEW: the paper's path is logEW=True.  scaler.transform applies
    # x * scale_ + min_ column by column (MinMaxScaler); the data and the
    # curve get the same transformation, so the projection and the arc
    # length are measured in one common, dimensionless plane.
    # REVIEW NOTE: the scaler was pickled with scikit-learn 0.24.1; newer
    # versions load it with an InconsistentVersionWarning.  The values of
    # scale_ and min_ are what matter: compare them with the module
    # docstring (check_external.py prints them).
    if logEW:
        scaler = joblib.load(path+"scalers/scaler_logEW.save")
        data = scaler.transform(data)
        fit = scaler.transform(fit)
    else:
        # REVIEW: not on the paper's path (logEW=False is never passed).
        fit[:,1] = 10.**fit[:,1] #The saved curve's EW is on a logarithmic scale
        scaler = joblib.load(path+"scalers/scaler_linEW.save")
        data = scaler.transform(data)
        fit = scaler.transform(fit)

    #2) data is now each point's orthogonal projection onto fit
    # REVIEW: with step=1, (fit.shape[0]-1) % 1 == 0, so ind_projcut == 0
    # and the whole curve is used (the "else" branch below).  The trimming
    # (fit[:ind_projcut]) only matters for step > 1, which is never used.
    ind_projcut = -((fit.shape[0]-1)%step)
    if not perp_dist:
        if ind_projcut!=0: data = project(data, fit[:ind_projcut])
        else: data = project(data, fit)
    else:
        if ind_projcut!=0: data, perpendicular_dist = project(data, fit[:ind_projcut], perp_dist=True)
        else: data, perpendicular_dist = project(data, fit, perp_dist=True)

    darr = [] #list to fill with distances along best-fit line for each point

    #3) Loop through each data point- start at tip of line and sum dist traveled until passing data point
    # REVIEW: "tip of line" = row 0 of fit, the high-EW end, where the
    # distance is zero.  For each object:
    #   d  = running arc length (scaled units) from row 0 to row i+step;
    #   dp = the same up to row i.
    # The first segment whose log-EW range [y, yp] contains the projected
    # log EW is taken.  Because the projected point IS a curve vertex, say
    # row k, its log EW equals fit[k,1] exactly, and the test first succeeds
    # on the segment ENDING at row k (i = k-1; for k = 0 it is the first
    # segment).  The value returned, (dp + d)/2, is the midpoint of that
    # segment, i.e. half a segment short of the vertex (row 0 gets half the
    # first segment instead of 0).
    # REVIEW NOTE: that half-segment offset is the same size as the one in
    # project() above (<= 5.5e-4 scaled units, typically 1.4e-5), and
    # negligible.  It is also why an object projecting onto row 0 gets a
    # small positive D_CIV (half the first segment), not exactly 0.
    # REVIEW: only the log-EW coordinate (column 1) is used to locate the
    # point along the curve; this works because log EW decreases strictly
    # along the curve, so each log EW occurs on exactly one segment.
    for scat in data:
        d = 0 #start at beginning of the line
        for i in range(0, fit.shape[0]-step, step):
            xp, x = fit[i,0], fit[i+step,0]
            yp, y = fit[i,1], fit[i+step,1]
            dp = d
            d += np.sqrt((x-xp)**2 + (y-yp)**2)
            if yp >= scat[1] >= y: #if we pass the projected y-coord, save the distance traveled
                darr.append((d+dp)/2) #save the average between dprevious and d
                break
        # REVIEW: if no segment matched, nothing is appended and the output
        # is shorter than the input, silently.  Every caller in this paper
        # asserts the lengths agree.

    if perp_dist:
        return np.array(darr), perpendicular_dist
    # REVIEW: the paper's path returns here: one D_CIV per object, in input
    # order, dimensionless (scaled units).
    return np.array(darr)
