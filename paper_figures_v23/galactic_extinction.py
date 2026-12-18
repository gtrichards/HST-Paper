"""
Galactic extinction for the 1450 A luminosity.

GTR, 2026-11-19: correct L1450 for Galactic extinction.  The C IV
measurements need no correction -- every spectrum is reshaped to a common
continuum before the ICA fit, which removes the smooth wavelength dependence
extinction imposes -- but the luminosity is read in physical units and is
lowered by it.  So the correction is applied to L1450 only, after the fit.

Recipe (the standard one, and what the SDSS comparison luminosities of
Wu & Shen 2022 already carry):
  * E(B-V) at each object's position from the Schlafly & Finkbeiner (2011)
    recalibration of the SFD dust map (IRSA dust service, "ext SandF mean"),
    stored in Data/EBV_SandF_v23.csv by fetch_ebv.py;
  * the Fitzpatrick (1999) extinction curve with R_V = 3.1, which Schlafly &
    Finkbeiner recommend with their E(B-V);
  * A_lambda evaluated at the OBSERVED wavelength of rest 1450 A,
    1450 (1+z) A, because that is where the Galaxy's dust acts;
  * log L1450 increases by 0.4 A_lambda.

The curve is written out here rather than taken from a package so that it can
be checked line by line against Fitzpatrick (1999, PASP 111, 63), Section 4
and Table 3.  check() prints values for comparison with published ones.

Used by: hst_sample.add_logL1450 (dlogL_1450), which feeds Table 1
(make_table1.py) and Figures 1, 5 and 6 (make_fig1_L1450.py, make_fig5a_6a.py,
make_fig5b_6b.py).  Nothing else in the measurement uses it; the C IV
blueshift and EW are not corrected (see the paragraph at the top).

Notation, as in F99: x = 1/lambda in inverse microns; k(x) = E(lambda-V)/E(B-V)
= A_lambda/E(B-V) - R_V; so A_lambda/E(B-V) = k + R_V.  A is in magnitudes.

REVIEW NOTE: Section 2.8 of the paper (section2_draft2.tex) gives the L_nu(1450)
formula and cosmology but does not mention this Galactic extinction
correction, which hst_sample.add_logL1450 applies by default
(DEREDDEN_L1450 = True).  Either the text or the code should change so that
they agree.
"""
import numpy as np
from scipy.interpolate import CubicSpline

R_V = 3.1      # ratio of total to selective extinction, A_V/E(B-V); the value
               # Schlafly & Finkbeiner (2011) adopt with their E(B-V)

# Fitzpatrick (1999), ultraviolet: the Fitzpatrick & Massa (1990) form with
# the R_V-dependent c1, c2 of F99 eqs. (4)-(5) and the fixed bump and
# far-UV parameters of F99 Table 3.
# X0: centre of the 2175 A bump (inverse microns; 1/4.596 um = 2176 A);
# GAMMA: its width (inverse microns); C3: bump strength; C4: far-UV curvature.
X0, GAMMA, C3, C4 = 4.596, 0.99, 3.23, 0.41


def _uv_k(x, rv):
    """E(lambda-V)/E(B-V) for x = 1/lambda[um] >= 1/0.27 (lambda <= 2700 A).

    The Fitzpatrick & Massa (1990) parametrisation used by F99 in the UV:
        k(x) = c1 + c2 x + c3 D(x; x0, gamma) + c4 F(x)
    with D the Drude profile of the 2175 A bump and F the far-UV curvature
    term, non-zero only for x >= 5.9 um^-1 (lambda <= 1695 A).  c2 and c1 depend
    on R_V as in F99 (c2 = -0.824 + 4.717/R_V, c1 = 2.030 - 3.007 c2); x0,
    gamma, c3, c4 are the fixed module constants above.

    x may be an array; rv is R_V.  Returns k(x), dimensionless.
    """
    # c2 (slope) and c1 (intercept) of the linear UV background, F99's R_V
    # dependence
    c2 = -0.824 + 4.717 / rv
    c1 = 2.030 - 3.007 * c2
    d = x**2 / ((x**2 - X0**2)**2 + x**2 * GAMMA**2)          # the 2175 A bump
    # far-UV curvature, FM90's polynomial in (x - 5.9), zero for x < 5.9
    f = np.where(x >= 5.9, 0.5392 * (x - 5.9)**2 + 0.05644 * (x - 5.9)**3, 0.0)
    return c1 + c2 * x + C3 * d + C4 * f


def _optical_k(x, rv):
    """E(lambda-V)/E(B-V) longward of 2700 A: F99's natural cubic spline in x
    through anchor points at 26500, 12200, 6000, 5470, 4670, 4110 A (Table 3)
    and at 2700 and 2600 A, where the ultraviolet form is used.

    The spline is in k = A/E(B-V) - R_V; the anchor at x = 0 (infinite
    wavelength) is k = -R_V, i.e. no extinction.  The two infrared anchors
    (26500, 12200 A) scale linearly with R_V; the four optical anchors (6000,
    5470, 4670, 4110 A) are polynomials in R_V; the two UV anchors are taken from
    _uv_k so the spline joins the UV curve continuously at 2700 A.

    REVIEW NOTE: the infrared coefficients (0.26469, 0.82925) and the optical
    polynomials below are the ones used by common Python F99 implementations
    (e.g. the dust_extinction package); F99's own text quotes rounded values
    (e.g. 0.265, 0.829).  Their exact source should be confirmed against
    F99 Table 3 (or the reference implementation) when reviewing.

    x may be an array; rv is R_V.  Returns k(x), dimensionless.
    """
    # anchor positions in x = 1/lambda[um] = 1e4/lambda[A]; 1e4/inf = 0
    xk = 1.0e4 / np.array([np.inf, 26500., 12200., 6000., 5470., 4670., 4110., 2700., 2600.])
    yk = np.array([
        -rv,                                                         # A = 0 at x = 0
        0.26469 * rv / 3.1 - rv,
        0.82925 * rv / 3.1 - rv,
        -0.422809 + 1.00270 * rv + 2.13572e-4 * rv**2 - rv,
        -5.13540e-2 + 1.00216 * rv - 7.35778e-5 * rv**2 - rv,
        0.700127 + 1.00184 * rv - 3.32598e-5 * rv**2 - rv,
        1.19456 + 1.01707 * rv - 5.46959e-3 * rv**2 + 7.97809e-4 * rv**3 - 4.45636e-5 * rv**4 - rv,
        float(_uv_k(xk[7], rv)),
        float(_uv_k(xk[8], rv)),
    ])
    # natural cubic spline (zero second derivative at both ends), as in F99
    return CubicSpline(xk, yk, bc_type="natural")(x)


def a_over_ebv(wave_A, rv=R_V):
    """A_lambda / E(B-V) for wavelengths in Angstroms (F99, R_V = rv).

    wave_A: scalar or array, Angstroms.  Uses the UV form for lambda <= 2700 A
    and the optical/IR spline longward of it.  Both branches are evaluated for
    every element (np.where), only one is kept.  Returns A_lambda/E(B-V)
    (magnitudes per magnitude of E(B-V)).
    """
    x = 1.0e4 / np.asarray(wave_A, float)                    # inverse microns
    k = np.where(x >= 1.0e4 / 2700., _uv_k(x, rv), _optical_k(x, rv))
    return k + rv


def dlogL_1450(ebv, z):
    """Increase in log L1450 from correcting for Galactic extinction.

    ebv: E(B-V) in magnitudes (Schlafly & Finkbeiner 2011, from
    Data/EBV_SandF_v23.csv); z: redshift.  Both scalar or array.
    The Galaxy's dust acts at the OBSERVED wavelength of rest-frame 1450 A,
    lambda_obs = 1450 (1+z) A, so A_lambda is evaluated there:
        A_lambda = E(B-V) * [A_lambda/E(B-V)](lambda_obs)       (magnitudes)
    A magnitude of extinction dims the flux by 10^(-0.4 A), so the corrected
    luminosity is larger by that factor and log L rises by 0.4 A_lambda (dex).
    Called by hst_sample.add_logL1450, which adds the result to logLnu1450.
    """
    return 0.4 * np.asarray(ebv, float) * a_over_ebv(1450. * (1. + np.asarray(z, float)))


def check():
    """Print A/E(B-V) at a few wavelengths.  Checked 2026-11-19 against an
    independent implementation of Cardelli, Clayton & Mathis (1989), R_V = 3.1:
        A      1450  1700  2175  2500  3000  3220  4400  5470
        F99    8.29  7.65  9.54  7.06  5.57  5.23  4.06  3.05
        CCM89  8.50  7.79  9.87  7.18  5.64  5.25  4.11  3.12
    i.e. within 2-4 per cent over 1450-3220 A, the observed wavelengths of
    rest 1450 A in this sample.  (F99's V anchor gives 3.05 rather than 3.1 by
    construction of its spline.)

    Prints A/E(B-V) at seven wavelengths (the 3220 A column above is not
    printed).  Run as:  python galactic_extinction.py"""
    for w in (1450., 1700., 2175., 2500., 3000., 4400., 5470.):
        print("  F99 A/E(B-V) at %6.0f A: %.2f" % (w, a_over_ebv(w)))


if __name__ == "__main__":
    check()
