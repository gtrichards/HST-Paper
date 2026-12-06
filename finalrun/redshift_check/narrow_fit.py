"""Our narrow-line fit, shared by apply_rules.py (rule 1) and fit_narrow_overlay.py.

[O III]: the 4959/5007 doublet is fitted jointly (GTR 2026-12-05: with 5007
alone the linear continuum was pulled by 4959, "bad between the [O III]
lines").  Model over -4800 < v < +2800 km/s from 5007 at the trial redshift:
linear continuum + a narrow core and a broad wing, each a doublet with a
common velocity and width and the fixed 4959/5007 flux ratio 1/2.98.
[O II] 3727: one blended line, core + wing, over +/-3000 km/s.
The core is searched within +/-2000 km/s of the trial redshift, starting at
the strongest 5007 peak.  Returns the core velocity (km/s from the trial z),
its error, the core sigma, the core S/N (amplitude / robust rms of the residuals within
3000 km/s of the core) and
the model on the panel's own pixels."""
import numpy as np
from scipy.optimize import curve_fit

C = 299792.458
R4959 = 4960.295 / 5008.240          # vacuum wavelengths
FLUX_RATIO = 1 / 2.98

def _g(x, a, mu, s): return a * np.exp(-0.5 * ((x - mu) / s) ** 2)

def _v4959(v): return C * (R4959 * (1 + v / C) - 1)   # where 4959 sits, for 5007 at v

def model_oiii(v, c0, c1, a1, v1, s1, a2, v2, s2, parts=False):
    core = _g(v, a1, v1, s1) + _g(v, a1 * FLUX_RATIO, _v4959(v1), s1 * R4959)
    wing = _g(v, a2, v2, s2) + _g(v, a2 * FLUX_RATIO, _v4959(v2), s2 * R4959)
    cont = c0 + c1 * v / 1e3
    return (cont, core, wing) if parts else cont + core + wing

def model_single(v, c0, c1, a1, v1, s1, a2, v2, s2, parts=False):
    cont = c0 + c1 * v / 1e3; core = _g(v, a1, v1, s1); wing = _g(v, a2, v2, s2)
    return (cont, core, wing) if parts else cont + core + wing

def panel_velocity(p, z):
    f = np.array([np.nan if x is None else x for x in p["f"]], float)
    lam = np.array(p["lam"]) if "lam" in p else 10 ** (p["l0"] + np.arange(len(f)) * p["step"])
    return C * (lam / (p["lam0"] * (1 + z)) - 1), f

def fit(p, z, voff=0.0):
    """Fit panel p around velocity voff (km/s, relative to z on the panel's grid)."""
    vpan, f = panel_velocity(p, z)
    oiii = p["line"] == "[O III] 5007"
    lo, hi = (-4800, 2800) if oiii else (-3000, 3000)
    s = np.isfinite(f) & (vpan - voff > lo) & (vpan - voff < hi)
    v, y = vpan[s], f[s]
    if len(v) < 15: return None
    w = np.abs(v - voff) < 2000
    if w.sum() < 5: return None
    i = np.argmax(np.where(w, y, -np.inf)); pk = y[i] - np.median(y)
    M = model_oiii if oiii else model_single
    lb = [-np.inf, -np.inf, 0, voff - 2000, 30, 0, voff - 3000, 200]
    ub = [np.inf, np.inf, np.inf, voff + 2000, 450, np.inf, voff + 3000, 3000]
    # two overlapping components can trade places; start from several guesses
    # (core-dominated with narrow/moderate widths, and a weaker wing) and keep
    # the lowest chi^2
    pk = max(pk, 1e-3); best = None
    for ac, sc, aw, sw in ((.7, 150, .3, 600), (.9, 100, .15, 800), (.6, 250, .4, 1000)):
        p0 = [np.median(y), 0, pk * ac, v[i], sc, pk * aw, v[i] - 150, sw]
        try:
            pp_, cv_ = curve_fit(lambda x, *q: M(x, *q), v, y, p0=p0, bounds=(lb, ub), maxfev=20000)
        except Exception:
            continue
        chi = float(np.sum((y - M(v, *pp_)) ** 2))
        if best is None or chi < best[0]: best = (chi, pp_, cv_)
    if best is None: return None
    _, pp, cv = best
    # noise: robust rms of the fit residuals within +/-3000 km/s of the core --
    # the same span as before the doublet fit (so the S/N >= 10 threshold keeps
    # its meaning), not the whole wider window with its unmodelled features
    r = y - M(v, *pp); near = np.abs(v - pp[3]) < 3000
    rr = r[near] if near.sum() >= 10 else r
    n = 1.4826 * np.median(np.abs(rr - np.median(rr)))
    inside = (vpan - voff > lo) & (vpan - voff < hi)
    cont, core, wing = M(vpan, *pp, parts=True)
    return dict(dv=pp[3] - voff, v_core=pp[3], err=float(np.sqrt(cv[3, 3])), sig=pp[4],
                snr=pp[2] / n if n > 0 else 0, inside=inside, total=cont + core + wing,
                core_curve=cont + core, wing_curve=cont + wing)
