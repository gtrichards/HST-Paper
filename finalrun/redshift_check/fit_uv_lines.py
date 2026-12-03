"""Multi-line fits to the UV C III] blend and Mg II for the redshift-check page.

GTR, 2026-12-03: for objects with no optical spectrum, the C III] peak (and Mg II)
are the only usable redshift tests, and judging C III] needs a fit to the whole
1900 A blend.  Run after build_spectra / build_optical / build_optical2:

    python fit_uv_lines.py WD/zcheck row row ...

C III] region, rest 1800-1990 A in the frame of the redshift used: linear
continuum + Al III 1857.4 (doublet blend) + Si III] 1892.03 + C III] 1908.73 as
two Gaussians (core + broad); every centre free.  Mg II region, rest 2700-2900 A:
linear continuum + Mg II 2796.35/2803.53 doublet (1:1, common shift and width)
as core + broad.  Narrow absorption is removed by iteratively masking pixels more
than 2.5 sigma below the model.  The reported peak is the maximum of the summed
C III] (or Mg II) components, as a velocity from the redshift used (Mg II relative
to 2799.12 A, as on the page); its error is the scatter over 40 residual
bootstraps.  The model, its components and the peak are written into the panels
of zcheck_spectra.json, and the numbers into fit_uv_lines.json."""
import json, os, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np
from astropy.io import fits
from scipy.optimize import curve_fit

S = sys.argv[1]; ROWS = [int(x) for x in sys.argv[2:]]; C = 299792.458
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "build_spectra.py")).read()
exec(src.split("def windows")[0].replace("rows = json.load", "_rows = json.load"))   # uv_file and its tables
rows = {r["row"]: r for r in json.load(open(S + "/zcheck_data.json"))}
spec = json.load(open(S + "/zcheck_spectra.json"))

def gau(x, a, mu, s): return a * np.exp(-0.5 * ((x - mu) / s) ** 2)

REGIONS = {
    "C III]": dict(lo=1800., hi=1990., lam0=1908.73,
                   lines=[("Al III", [1857.4], 500, 4000), ("Si III]", [1892.03], 500, 4000)],
                   main=[[1908.73]]),
    "Mg II": dict(lo=2700., hi=2900., lam0=2799.12, lines=[], main=[[2796.35, 2803.53]]),
}

def build(reg):
    """Parameter layout: c0, c1, then (a, dv, sigma) per extra line, then core and broad."""
    comps = [(n, w, slo, shi) for n, w, slo, shi in reg["lines"]]
    # Fe III UV34 (1895.46, 1914.06, 1926.30; fixed ratio ~1 : 0.76 : 0.55, one
    # shift and width) on the red side of C III] -- GTR 2026-12-03 test
    if os.environ.get("UVFIT_FE3") and reg["lam0"] < 2000:
        comps += [("Fe III", [(1895.46, 1.0), (1914.06, 0.76), (1926.30, 0.55)], 500, 3000)]
    if os.environ.get("UVFIT_SINGLE"):
        comps += [("core", reg["main"][0], 300, 7000)]                 # one Gaussian (test)
    else:
        comps += [("core", reg["main"][0], 300, 2500), ("broad", reg["main"][0], 1500, 7000)]
    def model(x, *p, parts=False):
        out = p[0] + p[1] * (x - reg["lam0"]) / 100.; k = 2; each = []
        for n, ws, _, _ in comps:
            a, dv, sg = p[k:k + 3]; k += 3
            wl = [(w, 1.0) if not isinstance(w, tuple) else w for w in ws]; norm = sum(q for _, q in wl)
            y = sum(gau(x, a * q / norm, w * (1 + dv / C), w * sg / C) for w, q in wl)
            each.append((n, y)); out = out + y
        return (out, each) if parts else out
    return comps, model

def fit_region(x, f, reg, rng):
    comps, model = build(reg)
    cont = np.nanmedian(f); pk = np.nanmax(f) - cont
    p0 = [cont, 0.]; lo = [-np.inf, -np.inf]; hi = [np.inf, np.inf]
    for n, ws, slo, shi in comps:
        p0 += [max(pk, 1e-6) * (0.3 if n in ("Al III", "Si III]") else 0.1 if n == "Fe III" else 0.6 if n == "core" else 0.4), 0., (slo + shi) / 3]
        lo += [0., -3000., slo]; hi += [np.inf, 3000., shi]
    keep = np.isfinite(f)
    for _ in range(4):       # mask narrow absorption
        p, _c = curve_fit(model, x[keep], f[keep], p0=p0, bounds=(lo, hi), maxfev=40000)
        r = f - model(x, *p); sd = 1.4826 * np.nanmedian(np.abs(r[keep] - np.nanmedian(r[keep])))
        new = np.isfinite(f) & (r > -2.5 * sd)
        if (new == keep).all(): break
        keep = new; p0 = list(p)
    def peak(pp):
        _, each = model(x, *pp, parts=True)
        xx = np.linspace(reg["lam0"] * (1 - 4000 / C), reg["lam0"] * (1 + 4000 / C), 801)
        _, ee = model(xx, *pp, parts=True)
        y = sum(v for n, v in ee if n in ("core", "broad"))
        return C * (xx[np.argmax(y)] / reg["lam0"] - 1)
    v0 = peak(p); res = f - model(x, *p); boots = []
    for _ in range(40):
        fb = model(x, *p) + rng.choice(res[keep], size=len(x))
        try:
            pb, _c = curve_fit(model, x[keep], fb[keep], p0=p, bounds=(lo, hi), maxfev=20000); boots.append(peak(pb))
        except Exception: pass
    return p, model, v0, float(np.std(boots)) if boots else np.nan, keep, sd

rng = np.random.default_rng(1)
out = {}
for row in ROWS:
    r = rows[row]; z = r["z"]; fn, inst = uv_file(r["idx"])
    if not fn: print(row, "no co-add"); continue
    t = fits.open(fn)[1].data
    zp = float(np.nanmedian(t["Redshift"]))
    lobs = np.asarray(t["Rest-frame Wavelength"], float) * (1 + zp)
    flux = np.where(np.asarray(t["Bad Pixel Mask"]) == 0, np.asarray(t["Coadded Flux (Arbitrary Units)"], float), np.nan)
    for p_ in spec[str(row)]["panels"]:
        reg = REGIONS.get(p_["line"])
        if reg is None or "l0" not in p_: continue
        x = lobs / (1 + z); s = (x > reg["lo"]) & (x < reg["hi"])
        if np.isfinite(flux[s]).sum() < 40: continue
        try:
            pp, model, v0, ev, keep, sd = fit_region(x[s], flux[s], reg, rng)
        except Exception as ex:
            print(row, p_["line"], "fit failed", ex); continue
        # put the model on the panel's own pixels and scale
        lp = p_["l0"] + np.arange(len(p_["f"])) * p_["step"]
        xp = 10 ** lp / (1 + z)
        raw = np.interp(xp, x[s], flux[s], left=np.nan, right=np.nan)
        fpan = np.array([np.nan if q is None else q for q in p_["f"]])
        k = np.nanmedian(fpan / raw) if np.isfinite(fpan / raw).any() else 1.0
        tot, each = model(xp, *pp, parts=True)
        inside = (xp > reg["lo"]) & (xp < reg["hi"])
        rnd = lambda a: [round(float(q * k), 3) if (i and np.isfinite(q)) else None for q, i in zip(a, inside)]
        p_["model"] = rnd(tot)
        cont = pp[0] + pp[1] * (xp - reg["lam0"]) / 100.
        p_["comps"] = [{"n": n, "y": rnd(cont + y)} for n, y in each]
        p_["fitpk"] = round(v0); p_["fitpk_err"] = None if not np.isfinite(ev) else round(ev)
        zfit = (1 + z) * (1 + v0 / C) - 1
        rr = (flux[s] - model(x[s], *pp))[keep]; nfree = len(pp)
        bic = len(rr) * np.log(np.sum(rr ** 2) / len(rr)) + nfree * np.log(len(rr))
        out.setdefault(row, {})[p_["line"]] = {"bic": float(bic), "n": int(len(rr)), "dv": round(v0), "err": None if not np.isfinite(ev) else round(ev), "z": round(zfit, 6),
                                                "masked_px": int((~keep).sum()), "inst": inst}
        print("%3d %-24s %-6s %-4s peak %+5.0f ± %-4.0f km/s -> z %.5f  (z used %s; %d px masked)" % (
            row, r["name"][:24], p_["line"], inst, v0, ev, zfit, z, (~keep).sum()))
json.dump(spec, open(S + "/zcheck_spectra.json", "w"), separators=(",", ":"), allow_nan=False)
json.dump(out, open(S + "/fit_uv_lines.json", "w"), indent=1)
