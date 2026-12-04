"""Overlay OUR narrow-line fit on the redshift-check page (GTR 2026-12-04: the
page should show the fit that rule 1 uses).  For each object whose rule
evaluation (rules_final.json, from apply_rules.py) found a qualifying
[O III] 5007 / [O II] 3727 core fit, refit that same panel with the same model
-- linear continuum + narrow Gaussian core + broad Gaussian wing, core searched
within +/-2000 km/s from the strongest peak -- and store the model, its two
components and the core position (relative to the page's Table 1 z) in the
panel.  The page draws them in magenta.  Run after build_optical3.py:
    python fit_narrow_overlay.py WD"""
import json, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np
from scipy.optimize import curve_fit
S = sys.argv[1]; C = 299792.458
spec = json.load(open(S + "/zcheck/zcheck_spectra.json"))
rows = {r["row"]: r for r in json.load(open(S + "/zcheck/zcheck_data.json"))}
rules = {o["row"]: o for o in json.load(open(S + "/rules_final.json"))}

def g(x, a, mu, s): return a * np.exp(-0.5 * ((x - mu) / s) ** 2)
def model(v, c0, c1, a1, v1, s1, a2, v2, s2): return c0 + c1 * v / 1e3 + g(v, a1, v1, s1) + g(v, a2, v2, s2)

n = 0
for row, o in rules.items():
    ft = o.get("fit")
    if not ft or str(row) not in spec: continue
    z = rows[row]["z"]
    for p in spec[str(row)]["panels"]:
        if p["line"] != ft["line"] or not p["src"].startswith(ft["src"][:25]): continue
        f = np.array([np.nan if x is None else x for x in p["f"]], float)
        lam = np.array(p["lam"]) if "lam" in p else 10 ** (p["l0"] + np.arange(len(f)) * p["step"])
        vpan = C * (lam / (p["lam0"] * (1 + z)) - 1)
        # the rule's fit is centred on the catalog z; centre the search there too
        voff = C * (o["z_cat"] - z) / (1 + z)
        s = np.isfinite(f) & (np.abs(vpan - voff) < 3000); v, y = vpan[s], f[s]
        w = np.abs(v - voff) < 2000
        if w.sum() < 5: continue
        i = np.argmax(np.where(w, y, -np.inf)); pk = y[i] - np.median(y)
        try:
            pp, cv = curve_fit(model, v, y, p0=[np.median(y), 0, max(pk, 1e-3) * .7, v[i], 150, max(pk, 1e-3) * .3, v[i] - 150, 600],
                               bounds=([-np.inf, -np.inf, 0, voff - 2000, 30, 0, voff - 3000, 200],
                                       [np.inf, np.inf, np.inf, voff + 2000, 450, np.inf, voff + 3000, 3000]), maxfev=20000)
        except Exception:
            continue
        inside = np.abs(vpan - voff) < 3000
        rnd = lambda a: [round(float(q), 3) if ok else None for q, ok in zip(a, inside)]
        cont = pp[0] + pp[1] * vpan / 1e3
        p["model"] = rnd(model(vpan, *pp))
        p["comps"] = [{"n": "core", "y": rnd(cont + g(vpan, *pp[2:5]))}, {"n": "wing", "y": rnd(cont + g(vpan, *pp[5:8]))}]
        p["fitpk"] = round(pp[3]); p["fitpk_err"] = round(float(np.sqrt(cv[3, 3])))
        p["fitlabel"] = "our fit: core %+.0f km/s from Table 1" % pp[3]
        n += 1
        break
# rule 1b: mark the peaks the rule used (velocities in the rule are from the catalog z)
import re
for row, o in rules.items():
    if not o["rule"].startswith("1b") or str(row) not in spec: continue
    z = rows[row]["z"]; voff = C * (o["z_cat"] - z) / (1 + z)
    pk = {k: float(v) for k, v in re.findall(r"'([^']+)': (-?\d+)", o["rule"])}
    for p in spec[str(row)]["panels"]:
        if p["line"] in pk and ("lam" in p or p["src"] == "SDSS") and "Torrealba" not in p["src"] and "model" not in p:
            p["fitpk"] = round(pk[p["line"]] + voff); p["fitpk_err"] = None; p["peakonly"] = True; p["fitlabel"] = "our peak"
json.dump(spec, open(S + "/zcheck/zcheck_spectra.json", "w"), separators=(",", ":"), allow_nan=False)
print("panels with our narrow-line fit:", n)
