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
import os as _os; sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import narrow_fit as NF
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
        voff = C * (o["z_cat"] - z) / (1 + z)
        q = NF.fit(p, z, voff)
        if q is None: continue
        rnd = lambda a: [round(float(x), 3) if ok else None for x, ok in zip(a, q["inside"])]
        p["model"] = rnd(q["total"])
        p["comps"] = [{"n": "core", "y": rnd(q["core_curve"])}, {"n": "wing", "y": rnd(q["wing_curve"])}]
        p["fitpk"] = round(q["v_core"]); p["fitpk_err"] = round(q["err"])
        p["fitlabel"] = "our fit: core %+.0f km/s from Table 1" % q["v_core"]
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
