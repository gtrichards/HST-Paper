"""Apply the live redshift overrides to the preserved page data
(zcheck_data.json) without refetching NED.  The page's reference redshift is
ALWAYS the one in the current Table 1 (z, kept also as z_table); an override
that differs from it is stored as z_rev and drawn on the page as the amber
"revised" line (GTR, 2026-11-24: "all the solid black refer to what was used in
the current Table 1").  Every velocity offset is relative to the Table 1 z."""
import json, sys
import numpy as np, pandas as pd
S = sys.argv[1]; C = 299792.458
rows = json.load(open(S + "/zcheck_data.json"))
ov = pd.read_csv("/Users/gtr/Work/git/HST-Paper/ica/redshift_overrides.csv")
key = {str(o).strip(): float(z) for o, z in zip(ov.object, ov.z)}
import os
FINAL = {o["row"]: o for o in json.load(open(S + "/../rules_final.json"))} if os.path.exists(S + "/../rules_final.json") else None
PREV = json.load(open(S + "/z_prev_revision.json")) if os.path.exists(S + "/z_prev_revision.json") else {}
def why(f):
    """Plain-language origin of the final redshift (GTR 2026-12-04)."""
    rule, ft, zc = f["rule"], f.get("fit"), f["z_cat"]
    srcname = {"W": " (Wu & Shen 2022)", "S": " (Sulentic et al. 2007)", "N": " (NED preferred)", "B": " (RM compilation)", "K": " (Kaspi et al. 2000)", "L": " (literature value)", "BASS": " (BASS DR2, Koss et al. 2022; NED gives only a rounded value)"}.get(f.get("catsrc"), "")
    cat = "the catalog value %.6f%s" % (zc, srcname)
    if rule.startswith("1c"):
        return ("Rule 1c: no line qualifies for our core fit and [O III] is wind-dominated; the Balmer-line peak "
                "lies within the red half of the [O III] profile and more than two pixels redward of %s, so the Balmer "
                "peak is adopted. Our measurements (km/s from the catalog): %s." % (cat, rule.split(": ", 1)[1]))
    if rule.startswith("1b"):
        return ("Rule 1b (lower bound): no line qualifies for our core fit; at least two of the [O III], H-beta and "
                "H-alpha peaks are detected and all lie more than two pixels redward of %s, so the redshift is raised "
                "to the lowest of them. Our measurements: %s." % (cat, rule.split(": ", 1)[1]))
    if rule.startswith("1"):
        return ("Rule 1 (narrow lines): the core of %s in the %s spectrum, as fitted by us (narrow Gaussian core "
                "+ broad Gaussian wing + linear continuum; not a catalog or pipeline value), %+d km/s from %s "
                "(more than two 69 km/s pixels), S/N %d." % (ft["line"], ft["src"], ft["dv"], cat, ft["snr"]))
    if rule.startswith("2"):
        what = "the host galaxy's published H I 21-cm redshift" if "H I" in rule else "the host galaxy's far-infrared lines (Herschel PACS)"
        return "Rule 2 (host gas): %s, more than two pixels from %s." % (what, cat)
    if "rejected" in rule:
        return ("Rule 4: %s is kept. Rule 1 proposed %s (red dashed line), rejected on inspection: %s"
                % (cat, f["note"].split(":")[0].replace("candidate ", ""), f["note"].split(": ", 1)[1]))
    if "host gas agrees" in rule:
        return "Rule 4: %s is kept; the host galaxy's H I agrees with it within two pixels (host gas outranks the narrow lines)." % cat
    return ("Rule 4: %s is kept; %s" % (cat, ("our narrow-line core fit (%+d km/s, %s) is within two pixels of it." % (ft["dv"], ft["src"]))
            if ft else "no line qualifies for our core fit, and the line peaks do not place it more than two pixels too low."))
n = 0
for r in rows:
    zt = r.get("z_table", r["z"]); r["z"] = zt; r["z_table"] = zt
    r.pop("fit_note", None); r.pop("z_rev", None)
    if r.get("zcode") == "O" and r.get("zcode_table") is not None: r["zcode"] = r["zcode_table"]
    def dv(zc): return round(C * (zc - zt) / (1 + zt))
    if (r.get("ned") or {}).get("z") is not None: r["dv_ned"] = dv(r["ned"]["z"])
    for p in r.get("pubs", []):
        try: p["dv"] = dv(float(p["Published Redshift"]))
        except Exception: pass
    if r.get("pubs"):
        a = np.array([p["dv"] for p in r["pubs"]]); r.update(pub_lo=float(a.min()), pub_hi=float(a.max()), pub_med=float(np.median(a)))
    r.pop("z_opt_lb", None); r.pop("z_opt_bal", None)
    r.pop("z_prevrev", None); r.pop("rule", None); r.pop("z_final", None); r.pop("final_why", None)
    if FINAL is not None:
        # GTR 2026-12-04: the final redshift comes from the rules (apply_rules.py),
        # matched by row; the revision in force before the rules is shown too.
        f = FINAL.get(r["row"])
        if f is not None:
            r["rule"] = f["rule"] + ((" -- " + f["note"]) if f.get("note") else "")
            r["z_final"] = f["z_final"]
            r["final_why"] = why(f)
            import re as _re
            m_ = _re.search(r"candidate (0\.\d+)", f.get("note") or "")
            r.pop("z_rejected", None)
            if m_: r["z_rejected"] = float(m_.group(1))
            if abs(C * (f["z_final"] - zt) / (1 + zt)) > 20: r["z_rev"] = f["z_final"]; n += 1   # >20: ignore catalog rounding
            zp = PREV.get(str(r["row"]))
            if zp is not None and abs(C * (zp - zt) / (1 + zt)) > 5 and abs(C * (zp - f["z_final"]) / (1 + f["z_final"])) > 5:
                r["z_prevrev"] = zp
        continue
    z_new = key.get(str(r["name"]).strip(), key.get(str(r["name"]).replace(" ", "")))
    if z_new is not None and abs(z_new - zt) > 1e-7:
        r["z_rev"] = z_new; n += 1
json.dump(rows, open(S + "/zcheck_data.json", "w"), separators=(",", ":"), default=str, allow_nan=False)
print("objects with a revised z (amber line):", n)
