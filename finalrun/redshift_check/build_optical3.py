"""NED spectra served only as TEXT files, which astroquery's get_spectra (used by
build_optical.py) never returns -- found 2026-12-03 when GTR saw the UZC
spectrum of CGCG 535-012 on NED's page.  ned_txt/survey_ned_all.py lists every
file on NED's NEDspectra page; this step reads the text ones we did not have.

  optical: column 1 wavelength (A), column 2 flux.  Ground-based text files do
           not state air or vacuum; air is the convention, so air -> vacuum.
           The rest-frame test of build_optical.py applies (a de-redshifted
           file cannot test our redshift and is left out).
  H I:     heliocentric velocity and flux density; column map per format.
           Milky Way H I (observed |v| < 200 km/s) is masked.
  skipped: UV, near-/far-IR, Herschel, the Boroson & Green (1992) rest-frame
           files, and anything coarser than 250 km/s per pixel.
Run after build_optical2.py:  python build_optical3.py WD"""
import json, math, os, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np
S = sys.argv[1]; C = 299792.458
exec(open(S + "/zcheck/build_optical.py").read().split("log = []")[0].split("S = sys.argv[1]")[1].split("\n", 1)[1]
     .replace("spec = json.load", "_unused = json.load"), globals())
spec = json.load(open(S + "/zcheck/zcheck_spectra.json"))
rows = {r["row"]: r for r in json.load(open(S + "/zcheck/zcheck_data.json"))}
D = "/Users/gtr/Work/projects/hstica/finalrun/data_v23/optical_lit/ned_txt/"
man = json.load(open(D + "ned_txt_manifest.json"))

SKIP_REFS = {"2016ApJS..226...19F", "1992ApJS...80..109B", "2008ApJS..178..280B", "1993ApJS...86....5K",
             "2010PASJ...62.1509O", "2015ApJS..217...13M", "2006A+A...457...61R", "2003PASP..115..928K"}
SKIP_TAGS = (":NIR:", ":JHK:", ":K:", ":FIR:", ":LH:", ":UV:", ":LyAlFor:")
HI_COLS = {"2005ApJS..160..149S": (0, 2), "2011AJ....142..170H": (0, 2), "2018ApJ...861...49H": (0, 2),
           "2004AJ....128...16K": (1, 2)}          # (velocity, flux); others are (0, 1)
REFNAME = {"2000UZC...C......0F": "UZC (Falco et al. 1999)", "2012RMxAA..48....9T": "Torrealba et al. 2012",
           "2010MNRAS.402.2441D": "2010MNRAS.402.2441D", "2000ApJS..126..331J": "NFGS (Jansen et al. 2000)",
           "2009MNRAS.399..683J": "6dFGS (Jones et al. 2009)", "20032dF...C...0000C": "2dFGRS",
           "2004MNRAS.349.1397C": "2QZ (Croom et al. 2004)", "2011MNRAS.413..971D": "GAMA (Driver et al. 2011)"}

def numeric(path):
    rowsd = []
    for l in open(path, errors="replace"):
        t = l.split()
        if not t or l.lstrip()[0] in "#;!|\\": continue
        try: rowsd.append([float(x) for x in t])
        except ValueError: continue
    if not rowsd: return None
    n = min(len(r) for r in rowsd)
    return np.array([r[:n] for r in rowsd])

log = []; added = {}
_before = {k: " | ".join(p["src"] for p in v["panels"]) for k, v in spec.items()}   # FITS-era sources
def has_ref(row, ref):
    """The same paper's spectrum already on the page from NED's FITS copy: skip
    the text copy.  Compared with the panels present BEFORE this step, so two
    text files from one paper (e.g. a nuclear and an integrated spectrum) both stay."""
    return ref.replace("+", "&") in _before[str(row)] or ref in _before[str(row)]
for m in man:
    row, rel = m["row"], m["rel"]; ref = rel.split("/")[1]; fname = rel.split("/")[-1]
    if ref in SKIP_REFS or any(t in fname for t in SKIP_TAGS) or str(row) not in spec: continue
    if ":HI:" not in fname and has_ref(row, ref): log.append((row, rel, "duplicate of FITS (skipped)")); continue
    try:
        a = numeric(D + m["file"])
        if a is None or a.shape[1] < 2 or len(a) < 20: continue
        z = rows[row]["z"]; src = REFNAME.get(ref, ref) + " (NED text; " + fname.split(":")[0] + ")"
        if ":HI:" in fname:
            iv, jf = HI_COLS.get(ref, (0, 1))
            vh, fl = a[:, iv], a[:, jf]
            dv = C * (vh / C - z) / (1 + z); s = (np.abs(dv) <= 1500) & (np.abs(vh) > 200) & np.isfinite(fl)
            if s.sum() > 10:
                o = np.argsort(dv[s]); med = np.nanmedian(np.abs(fl[s])) or 1.0
                spec[str(row)]["panels"].append({"line": "H I 21 cm", "hw": 1500, "src": src + " (radio)",
                    "v": [round(float(x), 1) for x in dv[s][o]], "f": [round(float(x / med), 3) for x in fl[s][o]]})
                added[row] = added.get(row, 0) + 1; log.append((row, rel, "HI"))
            continue
        lam, f = a[:, 0], a[:, 1]
        f = np.where(np.isfinite(f) & (np.abs(f) < 1e20), f, np.nan)
        if np.nanmax(lam) < 3000 or np.nanmin(lam) > 10000: continue
        o = np.argsort(lam); lam, f = lam[o], f[o]
        pix = C * np.median(np.diff(lam)) / np.median(lam)
        if pix > 250: log.append((row, rel, "too coarse (excluded)")); continue
        lam = air_to_vac(lam)
        so, sr = score(lam, f, z), score(lam, f, 0.0)
        if sr > 2 * so and sr > 2.0: log.append((row, rel, "rest (excluded)")); continue
        got = panels_from(lam, f, z, src + ", air→vac (assumed)")
        if got:
            spec[str(row)]["panels"] = got + spec[str(row)]["panels"]
            added[row] = added.get(row, 0) + len(got); log.append((row, rel, "observed", len(got)))
    except Exception as ex:
        log.append((row, rel, "ERROR", str(ex)[:60]))
# Rest-frame files at very low redshift.  The frame test compares line strength
# at our z and at z = 0; below cz ~ 1500 km/s the two windows overlap and it
# cannot tell them apart (NGC 4395, z = 0.0008: two de-redshifted spectra put
# every line at -cz).  For such objects, fit [O III] 5007 / H-alpha in each
# literature source and drop the source if its lines sit within 100 km/s of -cz.
from scipy.optimize import curve_fit
def _core(p, z):
    lam = np.array(p["lam"]); f = np.array([np.nan if q is None else q for q in p["f"]], float)
    v = C * (lam / (p["lam0"] * (1 + z)) - 1); s = np.isfinite(f); v, f = v[s], f[s]
    if len(v) < 15: return None
    g = lambda x, c0, a, mu, sg: c0 + a * np.exp(-0.5 * ((x - mu) / sg) ** 2)
    i = np.argmax(f)
    try: pp, _ = curve_fit(g, v, f, p0=[np.median(f), f[i] - np.median(f), v[i], 100], maxfev=20000); return pp[2]
    except Exception: return None
for row, r_ in rows.items():
    cz = C * r_["z"]
    if cz > 1500 or str(row) not in spec: continue
    srcs = {}
    for p in spec[str(row)]["panels"]:
        if "lam" in p and p["line"] in ("[O III] 5007", "Hα"):
            c = _core(p, r_["z"])
            if c is not None: srcs.setdefault(p["src"].split(",")[0].split(" (NED")[0], []).append(c)
    for s_, cs in srcs.items():
        if abs(np.median(cs) + cz) < 100:
            spec[str(row)]["panels"] = [p for p in spec[str(row)]["panels"] if not ("lam" in p and p["src"].split(",")[0].split(" (NED")[0] == s_)]
            log.append((row, s_, "rest (excluded, low-z test)"))
json.dump(spec, open(S + "/zcheck/zcheck_spectra.json", "w"), separators=(",", ":"), allow_nan=False)
json.dump(log, open(S + "/optical2/build3_log.json", "w"))
from collections import Counter
print(Counter(x[2] for x in log)); print("objects gaining panels:", len(added))
covered = [k for k, v in spec.items() if any(p["src"] == "SDSS" or "lam" in p or "v" in p for p in v["panels"])]
print("objects with any optical/HI spectrum now:", len(covered), "of", len(spec))
