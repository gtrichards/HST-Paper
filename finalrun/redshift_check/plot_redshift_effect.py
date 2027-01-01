"""Figures showing what the redshift cleaning did (GTR 2026-12-06), before the
final refit.  Run from the repository root:
    python finalrun/redshift_check/plot_redshift_effect.py
Writes finalrun/redshift_check/figures/zclean_*.png.

  1  shifts: final z minus the z used in Table 1 (km/s), coloured by rule
  2  [O III] check: our [O III] 5007 core offset from the redshift, before
     (Table 1 z) and after (final z), for every object with a qualifying fit
     (rule-1 objects go to zero by construction; the others show the effect
     of the catalog changes and the peak rules)
  3  C IV plane: blueshift vs EW, arrows from Table 1 to the expected position
     with the final redshift.  Before the refit the new blueshift is
     approximated as old + dv (raising z by dv adds dv of blueshift).

Rerun 2026-12-31 (GTR: "re-run the zclean figures without row 421"):
  * row 421 (1628.5+3808) is left out: at its final z, 1.4725, C IV lies
    outside its spectrum and the object is no longer in the parent catalogue;
  * the C IV measurements are read from the table as it was before the refit
    (Data/CIV_measurements_v23.csv at commit 339d2eb, 2026-11-08, the Table 1
    these figures compare against), because the file in the working tree is now
    the refit at the final redshifts and would make "before" mean "after";
  * an optional argument names the output directory, so a rerun need not
    overwrite figures that have been annotated:
        python finalrun/redshift_check/plot_redshift_effect.py figures/20261231"""
import io, json, os, subprocess, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

C = 299792.458
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, sys.argv[1] if len(sys.argv) > 1 else "figures"); os.makedirs(OUT, exist_ok=True)
#: rows left out: 421 = 1628.5+3808, outside the parent catalogue at its final z
EXCLUDE_ROWS = {421}
R = [o for o in json.load(open(os.path.join(HERE, "rules_final.json"))) if o["row"] not in EXCLUDE_ROWS]
#: the pre-refit measurements table, i.e. the Table 1 these figures compare against
TABLE1_COMMIT = "339d2eb"
_csv = subprocess.run(["git", "show", TABLE1_COMMIT + ":Data/CIV_measurements_v23.csv"],
                      cwd=HERE, capture_output=True, text=True, check=True).stdout
civ = pd.read_csv(io.StringIO(_csv))

def rule_of(o):
    r = o["rule"]
    if r.startswith("1c"): return "1c Balmer peak"
    if r.startswith("1b"): return "1b lower bound"
    if r.startswith("1"): return "1 [O III] core"
    if r.startswith("2"): return "2 host gas"
    return "catalog"
COL = {"1 [O III] core": "#1f77b4", "2 host gas": "#2ca02c", "1c Balmer peak": "#ff7f0e",
       "1b lower bound": "#d62728", "catalog": "#7f7f7f"}
for o in R:
    o["dv"] = C * (o["z_final"] - o["z_table1"]) / (1 + o["z_table1"]); o["cat"] = rule_of(o)
moved = [o for o in R if abs(o["dv"]) > 20]

# 1 -- shifts
fig, ax = plt.subplots(figsize=(7, 4.2))
bins = np.arange(-1200, 1250, 69.03)
stack = [[o["dv"] for o in moved if o["cat"] == k] for k in COL]
ax.hist(stack, bins=bins, stacked=True, color=list(COL.values()),
        label=["%s (%d)" % (k, len(s)) for k, s in zip(COL, stack)])
for x in (-138, 138): ax.axvline(x, color="k", lw=0.6, ls=":")
ax.set_xlabel(r"final $z$ $-$ Table 1 $z$  (km s$^{-1}$; bins = one 69 km s$^{-1}$ pixel)")
ax.set_ylabel("objects")
ax.set_title("Redshift changes: %d of %d objects move by > 20 km/s" % (len(moved), len(R)), fontsize=10)
ax.legend(fontsize=8, title="final value from", title_fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "zclean_1_shifts.png"), dpi=150); plt.close(fig)

# 2 -- [O III] core offset before / after
before, after, which = [], [], []
for o in R:
    f = o.get("fit")
    if not f or f["line"] != "[O III] 5007": continue
    zc = o["z_cat"]; zcore = (1 + zc) * (1 + f["dv"] / C) - 1
    before.append(C * (zcore - o["z_table1"]) / (1 + o["z_table1"]))
    after.append(C * (zcore - o["z_final"]) / (1 + o["z_final"]))
    which.append(o["cat"])
before, after, which = map(np.array, (before, after, which))
fig, axs = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
b2 = np.arange(-1000, 1050, 69.03)
for ax, val, ttl in ((axs[0], before, "before (Table 1 z)"), (axs[1], after, "after (final z)")):
    ax.hist(val, bins=b2, color="0.6", label="all (%d)" % len(val))
    ax.hist(val[which != "1 [O III] core"], bins=b2, color="0.25", label="not changed by rule 1 (%d)" % (which != "1 [O III] core").sum())
    for x in (-138, 138): ax.axvline(x, color="k", lw=0.6, ls=":")
    out = (np.abs(val) > 138).sum()
    ax.set_title("%s: %d beyond two pixels; median |offset| %.0f km/s" % (ttl, out, np.median(np.abs(val))), fontsize=9)
    ax.set_xlabel(r"our [O III] 5007 core $-$ redshift  (km s$^{-1}$)")
axs[0].set_ylabel("objects"); axs[0].legend(fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "zclean_2_oiii_offsets.png"), dpi=150); plt.close(fig)

# 3 -- C IV plane
d = {o["row"]: o for o in R}
c = civ[civ["row_num"].isin(d)].copy()
c = c[np.isfinite(c["CIV_blue"]) & np.isfinite(c["CIV_EW"]) & (c["CIV_EW"] > 0)]
c["dv"] = [d[r]["dv"] for r in c["row_num"]]; c["cat"] = [d[r]["cat"] for r in c["row_num"]]
fig, ax = plt.subplots(figsize=(7, 5))
st = c[np.abs(c["dv"]) <= 20]
ax.scatter(st["CIV_blue"], np.log10(st["CIV_EW"]), s=8, color="0.75", label="unchanged (%d)" % len(st), zorder=1)
for k, col in COL.items():
    m = c[(np.abs(c["dv"]) > 20) & (c["cat"] == k)]
    if not len(m): continue
    y = np.log10(m["CIV_EW"])
    ax.scatter(m["CIV_blue"], y, s=12, facecolor="none", edgecolor=col, zorder=2)
    ax.quiver(m["CIV_blue"], y, m["dv"], 0 * y, angles="xy", scale_units="xy", scale=1, color=col, width=0.003,
              zorder=3, label="%s (%d)" % (k, len(m)))
ax.set_xlabel(r"C IV blueshift (km s$^{-1}$): circle = Table 1 z, arrow tip = final z (approx.)")
ax.set_ylabel(r"log EW(C IV) (\AA)".replace("\\AA", "Å"))
ax.legend(fontsize=8, loc="upper right")
ax.set_title("Effect on the C IV plane, before the refit", fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "zclean_3_civ_plane.png"), dpi=150); plt.close(fig)

print("moved:", len(moved), {k: sum(1 for o in moved if o["cat"] == k) for k in COL})
print("[O III] beyond 2 px: before %d, after %d of %d" % ((np.abs(before) > 138).sum(), (np.abs(after) > 138).sum(), len(before)))
print("C IV objects changed:", int((np.abs(c["dv"]) > 20).sum()), "of", len(c),
      "; median |dv| of changed %.0f km/s" % np.median(np.abs(c["dv"][np.abs(c["dv"]) > 20])))
