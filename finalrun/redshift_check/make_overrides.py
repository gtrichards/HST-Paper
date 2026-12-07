"""Write ica/redshift_overrides.csv from rules_final.json (apply_rules.py).
One entry per object whose final redshift differs from the pipeline's catalog
value (work_queue z) by more than 20 km/s; keyed by the pipeline name
(name_mast_key).  The unmeasured LEDA 82580 keeps its rule-3 replacement."""
import csv, json, pandas as pd
C=299792.458
q=pd.read_csv("/Users/gtr/Work/git/HST-Paper/archive/provenance/work_queue.csv").set_index("row_num")
R=json.load(open("rules_final.json"))
P="/Users/gtr/Work/git/HST-Paper/ica/redshift_overrides.csv"
old=list(csv.reader(open(P))); hdr=old[0]; oldrows={r[0]:r for r in old[1:]}
RT={"1c":"Rule 1c (Balmer peak within the red half of [O III]): ","1b":"Rule 1b (lower bound from line peaks): ",
    "1":"Rule 1 (narrow lines): ","2":"Rule 2 (host gas): ","4":"Rule 4 (catalog): "}
new=[]
for o in R:
    key=str(q.loc[o['row'],'name_mast_key']); zq=float(q.loc[o['row'],'z'])
    if abs(C*(o['z_final']-zq)/(1+zq))<=20: continue
    rl=o['rule']; r0="1c" if rl.startswith("1c") else "1b" if rl.startswith("1b") else rl[0]; f=o['fit']
    if r0=="1": src="%s core (%s), our fit"%(f['line'],f['src']); note=RT["1"]+"%s core %+d km/s from the catalog z %.6f (S/N %d, %s), our fit."%(f['line'],f['dv'],o['z_cat'],f['snr'],f['src'])
    elif r0 in ("1c","1b"): src=rl.split(":",1)[0][3:]+" (our peak measurements)"; note=RT[r0]+rl.split(": ",1)[1]+"."
    elif r0=="2": src=rl.split(": ",1)[1]; note=RT["2"]+"%s, %.6f; catalog %.6f."%(src,o['z_final'],o['z_cat'])
    else: src="catalog"; note=RT["4"]+"catalog value %.6f (the pipeline queue held a different, superseded value)."%o['z_cat']
    note+=" Applied under GTR's rules (2026-12-04; finalrun/redshift_check/apply_rules.py)."
    new.append([key,"%.6f"%o['z_final'],src[:80],note,"2026-12-04T00:00:00Z"])
# Rule-4 objects whose co-added product carries an older redshift (a withdrawn
# override baked in; reported by the fitting session 2026-12-06): the pipeline
# would use the product's value, so the catalog value is written explicitly.
PRODUCT_Z = {"ESO 113-45": 0.045859, "LEDA 52314": 0.129, "PG1322+659": 0.168, "QSO B1626+5529": 0.1322,
             "Z 291-51": 0.028107, "Mrk 1392": 0.0359, "Mrk 290": 0.0302}
have = {r_[0] for r_ in new}
for o in R:
    key = str(q.loc[o['row'], 'name_mast_key'])
    if key in PRODUCT_Z and key not in have and abs(C*(o['z_final']-PRODUCT_Z[key])/(1+PRODUCT_Z[key])) > 1:
        new.append([key, "%.6f" % o['z_final'], "catalog (rule 4)",
                    "Rule 4 (catalog): catalog value %.6f; the co-added product carries an older value %.6f (a withdrawn override), so it is written here explicitly." % (o['z_final'], PRODUCT_Z[key]),
                    "2026-12-06T00:00:00Z"])
new.append(oldrows["LEDA 82580"])
with open(P,"w",newline="") as fh: w=csv.writer(fh); w.writerow(hdr); w.writerows(new)
print("overrides:",len(new))
