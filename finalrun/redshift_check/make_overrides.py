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
RT={"1b":"Rule 1b (narrow-line peaks, redward only): ","1":"Rule 1 (narrow lines): ","2":"Rule 2 (host gas): ","3":"Rule 3 (catalog value not a measurement, Zheng et al. 2019): ","4":"Rule 4 (catalog): "}
new=[]
for o in R:
    key=str(q.loc[o['row'],'name_mast_key']); zq=float(q.loc[o['row'],'z'])
    if abs(C*(o['z_final']-zq)/(1+zq))<=20: continue
    r0="1b" if o['rule'].startswith("1b") else o['rule'][0]; f=o['fit']
    if r0=="1b":
        src=o['rule'].split(': ',1)[1].split(' (peaks')[0]+" peaks (our measurement)"
        note=RT["1b"]+o['rule'].split(': ',1)[1]+". Applied under GTR's rules (2026-12-04; finalrun/redshift_check/apply_rules.py)."
        new.append([key,"%.6f"%o['z_final'],src[:80],note,"2026-12-04T00:00:00Z"]); continue
    src=o['rule'].split(': ',1)[1] if ': ' in o['rule'] else o['rule'].split('-> ',1)[1] if '-> ' in o['rule'] else "catalog"
    note=RT[r0]
    if f and 'core' in o['rule']: note+="%s core %+d km/s from the catalog z %.6f (S/N %d, %s), our fit. "%(f['line'],f['dv'],o['z_cat'],f['snr'],f['src'])
    if r0=="2": note+="%s, %.6f; catalog %.6f. "%(src,o['z_final'],o['z_cat'])
    if r0=="3" and 'core' not in o['rule']: note+="published measurement %s. "%src
    if r0=="4": note+="catalog value %.6f restored (the pipeline queue held an earlier override). "%o['z_cat']
    note+="Applied under GTR's rules (2026-12-04; finalrun/redshift_check/apply_rules.py)."
    new.append([key,"%.6f"%o['z_final'],src[:80],note,"2026-12-04T00:00:00Z"])
new.append(oldrows["LEDA 82580"])
with open(P,"w",newline="") as fh: w=csv.writer(fh); w.writerow(hdr); w.writerows(new)
print("overrides:",len(new))
