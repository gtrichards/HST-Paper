"""Mechanical redshift rules, applied to every measured object (2026-12-04 test).
  A  narrow lines: highest-S/N [O III] 5007 core fit (else [O II] 3727) with
     S/N >= 10, 50 < sigma_core < 400 km/s, error < 40 km/s; search +/-2000 km/s
     from the catalog z, starting at the strongest peak.  Adopt the core if it is
     more than T km/s from the catalog value.
  H  host H I: a 21-cm redshift in NED with a stated uncertainty; adopt it if it
     differs from the catalog by more than T (takes precedence over A).
Otherwise the catalog value."""
import json, csv, sys, numpy as np, pandas as pd, collections, warnings; warnings.filterwarnings("ignore")
from scipy.optimize import curve_fit
C=299792.458; T=float(sys.argv[1]) if len(sys.argv)>1 else 138
sp=json.load(open("zcheck/zcheck_spectra.json")); d={x['row']:x for x in json.load(open("zcheck/zcheck_data.json"))}
m=pd.read_csv("/Users/gtr/Work/git/HST-Paper/Data/master_catalog_v22.csv").set_index("common_name")
ov={r[0]:float(r[1]) for r in list(csv.reader(open("/Users/gtr/Work/git/HST-Paper/ica/redshift_overrides.csv")))[1:]}
def model(v,c0,c1,a1,v1,s1,a2,v2,s2): return c0+c1*v/1e3+a1*np.exp(-0.5*((v-v1)/s1)**2)+a2*np.exp(-0.5*((v-v2)/s2)**2)
def fit(p,z):
    f=np.array([np.nan if x is None else x for x in p['f']]); lam=np.array(p['lam']) if 'lam' in p else 10**(p['l0']+np.arange(len(f))*p['step'])
    v=C*(lam/(p['lam0']*(1+z))-1); s=np.isfinite(f)&(np.abs(v)<3000); v,f=v[s],f[s]
    if len(v)<15: return None
    w=np.abs(v)<2000
    if w.sum()<5: return None
    i=np.argmax(np.where(w,f,-np.inf)); pk=f[i]-np.median(f)
    try: pp,cv=curve_fit(model,v,f,p0=[np.median(f),0,max(pk,1e-3)*.7,v[i],150,max(pk,1e-3)*.3,v[i]-150,600],
                         bounds=([-np.inf,-np.inf,0,-2000,30,0,-3000,200],[np.inf,np.inf,np.inf,2000,450,np.inf,3000,3000]),maxfev=20000)
    except Exception: return None
    r=f-model(v,*pp); n=1.4826*np.median(np.abs(r-np.median(r)))
    return dict(dv=pp[3],err=float(np.sqrt(cv[3,3])),sig=pp[4],snr=pp[2]/n if n>0 else 0)
out=[]
for r,x in d.items():
    n=x['name']; zc=float(m.loc[n,'best_z']) if n in m.index else x['z']; zad=ov.get(n,x['z'])
    hi=[p for p in x.get('pubs',[]) if '21' in str(p.get('Frequency Targeted','')) and float(p.get('Published Redshift Uncertainty') or 0)>0]
    zhi=float(np.median([float(p['Published Redshift']) for p in hi])) if hi else None
    best=None
    for p in sp[str(r)]['panels']:
        if p['line'] not in ('[O III] 5007','[O II] 3727') or not ('lam' in p or p['src']=='SDSS'): continue
        q=fit(p,zc)
        if q and q['snr']>=10 and 50<q['sig']<400 and q['err']<40:
            key=(p['line']=='[O III] 5007',q['snr'])
            if best is None or key>best[0]: best=(key,q,p['src'])
    if zhi and abs(C*(zhi-zc)/(1+zc))>T: zr,rule=zhi,"H I"
    elif best and abs(best[1]['dv'])>T: zr,rule=(1+zc)*(1+best[1]['dv']/C)-1,"narrow lines"
    else: zr,rule=zc,"catalog"
    out.append(dict(row=r,name=n,zc=zc,zad=zad,zr=zr,rule=rule,d_now=C*(zr-zad)/(1+zad),d_cat=C*(zr-zc)/(1+zc),
                    src=(best[2][:40] if best and rule=="narrow lines" else ""),hi_n=len(hi)))
R=pd.DataFrame(out); R.to_json("rule_test_T%d.json"%T,orient="records",indent=0)
print("T=%d km/s:"%T, R.rule.value_counts().to_dict(), " within 1 px of current:",(abs(R.d_now)<=69).sum(),"/",len(R))
