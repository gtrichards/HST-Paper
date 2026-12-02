"""Formal [O III] 5007 / [O II] 3727 core fits on every optical panel of the
redshift-check page; writes fit_all_narrow.json {row: best fit}."""
import json, numpy as np, warnings, sys; warnings.filterwarnings("ignore")
from scipy.optimize import curve_fit
C=299792.458
sp=json.load(open("zcheck/zcheck_spectra.json")); d={x['row']:x for x in json.load(open("zcheck/zcheck_data.json"))}
def g(x,a,mu,s): return a*np.exp(-0.5*((x-mu)/s)**2)
def model(v,c0,c1,a1,v1,s1,a2,v2,s2): return c0+c1*v/1e3+g(v,a1,v1,s1)+g(v,a2,v2,s2)
def fit(p,z):
    f=np.array([np.nan if x is None else x for x in p['f']]); lam=np.array(p['lam']) if 'lam' in p else 10**(p['l0']+np.arange(len(f))*p['step'])
    v=C*(lam/(p['lam0']*(1+z))-1); s=np.isfinite(f)&(np.abs(v)<2500); v,f=v[s],f[s]
    if len(v)<15: return None
    pk=np.nanmax(f[np.abs(v)<1500])-np.median(f)
    try: pp,cv=curve_fit(model,v,f,p0=[np.median(f),0,max(pk,1e-3)*.7,0,150,max(pk,1e-3)*.3,-150,600],bounds=([-np.inf,-np.inf,0,-1500,30,0,-2500,200],[np.inf,np.inf,np.inf,1500,450,np.inf,2500,2500]),maxfev=20000)
    except Exception: return None
    res=f-model(v,*pp); n=1.4826*np.median(np.abs(res-np.median(res)))
    return dict(dv=pp[3],err=float(np.sqrt(cv[3,3])),sig=pp[4],snr=pp[2]/n if n>0 else 0)
out={}
for r,x in d.items():
    zr=x['z']; best=None
    for p in sp.get(str(r),{}).get('panels',[]):
        if p['line'] not in ('[O III] 5007','[O II] 3727') or not ('lam' in p or p['src']=='SDSS'): continue
        q=fit(p,zr)
        if q and q['snr']>=4 and q['sig']<400 and q['err']<80 and (best is None or (p['line']=='[O III] 5007')>(best['line']=='[O III] 5007') or ((p['line']==best['line']) and q['snr']>best['snr'])):
            q.update(line=p['line'],src=p['src'].split(',')[0][:40]); best=q
    if best: out[r]=best
json.dump(out,open("fit_all_narrow.json","w"),indent=0); print("fitted",len(out),"of",len(d))
