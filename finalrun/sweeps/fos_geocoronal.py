"""Read-only survey: offset of geocoronal Ly-alpha in every staged FOS exposure that covers it."""
import numpy as np,glob,os,sys,csv,warnings
warnings.filterwarnings("ignore")
import pandas as pd
from astropy.io import fits
from astropy.table import Table
from scipy.optimize import curve_fit
c=299792.458; L0=1215.67
def g(x,a,b,A,x0,s): return a+b*(x-x0)+A*np.exp(-0.5*((x-x0)/s)**2)
q=pd.read_csv("pipeline_output/work_queue.csv")
csv.field_size_limit(10**9); mm={int(r["folder"][:3]):r["manmask"] for r in csv.DictReader(open("/Users/gtr/Work/git/HST-Paper/Data/decisions.csv")) if r["folder"][:3].isdigit()}
rows=[]
for d in sorted(glob.glob("pipeline_output/chosen_visit/stage/[0-9][0-9][0-9]_FOS")):
    i=int(os.path.basename(d)[:3]); x=q[q.order==i]
    name=x.name_pub.iloc[0] if len(x) else "?"
    stem=[s for s in str(x.stems.iloc[0]).split(";") if s.endswith("_FOS")] if len(x) else []
    p="pipeline_output/chosen_visit/rebin/%s.fits"%(stem[0] if stem else "")
    z=float(np.nanmedian(np.asarray(Table.read(p)["Redshift"],float))) if os.path.exists(p) else np.nan
    for c0 in sorted(glob.glob(d+"/*_c0f.fits")):
        c1=c0.replace("_c0f","_c1f")
        if not os.path.exists(c1): continue
        h=fits.getheader(c1,0); W=np.atleast_2d(fits.getdata(c0)); F=np.atleast_2d(fits.getdata(c1))
        w=np.asarray(W[-1],float); f=np.asarray(F[-1],float); k=w>0; w,f=w[k],f[k]; o=np.argsort(w); w,f=w[o],f[o]
        civ=1549.48*(1+z); has_civ=bool(w.min()<civ-20 and w.max()>civ+20) if np.isfinite(z) else None
        rec=dict(index=i,name=name,manmask=mm.get(i),z=round(z,4),root=os.path.basename(c0)[:9],grating=h.get("FGWA_ID"),det=h.get("DETECTOR"),aper=h.get("APER_ID"),date=str(h.get("DATE-OBS")).strip(),wmin=round(w.min()),wmax=round(w.max()),covers_civ=has_civ)
        if w.min()<L0-30 and w.max()>L0+30:
            k=(w>L0-28)&(w<L0+28); step=np.median(np.diff(w[k]))
            try:
                p0=[np.median(f[k]),0,f[k].max()-np.median(f[k]),w[k][np.argmax(f[k])],max(2*step,1.0)]
                pp,cv=curve_fit(g,w[k],f[k],p0=p0,maxfev=20000)
                res=f[k]-g(w[k],*pp); snr=pp[2]/np.std(res)
                own=abs(L0*(1+z)-L0)<25 if np.isfinite(z) else False
                rec.update(lya_centre=round(pp[3],2),lya_err=round(float(np.sqrt(cv[3,3])),2),offset_A=round(pp[3]-L0,2),offset_px=round((pp[3]-L0)/step,2),sigma_A=round(abs(pp[4]),2),peak_snr=round(float(snr),1),step_A=round(step,2),kms_at_civ=round(c*(pp[3]-L0)/civ) if np.isfinite(z) else None,blend_with_quasar_lya=own)
            except Exception as ex: rec.update(lya_centre=None)
        rows.append(rec)
t=pd.DataFrame(rows); t.to_csv(sys.argv[1],index=False)
print("FOS stage folders:",t["index"].nunique(),"exposures:",len(t)); print(t.grating.value_counts().to_dict())
m=t[t.lya_centre.notna()&(t.peak_snr>5)]
print("exposures with geocoronal Ly-alpha measured (peak S/N>5):",len(m),"in",m["index"].nunique(),"objects"); print(m.groupby("grating").offset_A.describe().round(2).to_string()); print(m.groupby("grating").offset_px.describe().round(2).to_string())
pd.set_option("display.width",250)
print(m[m.covers_civ==True].sort_values("offset_A")[["index","name","manmask","z","root","grating","aper","date","offset_A","lya_err","offset_px","sigma_A","peak_snr","kms_at_civ","blend_with_quasar_lya"]].to_string(index=False))
