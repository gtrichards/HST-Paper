"""Read-only: wavelength offset of each FOS G160L exposure relative to the G190H/G270H exposures of the same object, by cross-correlation over their overlap."""
import numpy as np,glob,os,warnings,sys
warnings.filterwarnings("ignore")
import pandas as pd
from astropy.io import fits
from scipy.ndimage import gaussian_filter1d, median_filter
t=pd.read_csv("pipeline_output/final/fos_geocoronal_lya.csv")
def load(d,root):
    W=np.atleast_2d(fits.getdata("%s/%s_c0f.fits"%(d,root))); F=np.atleast_2d(fits.getdata("%s/%s_c1f.fits"%(d,root))); E=np.atleast_2d(fits.getdata("%s/%s_c2f.fits"%(d,root)))
    w,f,e=[np.asarray(x[-1],float) for x in (W,F,E)]; k=(w>1100)&(e>0)&np.isfinite(f); o=np.argsort(w[k]); return w[k][o],f[k][o],e[k][o]
out=[]
for i in sorted(t[t.grating=="L15"]["index"].unique()):
    d="pipeline_output/chosen_visit/stage/%03d_FOS"%i; x=t[t["index"]==i]; z=x.z.iloc[0]
    hs=x[x.grating.isin(["H19","H27"])]
    if not len(hs) or not np.isfinite(z): continue
    for _,l in x[x.grating=="L15"].iterrows():
        wl,fl,el=load(d,l.root)
        for gr in ("H19","H27"):
            hh=hs[hs.grating==gr]
            if not len(hh): continue
            # average the H exposures on a common grid
            ws,fs=[],[]
            for _,h in hh.iterrows():
                a,b,c_=load(d,h.root); ws.append(a); fs.append(b)
            lo=max(max(a.min() for a in ws),wl.min())+15; hi=min(min(a.max() for a in ws),wl.max())-15
            if hi-lo<150: continue
            grid=np.arange(lo,hi,0.25); H=np.mean([np.interp(grid,a,b) for a,b in zip(ws,fs)],axis=0)
            Hs=gaussian_filter1d(H,sigma=(7.0/2.355)/0.25)        # to G160L resolution, ~7 A FWHM
            def norm(y):
                c=median_filter(y,size=int(300/0.25)|1,mode="nearest"); return y/c-1.0
            hn=norm(Hs); lags=np.arange(-15,15.01,0.25); cc=[]
            for L in lags:
                ln=norm(np.interp(grid,wl+(-L),fl))     # shift the L15 spectrum by -L: L is how far L15 reads RED of H
                m=slice(int(20/0.25),-int(20/0.25)); cc.append(np.corrcoef(hn[m],ln[m])[0,1])
            cc=np.array(cc); j=np.argmax(cc)
            # parabolic refinement
            if 0<j<len(cc)-1:
                den=cc[j-1]-2*cc[j]+cc[j+1]; best=lags[j]+0.25*0.5*(cc[j-1]-cc[j+1])/den if den!=0 else lags[j]
            else: best=lags[j]
            civ=1549.48*(1+z); mid=0.5*(lo+hi)
            out.append(dict(index=i,name=x.name.iloc[0],manmask=x.manmask.iloc[0],z=z,l15=l.root,date=l.date,vs=gr,n_h=len(hh),overlap="%d-%d"%(lo,hi),civ_obs=round(civ),civ_in_overlap=bool(lo<civ<hi),L15_minus_H_A=round(float(best),2),peak_cc=round(float(cc[j]),3),cc_at_0=round(float(cc[np.argmin(abs(lags))]),3),kms=round(299792.458*best/mid),geocoronal_A=l.offset_A if (l.peak_snr>=5 and 4<l.sigma_A<9) else np.nan))
r=pd.DataFrame(out); pd.set_option("display.width",250); print(r.to_string(index=False))
g=r[r.peak_cc>0.8]; print("\npairs with correlation > 0.8: %d; offset median %+.2f A, mean %+.2f, min %+.2f, max %+.2f"%(len(g),g.L15_minus_H_A.median(),g.L15_minus_H_A.mean(),g.L15_minus_H_A.min(),g.L15_minus_H_A.max()))
r.to_csv("pipeline_output/final/fos_g160l_vs_h.csv",index=False)
