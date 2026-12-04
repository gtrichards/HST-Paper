"""Systemic velocity from each H I profile on the page: linear baseline from the
outer channels, light smoothing, then the W50 and W20 edges found by scanning
inward from each side; systemic = edge midpoint.  Velocities are relative to the
redshift in use (Table 1), as on the page."""
import json, sys, numpy as np
from scipy.ndimage import uniform_filter1d
C=299792.458
sp=json.load(open("zcheck/zcheck_spectra.json")); d={x['row']:x for x in json.load(open("zcheck/zcheck_data.json"))}
def measure(v,f):
    o=np.argsort(v); v,f=v[o],f[o]; ch=np.median(np.diff(v))
    if ch<=0: return None
    k=max(1,int(round(15/ch))); fs=uniform_filter1d(f,k)
    # emission region: largest contiguous run above 3 sigma of an initial baseline
    for it in range(3):
        if it==0: base=np.median(fs); sd=1.4826*np.median(np.abs(fs-base)); lo=hi=None
        sig=(fs-base)>3*sd if np.ndim(base)==0 else (fs-base)>3*sd
        idx=np.where(sig)[0]
        if len(idx)<3: return None
        # group runs, merge gaps < 60 km/s
        runs=[[idx[0],idx[0]]]
        for i in idx[1:]:
            if v[i]-v[runs[-1][1]]<60: runs[-1][1]=i
            else: runs.append([i,i])
        best=max(runs,key=lambda r:np.sum(fs[r[0]:r[1]+1]-(base if np.ndim(base)==0 else base[r[0]:r[1]+1])))
        lo,hi=v[best[0]],v[best[1]]; pad=0.3*(hi-lo)+50
        out=(v<lo-pad)|(v>hi+pad)
        if out.sum()<10: return None
        p=np.polyfit(v[out],fs[out],1); base=np.polyval(p,v); sd=1.4826*np.median(np.abs((fs-base)[out]))
    y=fs-base; win=(v>=lo-pad)&(v<=hi+pad); pk=y[win].max()
    if pk<4*sd: return None
    res={}
    for frac in (0.5,0.2):
        t=frac*pk; w=np.where(win)[0]
        i1=next(i for i in w if y[i]>=t); i2=next(i for i in w[::-1] if y[i]>=t)
        # interpolate edges
        e1=np.interp(t,[y[i1-1],y[i1]],[v[i1-1],v[i1]]) if i1>0 and y[i1-1]<t else v[i1]
        e2=np.interp(t,[y[i2+1],y[i2]],[v[i2+1],v[i2]]) if i2+1<len(v) and y[i2+1]<t else v[i2]
        res[frac]=(e1,e2)
    return dict(m50=(res[.5][0]+res[.5][1])/2,w50=res[.5][1]-res[.5][0],m20=(res[.2][0]+res[.2][1])/2,w20=res[.2][1]-res[.2][0],snr=pk/sd,ch=ch)
rows=[int(a) for a in sys.argv[1:]]
for r in rows:
    x=d[r]; z=x['z']; zr=x.get('z_rev'); ned=x['ned']['z']
    rel=lambda zz: C*(zz-z)/(1+z)
    print("== %d %s  Table1 %.6f%s  NED %s (%+.0f)"%(r,x['name'],z,(" rev %.6f (%+.0f)"%(zr,rel(zr))) if zr else "",ned,rel(ned) if ned else 0))
    ms=[]
    for p in sp[str(r)]['panels']:
        if 'H I' not in p['line']: continue
        q=measure(np.array(p['v']),np.array([np.nan if a is None else a for a in p['f']],float))
        src=p['src'].split(' (NED')[0].split(' (radio')[0]
        if q: ms.append(q['m50']); print("   %-24s mid50 %+5.0f (W50 %4.0f)  mid20 %+5.0f (W20 %4.0f)  S/N %3.0f  ch %.0f"%(src[:24],q['m50'],q['w50'],q['m20'],q['w20'],q['snr'],q['ch']))
        else: print("   %-24s no clean detection"%src[:24])
    if ms: m=np.median(ms); print("   -> H I median mid50 %+.0f km/s  => z %.6f  (n=%d, spread %.0f)"%(m,(1+z)*(1+m/C)-1,len(ms),np.std(ms)))
