"""Final redshifts by rule (GTR 2026-12-04), for every measured object.
Precedence:
  2  host gas -- nearby galaxy with a detected H I profile in NED (peak >= 4 sigma
     after a baseline fit; measure_hi.py) AND a published H I redshift (NED
     21-cm entry with an uncertainty): the published value; else Herschel far-IR
     fine-structure lines (NGC 3227, NGC 4593).
     Adopted if more than 138 km/s (two pixels) from the catalog; otherwise the
     catalog stands -- host gas outranks the narrow lines either way.
  3  catalog value not a measurement (copied by Zheng et al. 2019): replaced by
     the narrow-line core (rule-1 fit, no threshold), else the published
     measurement.
  1  narrow lines -- highest-S/N [O III] 5007 core fit (else [O II] 3727):
     S/N >= 10, 50 < sigma_core < 400 km/s, error < 80 km/s, searched within
     +/-2000 km/s of the catalog z; Torrealba et al. (2012) spectra excluded
     (uncertain zero point).  Adopted if > 138 km/s from the catalog.
     Candidates rejected on inspection (misfits) are listed in REJECT.
  1b narrow-line peaks (GTR 2026-12-04) -- only where rule 1 has no qualifying
     core fit: the [O III] 5007 peak (spectrum smoothed to ~150 km/s, peak
     >= 5 sigma) agrees within 150 km/s with the H-beta or H-alpha peak; the
     mean of the agreeing peaks is adopted if it lies more than 138 km/s
     REDWARD of the catalog.  Never blueward: outflows add blueshifted [O III]
     and pull the peak blueward of systemic, so a blueward peak is not evidence
     that the catalog is too high.  Torrealba spectra excluded.
  4  otherwise the catalog value.
Writes rules_final.json."""
import json, csv, numpy as np, pandas as pd, warnings, sys; warnings.filterwarnings("ignore")
exec(open("rule_test.py").read().split("out=[]")[0].replace("T=float(sys.argv[1]) if len(sys.argv)>1 else 138","T=138"))
exec(open("measure_hi.py").read().split("rows=[int(a)")[0].split("C=299792.458",1)[1].split("sp=json.load",1)[0])
exec("def measure"+open("measure_hi.py").read().split("def measure",1)[1].split("rows=[int(a)")[0])
from astropy.coordinates import SkyCoord; import astropy.units as u
from scipy.ndimage import uniform_filter1d
mm=pd.read_csv("/Users/gtr/Work/git/HST-Paper/Data/master_catalog_v22.csv")
mc=SkyCoord(mm.ra_deg.values*u.deg, mm.dec_deg.values*u.deg)
def catz(x):
    if x['name'] in set(mm.common_name): return float(mm.set_index('common_name').loc[x['name'],'best_z'])
    s=x['des'][1:]; i=max(s.find("+"),s.find("-")); ra,dec=s[:i],s[i:]
    c=SkyCoord("%s:%s:%s %s:%s:%s"%(ra[0:2],ra[2:4],ra[4:],dec[0:3],dec[3:5],dec[5:]),unit=(u.hourangle,u.deg))
    j,sep,_=c.match_to_catalog_sky(mc); return float(mm.best_z.iloc[int(j)])
import itertools
def _peak(p, z):
    f = np.array([np.nan if x is None else x for x in p['f']], float)
    lam = np.array(p['lam']) if 'lam' in p else 10 ** (p['l0'] + np.arange(len(f)) * p['step'])
    v = C * (lam / (p['lam0'] * (1 + z)) - 1); s = np.isfinite(f); v, f = v[s], f[s]
    if len(v) < 20 or 'Torrealba' in p['src']: return None
    ch = np.median(np.diff(v)); k = max(1, int(round(150 / ch))); fs = uniform_filter1d(f, k); m = np.abs(v) < 1500
    if m.sum() < 5: return None
    i = np.argmax(np.where(m, fs, -np.inf))
    if i <= 0 or i >= len(v) - 1: return None
    out_ = np.abs(v) > 1500; base = np.median(fs[out_]) if out_.sum() > 5 else np.median(fs)
    noise = 1.4826 * np.median(np.abs(np.diff(f))) / np.sqrt(2) / np.sqrt(k)
    return (v[i], (fs[i] - base) / noise) if noise > 0 else None
def peak_rule(r, zc):
    got = {}
    for p in sp[str(r)]['panels']:
        if p['line'] in ('[O III] 5007', 'Hβ', 'Hα') and ('lam' in p or p['src'] == 'SDSS'):
            q = _peak(p, zc)
            if q and q[1] >= 5: got.setdefault(p['line'], []).append(q[0])
    vals = {k: float(np.median(v)) for k, v in got.items()}
    if '[O III] 5007' not in vals: return None
    vo = vals['[O III] 5007']; grp = ['[O III] 5007'] + [k for k in ('Hβ', 'Hα') if k in vals and abs(vals[k] - vo) <= 150]
    if len(grp) < 2: return None
    return float(np.mean([vals[k] for k in grp])), grp, {k: round(v) for k, v in vals.items()}
ZHENG={"RXS-J00057-5007","Mrk 1148","Mrk 1044","LB 1727","QSO J0623-6436","Mrk 1298","Mrk 1392","Mrk 290","Mrk 1513","LEDA 89176","2MASS J22484115-5109532","SWIFT J2325.6+2157","LEDA 2100384","2MASS J00505073+3536429","PDS 456"}
ZHENG_PUB={"RXS-J00057-5007":(0.033446,"1988AJ.....95..284D"),"QSO J0623-6436":(0.128889,"1998A&A...333...48P"),"2MASS J22484115-5109532":(0.102433,"2022ApJS..261....2K (BASS DR2)")}
FIR={"NGC 3227":0.003956,"NGC 4593":0.008444}
REJECT={"2MASS J14464593+4035057":"SDSS [O III] has two peaks; the fit takes the blue one","NGC 3516":"the two STIS spectra disagree; G430L core not systemic","3C 454.3":"only Torrealba [O III]"}
out=[]
for r,x in sorted(d.items()):
    n=x['name']; zc=catz(x)
    # host gas
    host=None
    hm=[]
    for p in sp[str(r)]['panels']:
        if 'H I' in p['line']:
            q=measure(np.array(p['v']),np.array([np.nan if a is None else a for a in p['f']],float))
            if q and q['snr']>=4: hm.append(q['m50'])
    if hm:
        pub=[float(p['Published Redshift']) for p in x.get('pubs',[]) if '21' in str(p.get('Frequency Targeted','')) and float(p.get('Published Redshift Uncertainty') or 0)>0]
        host=(float(np.median(pub)),"H I (published)") if pub else None
    if host is None and n in FIR: host=(FIR[n],"far-IR lines (Herschel)")
    best=None
    for p in sp[str(r)]['panels']:
        if p['line'] not in ('[O III] 5007','[O II] 3727') or not ('lam' in p or p['src']=='SDSS') or 'Torrealba' in p['src']: continue
        q=fit(p,zc)
        if q and q['snr']>=10 and 50<q['sig']<400 and q['err']<80:
            key=(p['line']=='[O III] 5007',q['snr'])
            if best is None or key>best[0]: best=(key,q,p['src'].split(',')[0][:40],p['line'])
    zcore=(1+zc)*(1+best[1]['dv']/C)-1 if best else None
    note=""
    if host:
        dv=C*(host[0]-zc)/(1+zc)
        zf,rule=(host[0],"2 host gas: "+host[1]) if abs(dv)>138 else (zc,"4 catalog (host gas agrees)")
    elif n in ZHENG:
        if best: zf,rule=zcore,"3 not a measurement -> %s core (%s)"%(best[3].split()[0]+"]" if False else best[3],best[2])
        elif n in ZHENG_PUB: zf,rule=ZHENG_PUB[n][0],"3 not a measurement -> "+ZHENG_PUB[n][1]
        else: zf,rule=zc,"4 catalog (no measurement found)"
    elif best and abs(best[1]['dv'])>138:
        if n in REJECT: zf,rule,note=zc,"4 catalog (rule-1 candidate rejected)","candidate %.6f (%+.0f, %s): %s"%(zcore,best[1]['dv'],best[2],REJECT[n])
        else: zf,rule=zcore,"1 narrow lines: %s core (%s)"%(best[3],best[2])
    else:
        pr = peak_rule(r, zc) if not best else None
        if pr and pr[0] > 138:
            zf,rule=(1+zc)*(1+pr[0]/C)-1,"1b narrow-line peaks: %s (peaks %s km/s from the catalog)"%("+".join(pr[1]),pr[2])
        else: zf,rule=zc,"4 catalog"
    out.append(dict(row=r,name=n,z_cat=zc,z_table1=x['z'],z_prev=x.get('z_rev'),z_final=round(zf,6),rule=rule,note=note,
                    fit=(dict(dv=round(best[1]['dv']),snr=round(best[1]['snr']),src=best[2],line=best[3]) if best else None)))
for o in out:
    zc_ = d[o['row']].get('zcode_table') or d[o['row']].get('zcode') or ''
    o['catsrc'] = 'W' if zc_ in ('', 'W') else zc_
json.dump(out,open("rules_final.json","w"),indent=0)
import collections; print(collections.Counter(o['rule'].split(':')[0].split(' ->')[0].split(' (')[0] for o in out))
