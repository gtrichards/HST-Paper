import json,glob,numpy as np,os,sys,io,contextlib,warnings
warnings.filterwarnings("ignore")
sys.path.insert(0,"."); sys.path.insert(0,"/Users/gtr/Work/git/HST-Paper")
from build_review_queue import dciv
from astropy.table import Table
idx=int(sys.argv[1]); LABEL=sys.argv[2] if len(sys.argv)>2 else "maskfix"   # which replay is NOW: maskfix (default) or g160l
d=glob.glob("pipeline_output/chosen_visit/fits/%03d_*"%idx)[0]
for f in sorted(glob.glob(d+"/records/*.json")):
    r=json.load(open(f)); o=r.get("override") or {}
    if "BEST" in f or LABEL in f: print(os.path.basename(f)[:-5], r.get("when_utc","")[:16], "%.1f / %.2f"%(r["result"]["civ_blue"],r["result"]["civ_ew"]), "ranges",[[round(a,1),round(b,1)] for a,b in o.get("mask_ranges") or []],"px",len(o.get("mask_pixels") or []),"unmask",len(o.get("unmask_pixels") or []),o.get("comps_use"), "veto",r["civ_subcontinuum"].get("n_px"),r["civ_subcontinuum"].get("worst_frac"), {k:(v.get("measured"),round(v.get("logL") or float("nan"),2)) for k,v in r["monochromatic"].items() if k in("1450","1700")}, "D %.2f"%dciv(r["result"]["civ_blue"],r["result"]["civ_ew"]), r.get("redshift_check_kms"), r.get("windows"))
fn=sorted(glob.glob(d+"/records/iter*_%s.json"%LABEL))[-1]; r=json.load(open(fn)); name=r["name"]; o=r["override"] or {}
t=Table.read("pipeline_output/chosen_visit/rebin/%s.fits"%name); w=np.asarray(t["Rest-frame Wavelength"],float); f=np.asarray(t["Coadded Flux (Arbitrary Units)"],float); e=np.asarray(t["Coadded Flux Errors"],float); g=np.isfinite(f)&(e>0)
def sc(x):
    dd=np.diff(x); return 1.4826*np.median(np.abs(dd-np.median(dd)))/np.sqrt(2)
gg=g&(w>1500)&(w<1600); ww=w[gg]; i=np.where(np.diff(ww)>0.5)[0]
print("data %.1f-%.1f z %.5f; C IV px %d (%.1f-%.1f); gaps %s"%(w[g].min(),w[g].max(),r["result"]["z"],gg.sum(),ww.min(),ww.max(),[(round(float(ww[k]),1),round(float(ww[k+1]),1)) for k in i]))
for a,b in ((1445,1465),(1500,1530),(1535,1560),(1560,1600),(1690,1710)):
    k=g&(w>a)&(w<b)
    if k.sum()>3: print("  %d-%d: n=%d S/N per px %.1f, px<=0: %d"%(a,b,k.sum(),np.median(f[k])/sc(f[k]),(f[k]<=0).sum()))
os.environ["HSTICA_REBIN"]=os.path.abspath("pipeline_output/chosen_visit/rebin"); os.environ["QT_QPA_PLATFORM"]="offscreen"
with contextlib.redirect_stdout(io.StringIO()):
    from ica.manual_fix_gui import _make_processor
    p=_make_processor(os.environ["HSTICA_REBIN"])
for lab,oo in (("NOW masks",o),("none",{})):
  for c in ("low","mod","high"):
    with contextlib.redirect_stdout(io.StringIO()):
        x=p.fit_for_gui(name, oo.get("mask_ranges"), oo.get("mask_pixels"), c, oo.get("unmask_ranges"), oo.get("unmask_pixels"))
    W,F,E,M=x["wave_arb"],x["flux_arb"],x["errs_arb"],x["mask_arb"]; md=np.interp(W,x["wave_ica"],x["flux_ica"]); ok=np.isfinite(F)&(E>0)&(M==0)
    def wing(a,b):
        k=ok&(W>a)&(W<b); return (F[k]-md[k]).mean()/(sc(F[k])/np.sqrt(k.sum())) if k.sum()>8 else np.nan
    k=ok&(W>1250)&(W<1700); q=lambda a,b: md[ok&(W>a)&(W<b)].mean()/F[ok&(W>a)&(W<b)].mean() if (ok&(W>a)&(W<b)).sum()>8 else np.nan
    print("%-10s %-4s %7.1f / %6.2f D %.2f wings %+.1f / %+.1f  scatter %.2f  model/data SiIV %.2f cont %.2f CIV %.2f HeII %.2f CIII] %.2f"%(lab,c,x["civ_blue"],x["civ_ew"],dciv(x["civ_blue"],x["civ_ew"]),wing(1500,1549.48),wing(1549.48,1600),np.std(F[k]-md[k])/sc(F[k]),q(1380,1420),q(1445,1465),q(1500,1600),q(1625,1655),q(1880,1930)))
