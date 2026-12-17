import json,glob,numpy as np,os,sys
sys.path.insert(0,".")
from build_review_queue import dciv
from astropy.table import Table
idx=int(sys.argv[1])
d=glob.glob("pipeline_output/chosen_visit/fits/%03d_*"%idx)[0]; fn=sorted(glob.glob(d+"/records/iter*_gtr_maskfix.json"))[-1]; r=json.load(open(fn)); s=r["civ_subcontinuum"]
t=Table.read("pipeline_output/chosen_visit/rebin/%s.fits"%r["name"]); w=np.asarray(t["Rest-frame Wavelength"],float); f=np.asarray(t["Coadded Flux (Arbitrary Units)"],float); e=np.asarray(t["Coadded Flux Errors"],float); g=np.isfinite(f)&(e>0)
def sc(x):
    dd=np.diff(x); return 1.4826*np.median(np.abs(dd-np.median(dd)))/np.sqrt(2)
print(os.path.basename(fn),"veto",s.get("n_px"),s.get("worst_frac"),s.get("ranges"),"| data %.1f-%.1f; z %.5f"%(w[g].min(),w[g].max(),r["result"]["z"]),r.get("redshift_check_kms"))
for a,b in ((1445,1465),(1500,1530),(1535,1560),(1560,1600),(1690,1710)):
    k=g&(w>a)&(w<b)
    if k.sum()>3: print("  %d-%d: n=%d S/N per px %.1f, px<=0: %d"%(a,b,k.sum(),np.median(f[k])/sc(f[k]),(f[k]<=0).sum()))
gg=g&(w>1500)&(w<1600); ww=w[gg]; i=np.where(np.diff(ww)>0.5)[0]; print("gaps:",[(round(float(ww[k]),1),round(float(ww[k+1]),1)) for k in i])
st=json.load(open("pipeline_output/final/review_overrides.json")).get(r["name"],{}); print("ranges:",[[round(a,1),round(b,1)] for a,b in st.get("mask_ranges",[]) or []],"pixels",len(st.get("mask_pixels",[]) or []),"unmask",len(st.get("unmask_pixels",[]) or []),st.get("forced_components"))
print({k:(v.get("measured"),round(v.get("logL") or float("nan"),2)) for k,v in r["monochromatic"].items() if k in("1450","1700")},"D_CIV %.2f"%dciv(r["result"]["civ_blue"],r["result"]["civ_ew"]))
