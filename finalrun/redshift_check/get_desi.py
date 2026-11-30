"""Fetch DESI DR1 healpix coadds holding our objects, keep only the target's
spectrum (B, R, Z arms: wavelength, flux, ivar), delete the large file."""
import json, os, subprocess, numpy as np
from astropy.io import fits
D=os.path.dirname(os.path.abspath(__file__))
hits=json.load(open(os.path.join(D,"..","desi_hits.json"))); done=set()
for row,name,z,recs in hits:
    # one file per object: prefer bright, then dark, then backup
    recs=sorted(recs,key=lambda a:{"bright":0,"dark":1,"backup":2}.get(a["program"],3))
    a=recs[0]; k=(a["survey"],a["program"],a["healpix"])
    url="https://data.desi.lbl.gov/public/dr1/spectro/redux/iron/healpix/%s/%s/%d/%d/coadd-%s-%s-%d.fits"%(a["survey"],a["program"],a["healpix"]//100,a["healpix"],a["survey"],a["program"],a["healpix"])
    big=os.path.join(D,"tmp_coadd.fits"); out=os.path.join(D,"%03d_desi_%d.fits"%(row,a["targetid"]))
    if os.path.exists(out): continue
    subprocess.run(["curl","-s","-m","3000","-o",big,url],check=True)
    h=fits.open(big); fm=h["FIBERMAP"].data; i=int(np.where(fm["TARGETID"]==a["targetid"])[0][0])
    hl=[fits.PrimaryHDU(header=fits.Header({"TARGETID":a["targetid"],"Z_DESI":a["z"],"PROGRAM":a["program"],"ROW":row,"OBJECT":name,"VACUUM":True,"SOURCE":"DESI DR1 iron healpix coadd"}))]
    for arm in ("B","R","Z"):
        hl.append(fits.BinTableHDU.from_columns([fits.Column(name="WAVE",format="D",array=h[arm+"_WAVELENGTH"].data),
                                                 fits.Column(name="FLUX",format="E",array=h[arm+"_FLUX"].data[i]),
                                                 fits.Column(name="IVAR",format="E",array=h[arm+"_IVAR"].data[i])],name=arm))
    fits.HDUList(hl).writeto(out,overwrite=True); h.close(); os.remove(big)
    print(row,name,"saved",os.path.basename(out),flush=True)
print("done")
