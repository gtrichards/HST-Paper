"""E(B-V) for every Table 1 object from IRSA's dust service (Schlafly &
Finkbeiner 2011 recalibration of SFD).  One cached JSON per object.

Role in the paper: supplies the Galactic reddening E(B-V) used by
galactic_extinction.dlogL_1450, which hst_sample.add_logL1450 adds to
log L_nu(1450 A) (Section 2.8).  This script only fetches; it computes nothing
that enters a number directly.

What is fetched, per object (row_num of Data/CIV_measurements_v23.csv):
    ebv_sandf -- IRSA column "ext SandF mean": the SFD (Schlegel, Finkbeiner &
                 Davis 1998) map recalibrated by Schlafly & Finkbeiner (2011),
                 i.e. 0.86 x SFD (the committed CSV's two columns are in that
                 ratio), and the MEAN over the query region.  This is the value
                 used.
    ebv_sfd   -- IRSA column "ext SFD mean": the original SFD value, kept for
                 reference only.
Both are in magnitudes of E(B-V).

REVIEW NOTE: no radius is passed to IrsaDust.get_query_table, and astroquery's
documented default region size is 5 degrees.  The "mean" columns are therefore
averages over a 5-degree region, not the reddening at the object's position;
IRSA also returns "ext SandF ref", the value at the position itself.  Whether
the mean or the reference value is intended should be decided and stated
(Section 2.8 does not currently describe the extinction correction at all).

The position comes from the object's IAU designation (Jhhmmss.ss+ddmmss.s), not
from a separate coordinate column, so it is only as precise as the designation
(0.01 s in RA, 0.1 arcsec in Dec) -- far finer than the dust map's ~6 arcmin
resolution, and finer still than the 5-degree region averaged (see the
REVIEW NOTE above).

Network failures are retried up to four times, five seconds apart; an object
that still fails is simply skipped (no JSON written), and a rerun fetches only
the objects without a cached file.
"""
import json, os, sys, time, warnings
warnings.filterwarnings("ignore")
import pandas as pd
from astropy.coordinates import SkyCoord
import astropy.units as u
from astroquery.ipac.irsa.irsa_dust import IrsaDust
# Usage: python fetch_ebv.py CACHE_DIR, then collect the JSON files into
# Data/EBV_SandF_v23.csv (row_num, ebv_sandf, ebv_sfd).  Needs astroquery.
# (The collecting step is not in this script; the committed CSV is the input
# that hst_sample.add_logL1450 reads.)
OUT=sys.argv[1]; os.makedirs(OUT, exist_ok=True)
t=pd.read_csv("/Users/gtr/Work/git/HST-Paper/Data/CIV_measurements_v23.csv")
def coord(des):
    """IAU designation 'Jhhmmss.ss+ddmmss.s' -> SkyCoord (ICRS).

    The designation is split at the sign of the declination: '+' or '-',
    whichever occurs (RA never contains either, so max() of the two find()
    results, one of which is -1, is the position of the sign).  RA is read as
    hours:minutes:seconds and Dec as degrees:arcmin:arcsec, the sign kept with
    the degrees.
    """
    s=des[1:]; i=max(s.find("+"),s.find("-")); ra,dec=s[:i],s[i:]
    return SkyCoord("%s:%s:%s %s:%s:%s"%(ra[0:2],ra[2:4],ra[4:],dec[0:3],dec[3:5],dec[5:]),unit=(u.hourangle,u.deg))
# One IRSA query per object; skip objects already cached in OUT.
for _,r in t.iterrows():
    fn=os.path.join(OUT,"%03d.json"%r.row_num)
    if os.path.exists(fn): continue
    for k in range(4):                      # up to four attempts
        try:
            # section="ebv" returns the reddening table; row 0 is the only row.
            # No radius is given, so IRSA's region is astroquery's default
            # (5 degrees); "mean" is the mean over that region.
            q=IrsaDust.get_query_table(coord(r.designation),section="ebv")
            rec={"row_num":int(r.row_num),"ebv_sandf":float(q["ext SandF mean"][0]),"ebv_sfd":float(q["ext SFD mean"][0])}
            json.dump(rec,open(fn,"w")); print(r.row_num,rec["ebv_sandf"],flush=True); break
        except Exception as ex:
            print("retry",r.row_num,str(ex)[:80],flush=True); time.sleep(5)
print("done")
