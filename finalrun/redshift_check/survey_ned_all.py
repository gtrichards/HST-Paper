"""List every spectrum NED's NEDspectra page offers for each object (FITS and
text), so formats astroquery's get_spectra skips (e.g. UZC .txt) are found."""
import json, re, urllib.request, urllib.parse, time, os
W=os.path.expanduser("~/Work/projects/hstica/finalrun")
d=json.load(open(W+"/redshift_check_work/zcheck/zcheck_data.json"))
out={}
for x in d:
    nm=(x.get('ned') or {}).get('name') or x['name']
    u="https://ned.ipac.caltech.edu/cgi-bin/NEDspectra?objname=%s&extend=multi&detail=0&preview=0&numpp=100&refcode=ANY&bandpass=ANY&line=ANY"%urllib.parse.quote(nm)
    for k in range(3):
        try: t=urllib.request.urlopen(u,timeout=90).read().decode('latin1'); break
        except Exception: time.sleep(5); t=""
    files=sorted(set(re.findall(r'spc1/[^"\' <>]*?\.(?:txt|fits\.gz|fits|fit)',t)))
    files=[f for f in files if not f.endswith('_NED.txt')]
    out[x['row']]={"name":x['name'],"ned_name":nm,"files":files}
json.dump(out,open("ned_all_listing.json","w"),indent=0)
print("objects with any NED spectrum:",sum(1 for v in out.values() if v['files']))
