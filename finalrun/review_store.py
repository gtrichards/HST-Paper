"""Write a fitter override store that holds the ADOPTED masks of every object.

    python review_store.py

The interactive fitter (open_fitter.sh) starts each object from the entry in
its override store.  The default store, ica/manual_fix_overrides.json, is the
last thing saved in the fitter, which for many objects is not the fit that was
adopted.  This writes a separate store built from the adopted record (BEST_*)
in each folder of pipeline_output/chosen_visit/fits, so that

    ./open_fitter.sh --overrides pipeline_output/final/review_overrides.json

opens every object on exactly the masks and component set that the rollout
replays used (the bottom row of the <label>_compare figures).  The default
store is not read and not changed.  An existing output file is kept as
review_overrides.json.bak_<stamp> so fits saved during review are not lost.
"""
import glob
import json
import os
import shutil
import time

FITS = "pipeline_output/chosen_visit/fits"
OUT = "pipeline_output/final/review_overrides.json"


def main():
    store, dup = {}, []
    for f in sorted(glob.glob(os.path.join(FITS, "*", "records", "BEST_*.json"))):
        r = json.load(open(f))
        o = r.get("override") or {}
        e = {k: o[k] for k in ("mask_ranges", "mask_pixels", "unmask_ranges", "unmask_pixels")
             if o.get(k)}
        if o.get("comps_use") and o["comps_use"] != "auto":
            e["forced_components"] = o["comps_use"]
        if r["name"] in store:
            dup.append(r["name"])
        if e:
            store[r["name"]] = e
    if os.path.exists(OUT):
        shutil.copy(OUT, OUT + ".bak_" + time.strftime("%Y%m%d_%H%M%S"))
    json.dump(store, open(OUT, "w"), indent=1, sort_keys=True)
    print("%d adopted objects with masks or forced components -> %s" % (len(store), OUT))
    for n in dup:
        print("  WARNING more than one BEST_ record for %s; last one used" % n)


if __name__ == "__main__":
    main()
