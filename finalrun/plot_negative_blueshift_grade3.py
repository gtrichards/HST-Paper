"""Grade-3 objects with a large negative C IV blueshift, one panel each.

    python plot_negative_blueshift_grade3.py [--below -500] [--out DIR]

Selection: manmask 3 in Data/CIV_measurements_v23.csv and CIV_blue below the
threshold (default -500 km/s, the value used in Section 2.9).  Ordered from
most negative.

Each panel is cut, unchanged, from the figure saved with the adopted fit
(BEST_*.png in pipeline_output/chosen_visit/fits/<folder>/): the panel that
shows the data (grey), the reconstruction (red), the continuum (magenta), the
C IV rest wavelength (black dashes) and the half-flux wavelength (blue
dashes).  Nothing is refitted.  The object is matched to its folder by the
blueshift in the adopted record, which must equal the table value.

Writes  <out>/negative_blueshift_grade3.png  and  .csv ; refuses to overwrite.
"""
import argparse
import glob
import json
import os

import pandas as pd
from PIL import Image, ImageDraw

from make_review_compare import PANELS, _font, crop

PAPER = "/Users/gtr/Work/git/HST-Paper"
FITS = "pipeline_output/chosen_visit/fits"
EW_PANEL = [p for p in PANELS if p[0] == "equivalent width"][0]
NCOL, PANEL_W, PAD, LABEL = 4, 520, 12, 50


def adopted_records():
    """{civ_blue rounded: (folder, png)} for every adopted fit."""
    out = {}
    for js in glob.glob(os.path.join(FITS, "*", "records", "BEST_*.json")):
        rec = json.load(open(js))
        png = js.replace("/records/", "/")[:-5] + ".png"
        out[round(rec["result"]["civ_blue"], 3)] = (js.split("/")[-3], png)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--below", type=float, default=-500.0)
    ap.add_argument("--out", default=os.path.join(PAPER, "Figures", "negative_blueshift_20261231"))
    a = ap.parse_args()

    t = pd.read_csv(os.path.join(PAPER, "Data", "CIV_measurements_v23.csv"))
    sel = t[(t.CIVgood_manmask == 3) & (t.CIV_blue < a.below)].sort_values("CIV_blue")
    recs = adopted_records()

    rows, cuts = [], []
    for _, r in sel.iterrows():
        folder, png = recs[round(r.CIV_blue, 3)]          # KeyError = table and records disagree
        rows.append(dict(index=folder[:3], folder=folder, row_num=r.row_num, name=r.common_name,
                         z=r.z, instrument=r.instrument, CIV_blue=r.CIV_blue, CIV_EW=r.CIV_EW,
                         figure=png))
        p = crop(Image.open(png).convert("RGB"), EW_PANEL[1], EW_PANEL[2])
        cuts.append(p.resize((PANEL_W, int(p.height * PANEL_W / p.width)), Image.LANCZOS))

    os.makedirs(a.out, exist_ok=True)
    png_out = os.path.join(a.out, "negative_blueshift_grade3.png")
    csv_out = png_out[:-4] + ".csv"
    for f in (png_out, csv_out):
        if os.path.exists(f):
            raise SystemExit("exists, not overwritten: " + f)

    n = len(cuts)
    nrow = (n + NCOL - 1) // NCOL
    h = max(c.height for c in cuts)
    top = 46
    canvas = Image.new("RGB", (PAD + NCOL * (PANEL_W + PAD), top + nrow * (LABEL + h + PAD)), "white")
    d = ImageDraw.Draw(canvas)
    d.text((PAD, 10), "Grade-3 (manmask 3) objects with C IV blueshift below %.0f km/s: "
           "adopted fits, rest wavelength" % a.below, fill="black", font=_font(22))
    for i, (row, c) in enumerate(zip(rows, cuts)):
        x = PAD + (i % NCOL) * (PANEL_W + PAD)
        y = top + (i // NCOL) * (LABEL + h + PAD)
        d.text((x, y), "%s  %s  (%s)" % (row["index"], row["name"], row["instrument"]),
               fill="black", font=_font(19))
        d.text((x, y + 24), "z = %.4f    blueshift %.0f km/s    EW %.0f A"
               % (row["z"], row["CIV_blue"], row["CIV_EW"]), fill="black", font=_font(17))
        canvas.paste(c, (x, y + LABEL))
    canvas.save(png_out)
    pd.DataFrame(rows).to_csv(csv_out, index=False)
    print("%d objects -> %s" % (n, png_out))
    print(pd.DataFrame(rows)[["index", "name", "instrument", "z", "CIV_blue", "CIV_EW"]].to_string(index=False))


if __name__ == "__main__":
    main()
