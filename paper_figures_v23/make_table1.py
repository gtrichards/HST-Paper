"""
Table 1 (v23): the measured sample, one row per measured object.

Built from Data/CIV_measurements_v23.csv.  Numbering (# = RA order, the v22
row_num), designations, instruments and the SDSS / Flags columns come from
the v22 catalogue.

ROWS (GTR, 2026-12-31): the measured objects only (grade 2 or 3, 361 at the
time of writing).  The objects with spectra but no measurement are listed in
Tables/table_excluded_v23.tex (finalrun/build_excluded_table.py).

z: the redshift used in the fits, which is asserted equal to the redshift
rules' z_final (finalrun/redshift_check/rules_final.json) for every row.
Its superscript names where the value comes from (footnote a): the catalogue
source, or, for an object whose redshift a rule changed, the rule (O, H, P,
G; see RULE_CODE).

MERGED WITH TABLE 2 (GTR, 2026-10-30): the measurement columns -- Blueshift,
EW, D_CIV, log L -- sit in this table, which is rotated to landscape.
make_table2.py is left working, so the split version can be restored.

Usage:   PYTHONPATH=~/Work/git python make_table1.py
Output:  Tables/table1_master_sample_v23.tex
         Tables/table1_master_sample_v23.csv  (same rows, with the full
                                               literature source string for z)
"""

import json
import os
import re
import sys
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
import astropy.units as u

from hst_sample import designation_to_coord, add_logL1450

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "Data")
OUT_DIR = os.path.join(HERE, "..", "Tables")
OVERRIDES = os.path.join(HERE, "..", "ica", "redshift_overrides.csv")
#: The redshift rules' output (Section 2.5): one entry per object with a
#: final redshift, keyed by row_num ("row"), with the catalogue value z_cat,
#: the adopted z_final, the rule that set it and, for catalogue values, the
#: catalogue it came from (catsrc).
RULES = os.path.join(HERE, "..", "finalrun", "redshift_check", "rules_final.json")

#: Superscript for an object whose redshift was CHANGED by a rule (z_final
#: differs from the catalogue value z_cat), keyed by the start of the rule
#: text in rules_final.json.  GTR, 2026-12-31: flag the changed objects by
#: the rule that set them, not every object that has an override entry.
RULE_CODE = [("1 narrow lines", "O"),     # [O III] 5007 core
             ("1c ", "H"),                # Balmer-line peak
             ("1b ", "P"),                # lower bound: lowest line peak
             ("2 host gas", "G")]         # host-galaxy gas (H I, far-IR)
#: Superscript for a catalogue value restored by the redshift review (an
#: override entry whose value equals z_cat), by the catalogue the review
#: names.  "W" is Wu & Shen, which carries no superscript.
CATSRC_CODE = {"W": "", "S": "S", "N": "N", "B": "B", "K": "K", "L": "L",
               "BASS": "X"}

#: Trevor McCaffrey's C IV distance, as used in make_table2.py and Fig 6a.
CIVDIST_DIR = os.path.expanduser("~/Work/git/CIV_Distance/")
sys.path.insert(0, CIVDIST_DIR)
from CIVfunctions import CIV_distance
from civ_distance_ext import civ_distance, EXTEND_CURVE


def norm(name):
    """Name key for matching: lower case, letters and digits only."""
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


#: The legacy compilation (HST_CIV_Sulentic2007_HSLA2018.csv, column z_src)
#: records most individual literature redshifts as arXiv links.  Each was
#: looked up (arXiv + doi.org) and is cited here by its refs.bib key.
#: Zheng et al. (2019, arXiv:1710.10703) supplied 16 objects in the legacy
#: compilation, but it is a Milky Way absorption-line study whose target table
#: copies catalogue redshifts -- not a redshift source (GTR, 2026-11-30).  Those
#: objects are attributed to the catalogue the redshift review names (see
#: final_code in main) or, where the value equals NED's preferred redshift,
#: to NED (code N).  The rest are listed
#: object by object under L.
ZHENG = "https://arxiv.org/pdf/1710.10703.pdf"
LIT_CITE = {
    "https://arxiv.org/pdf/1506.00635.pdf": r"\citealt{Koch2015}",
    "https://arxiv.org/pdf/1507.06317.pdf": r"\citealt{Richter2016}",
    "https://arxiv.org/pdf/2108.11958.pdf": r"\citealt{Fox2021}",
    "Muzahid+2018,MNRAS": r"\citealt{Muzahid2018}",   # COS-Weak: likely, not confirmed
    "DR7": r"SDSS DR7, \citealt{Schneider2010}",
    "Borisov, Voikhanskaya & Fabrika 1991": r"Borisov, Voikhanskaya \& Fabrika (1991)",
    "http://quasar.square7.ch/fqm/1411+442.html": r"web compilation, not a refereed source",
    "nan": r"no source recorded",
}


def z_code(row):
    """Superscript code for the master-catalogue source of the redshift.

    Objects with an override entry get the placeholder "O" here; final_code
    in main() replaces it by the rule or the catalogue the redshift review
    names.
    """
    if row["z_revised"]:
        return "O"                       # placeholder, resolved in final_code
    src = row["z_source"]
    if src == "W":
        return ""                        # Wu & Shen (2022): no superscript
    if src in ("B", "K"):
        return src                       # RM compilations / Kaspi+2000
    # src == '*': the legacy compilation; name its own source
    leg = str(row["z_src_legacy"])
    if leg == "Sul":
        return "S"
    if leg == "NED":
        return "N"
    if leg == ZHENG:
        return "N"                       # value = NED preferred; see ZHENG note
    return "L"                           # an individual literature value


def main():
    t = pd.read_csv(os.path.join(DATA, "CIV_measurements_v23.csv"))

    # master catalogue, matched by position, for the redshift source columns
    mc = pd.read_csv(os.path.join(DATA, "master_catalog_v22.csv"))
    c_t = SkyCoord([designation_to_coord(d) for d in t["designation"]])
    c_m = SkyCoord(mc["ra_deg"].values * u.deg, mc["dec_deg"].values * u.deg)
    idx, sep, _ = c_t.match_to_catalog_sky(c_m)
    assert sep.arcsec.max() < 1 and len(set(idx)) == len(t)
    for col in ["z_source", "z_src_legacy", "best_z"]:
        t[col] = mc[col].values[idx]
    t["name_v22"] = mc["common_name"].values[idx]   # before the name overrides

    # objects whose redshift was revised during the pass
    ov = pd.read_csv(OVERRIDES)
    ov_keys = set(norm(n) for n in ov["object"])
    t["z_revised"] = t["common_name"].map(norm).isin(ov_keys) | \
        t["name_v22"].map(norm).isin(ov_keys)
    assert t["z_revised"].sum() == len(ov), "an override did not match an object"
    # every other redshift must be the catalogue value (to 4 decimals)
    other = ~t["z_revised"]
    assert np.allclose(t.loc[other, "z"], t.loc[other, "best_z"], atol=5e-5)

    t["z_code"] = t.apply(z_code, axis=1)

    # Final redshift flags (2026-12-31).  z_code above names the source in the
    # master catalogue; the redshift review (Section 2.5) then (a) changed 49
    # redshifts by rule and (b) restored a few catalogue values at full
    # precision from a named catalogue.  (a) get the rule's letter; (b) get
    # the letter of the catalogue the review names; every other object keeps
    # its master-catalogue source.  The old blanket "O = revised" is gone.
    rules = {int(x["row"]): x for x in json.load(open(RULES))}

    def final_code(r):
        x = rules.get(int(r["row_num"]))
        if x is None:
            return r["z_code"]
        if abs(x["z_final"] - x["z_cat"]) > 1e-6:          # (a) changed by a rule
            for start, code in RULE_CODE:
                if x["rule"].startswith(start):
                    return code
            raise ValueError("no superscript for rule %r" % x["rule"])
        if r["z_revised"] and x.get("catsrc") in CATSRC_CODE:   # (b) restored
            return CATSRC_CODE[x["catsrc"]]
        # an override with no catalogue named cannot be attributed: stop
        assert not r["z_revised"], "row %d: override without catsrc" % r["row_num"]
        return r["z_code"]
    t["z_code"] = t.apply(final_code, axis=1)
    t["z_src_text"] = np.where(t["z_code"].isin(["L"]), t["z_src_legacy"], "")
    lit = t[t["z_code"] == "L"].sort_values("row_num")
    lit_note = "; ".join("\\#%d %s" % (r["row_num"], LIT_CITE[str(r["z_src_legacy"])])
                         for _, r in lit.iterrows())

    # ---- the measurement columns, from Table 2 ----
    meas = t["CIVgood_manmask"].isin([2, 3]).values
    data = np.array([t.loc[meas, "CIV_blue"].values,
                     np.log10(t.loc[meas, "CIV_EW"].values)]).T
    # D_CIV from civ_distance_ext: Trevor's curve, extended past its high-EW
    # end when EXTEND_CURVE is True (objects beyond the end get D < 0).
    # CIV_dist_trevor keeps Trevor's unextended value for comparison.
    t["CIV_dist"] = np.nan
    t.loc[meas, "CIV_dist"] = civ_distance(data[:, 0], data[:, 1])
    bestfit = np.load(CIVDIST_DIR + "data/bestfit.npy")
    d_trevor = CIV_distance(data, bestfit, path=CIVDIST_DIR)
    assert len(d_trevor) == meas.sum(), "CIV_distance dropped a point"
    t["CIV_dist_trevor"] = np.nan
    t.loc[meas, "CIV_dist_trevor"] = d_trevor
    # log L_nu(1450 A), erg/s/Hz -- the same calculation as Figure 1's y axis
    # (hst_sample.add_logL1450), so the table and the figure cannot disagree.
    # F1450_est = 1 marks the four objects whose 1450 A continuum is
    # extrapolated (extract_f1450.py); tested on the 345 measured objects that
    # extrapolation is good to 0.02-0.03 dex.  Measured objects only.
    t = add_logL1450(t, DATA)
    t.loc[~meas, "logLnu1450"] = np.nan
    t["L_est"] = meas & (t["F1450_est"].fillna(0).values == 1)
    assert t.loc[meas, "logLnu1450"].notna().all(), "a measured object has no L1450"

    # Spec. is the spectrum the measurement came from, which is NOT the Inst.
    # column: that lists every instrument the archive holds, and the two differ
    # for 39 per cent of measured objects because of the single-visit policy.
    # Before the IUE addendum was merged (2026-11-06) an unmeasured manmask-1
    # object was labelled "IUE" here to show that IUE data existed but had not
    # been used.  manmask 1 is now empty -- every one of those 22 objects was
    # measured or graded 0 -- and `adopted` carries "IUE" for the ten measured
    # from it, so the fallback is gone and IUE is treated exactly as COS, FOS
    # and STIS are (GTR, 2026-11-06: "Table 1 should treat IUE data the same
    # way that HST data are treated").
    t["spectrum"] = np.where(meas, t["adopted"].astype(str), "")

    # Inst. carries the adopted spectrum by BOLDING it in the list, instead of
    # a separate Spec. column (GTR, 2026-10-30: "we could save some space by
    # boldfacing the appropriate instrument in the Inst column").  Where the
    # adopted spectrum is not one of the listed instruments it is appended in
    # parentheses rather than dropped, and reported below -- that mismatch is
    # a real defect in the instrument listing, not a formatting problem.
    # Instruments as single letters to save width (GTR 2026-11-03, option 2):
    # C = COS, F = FOS, S = STIS, I = IUE (any camera), in the archive's order.
    # The adopted spectrum is bold; a splice (two instruments joined) has both
    # bold; an adopted spectrum missing from the listing is added in brackets.
    # The camera names are what the instrument column lists; "IUE" is what the
    # adopted column says, and both must map to I or the adopted letter cannot
    # be matched against the list and nothing is bolded.
    LETTER = {"COS": "C", "FOS": "F", "STIS": "S",
              "SWP": "I", "LWP": "I", "LWR": "I", "IUE": "I"}

    #: Objects measured from IUE whose v22 instrument column does not list an
    #: IUE camera.  These are NOT listing errors to flag in parentheses: the
    #: data demonstrably exist, because they were retrieved from MAST,
    #: co-added, rebinned and fitted here.  The v22 sheet simply predates
    #: knowing that -- four of the nine gap objects of 2026-11-07 fall here,
    #: and three others (rows 105, 248, 366) happened to have their cameras
    #: recorded, so the SAME situation rendered two different ways: a plain
    #: bold I for three and "CS (I)" for four.  GTR had already ruled that
    #: "Table 1 should treat IUE data the same way that HST data are treated",
    #: and on being shown the split agreed the I should be listed alongside
    #: the HST letters.  So for these the letter is ADDED to the list rather
    #: than parenthesised.  The parenthesis convention survives for what it
    #: was built for -- a genuine mismatch between the adopted spectrum and
    #: the archive listing, as at row 452.
    IUE_UNLISTED = {5, 45, 260, 313}

    def inst_cell(r):
        toks = []
        for x in str(r["instrument"]).split("/"):
            if LETTER.get(x, x) not in toks:
                toks.append(LETTER.get(x, x))
        spec = str(r["spectrum"])
        if LETTER.get(spec) == "I" and int(r["row_num"]) in IUE_UNLISTED \
                and "I" not in toks:
            toks.append("I")
        bold = set(toks) if spec == "SPLICE" else {LETTER.get(spec, "")}
        cell = "".join(r"\textbf{%s}" % x if x in bold and spec else x
                       for x in toks)
        if spec not in ("", "SPLICE") and LETTER.get(spec) not in toks:
            cell += r" (\textbf{%s})" % LETTER.get(spec, spec)
        return cell

    t["inst_cell"] = t.apply(inst_cell, axis=1)
    # Compare LETTERS, not raw names.  The instrument column lists IUE by its
    # cameras (LWP/LWR/SWP) while the adopted column says "IUE", so a raw string
    # comparison called all ten IUE objects anomalies; they are not, their
    # camera name simply is not spelled "IUE".  LETTER maps both to I.
    def _listed(r):
        toks = [LETTER.get(x, x) for x in str(r["instrument"]).split("/")]
        if int(r["row_num"]) in IUE_UNLISTED:
            toks.append("I")          # listed by this work, not by the v22 sheet
        return LETTER.get(str(r["spectrum"]), str(r["spectrum"])) in toks
    odd = t[meas & ~t.apply(_listed, axis=1)]
    if len(odd):
        print("NOTE: %d measured object(s) whose adopted spectrum is not in the "
              "instrument list; shown in parentheses:" % len(odd))
        for _, r in odd.iterrows():
            print("   row %-4s %-28s instrument=%-14s adopted=%s"
                  % (r["row_num"], str(r["common_name"])[:28], r["instrument"],
                     r["spectrum"]))

    # ---- only the measured objects (GTR, 2026-12-31) ----
    # The 113 objects without a measurement are listed in their own table
    # (Tables/table_excluded_v23.tex, made by finalrun/build_excluded_table.py),
    # so Table 1 now holds the measured objects only.
    t = t[t["CIVgood_manmask"].isin([2, 3])].copy()
    # every measured object's table redshift is the redshift rules' z_final
    zf = t["row_num"].map(lambda k: rules[int(k)]["z_final"])
    assert np.allclose(t["z"], zf, atol=1e-6), "table z differs from rules_final"
    # counts quoted in the footnotes, from the table itself
    def _letters(r):
        return set(LETTER.get(x, x) for x in str(r["instrument"]).split("/")) | \
            ({"I"} if int(r["row_num"]) in IUE_UNLISTED else set())
    n_multi = int(t.apply(lambda r: len(_letters(r)) > 1, axis=1).sum())
    n_iue = int((t["spectrum"] == "IUE").sum())
    n_neg = int((t["CIV_dist"] < 0).sum())
    n_est = int(t["L_est"].sum())

    # ---- LaTeX ----
    def fmt_int(v):
        return "" if pd.isna(v) else "%d" % int(v)

    # The PRINTED Flags bitmask puts Sulentic+2007 membership in bit 1 (GTR
    # 2026-11-03: "that way they are easy to recognize as objects with
    # odd-numbered bitmasks"), replacing the separate Sul column, so every
    # catalogue bit of cat_flags moves up one place (cat_flags << 1).  Only the
    # printed column changes: cat_flags itself, which hst_sample decodes for the
    # figures' RM groups, keeps the sample-construction bits.
    t["flags_out"] = 2 * t["cat_flags"].fillna(0).astype(int) + \
        (t["sul_flag"].fillna(0) == 1).astype(int)      # shift up one bit, Sul in bit 1

    # FWHM(Hbeta) and R(Fe II): the values plotted in Figure 2 (make_fig2.py:
    # Rakshit+20 where available, else Sulentic+07)
    opt = pd.read_csv(os.path.join(DATA, "HST_optical_EV1_v23.csv"))
    opt = opt[opt["opt_source"].fillna("") != ""].set_index("row_num")

    def opt_cells(row_num):
        if row_num not in opt.index:
            return " & "
        o = opt.loc[row_num]
        return "%d%s & %s%.2f" % (round(o["Hb_fwhm"]),
                                  r"$^{\rm S}$" if o["opt_source"] == "Sulentic07" else "",
                                  "$<$" if o["RFeII_upper"] else "", o["RFeII"])

    lines = []
    for _, r in t.sort_values("row_num").iterrows():
        des = r["designation"].replace("-", "$-$")
        # FIVE decimals, not four.  This column is the redshift USED IN THE FIT,
        # an input to our velocities rather than a measurement we are claiming,
        # so it needs enough digits to reproduce them.  Rounding to 4 dp costs
        # up to 14.6 km/s at z = 0.03 (peak-to-peak ~29 km/s, 0.42 of the
        # 69.03 km/s quantisation); 5 dp costs 1.5 km/s.  GTR, 2026-10-30:
        # "a 30 km/s error is half a quantum".  340 of the 474 source values
        # carry 5 or more decimals; the rest gain a trailing zero, which is
        # honest here because the value shown is the one that was used.
        z = "%.5f" % r["z"]
        z = "$%s^{\\rm %s}$" % (z, r["z_code"]) if r["z_code"] else "$%s$" % z
        if r["CIVgood_manmask"] in (2, 3):
            vals = "%d & %.1f & %.2f & %.2f%s" % (
                round(r["CIV_blue"]), r["CIV_EW"], r["CIV_dist"], r["logLnu1450"],
                r"$^{\dagger}$" if r["L_est"] else "")
        else:
            vals = " & & & "
        flags = "%d" % r["flags_out"] if r["flags_out"] else ""
        lines.append("  %d & %s & %s & %s & %s & %s & %s & %s & %d & %s \\\\"
                     % (r["row_num"], des, r["common_name"], z, r["inst_cell"],
                        fmt_int(r["sdss_flag"]), flags, vals,
                        r["CIVgood_manmask"], opt_cells(r["row_num"])))

    # ---- checksum row -------------------------------------------------------
    # GTR, 2026-11-06: "I think that we need some ability to make sure that new
    # versions agree with old version (or differ for known reasons).  Please add
    # a row in Table 1 with 'checksums'.  For the numberical columns, this can
    # literally be the sum of all the values in the table.  For the instruments,
    # please sum the total number of instruments listed (so CFS = 3)."
    #
    # IT SUMS WHAT IS PRINTED, not the underlying floats, so anyone can verify a
    # column by adding it up as it appears -- which is the point: a checksum you
    # cannot reproduce from the table is no use for checking the table.  The
    # consequence is that it inherits the printed rounding, so two tables whose
    # values differ below the last printed digit will agree here.  That is the
    # right behaviour for a regression check on a published table.
    #
    # Dropping the manmask-0 rows leaves Blueshift, EW, D_CIV and log L unchanged
    # -- those cells are empty for unmeasured objects -- while N, the instrument
    # count, z and Q all fall.  GTR named that as the specific thing to check.
    _NUM = re.compile(r"-?\d+(?:\.\d+)?")

    def _strip(cell):
        """LaTeX markup out, so the number in a cell can be read."""
        c = cell
        c = re.sub(r"\^\{[^}]*\}", "", c)        # ^{\dagger}, ^{\rm S}
        c = re.sub(r"\\textbf\{([^}]*)\}", r"\1", c)
        c = c.replace("$<$", "").replace("$-$", "-").replace("$", "")
        c = re.sub(r"\\[a-zA-Z]+", "", c)        # any remaining control word
        return c.replace("{", "").replace("}", "").strip()

    def _val(cell):
        m = _NUM.search(_strip(cell))
        return float(m.group(0)) if m else None

    #: Which columns are summed, by index into the 14 the table carries.
    SUM_COLS = {0: "%d", 3: "%.5f", 5: "%d", 6: "%d", 7: "%d",
                8: "%.1f", 9: "%.2f", 10: "%.2f", 11: "%d", 12: "%d", 13: "%.2f"}
    INST_COL = 4
    FLAG_COL = 6

    # GTR, 2026-11-06: the Flags checksum also carries, in parentheses, how many
    # Flags values are ODD.  Sulentic+07 is bit 1, so that is the number of
    # Sulentic objects in the table -- it tracks how many we recover.
    def checksum_row(data_lines):
        tot = {k: 0.0 for k in SUM_COLS}
        ninst = 0
        nodd = 0
        nrow = 0
        for ln in data_lines:
            cells = ln.rstrip().rstrip("\\").split("&")
            if len(cells) != 14:
                continue
            nrow += 1
            ninst += sum(1 for ch in _strip(cells[INST_COL]) if ch in "CFSI")
            for k in SUM_COLS:
                v = _val(cells[k])
                if v is not None:
                    tot[k] += v
            f = _val(cells[FLAG_COL])
            if f is not None and int(f) % 2 == 1:
                nodd += 1
        out = [""] * 14
        for k, f in SUM_COLS.items():
            out[k] = f % tot[k]
        out[1] = r"\textbf{N = %d}" % nrow
        out[2] = r"\textbf{checksums}"
        out[INST_COL] = "%d" % ninst
        out[FLAG_COL] = "%s (%d)" % (out[FLAG_COL], nodd)
        return nrow, "  " + " & ".join(out) + r" \\"

    nrow, csum = checksum_row(lines)
    lines.append(r"  \hline")
    lines.append(csum)

    n = t["z_code"].value_counts().to_dict()
    head = r"""%% Table generated by HST-Paper/paper_figures_v23/make_table1.py
%% from Data/CIV_measurements_v23.csv

\begin{longrotatetable}
\startlongtable
\setlength{\tabcolsep}{3.5pt}   % 14 columns: tighter than the 6pt default to fit the page
\begin{deluxetable*}{rllcccrrrrrcrr}
\tabletypesize{\scriptsize}
\tablecaption{The Measured Sample: AGN with Adopted \civ\ Measurements\label{tab:master_sample}}
\tablewidth{0pt}
\tablehead{
  \colhead{\#} &
  \colhead{Designation} &
  \colhead{Common Name} &
  \colhead{$z$\tablenotemark{a}} &
  \colhead{Inst.\tablenotemark{b}} &
  \colhead{SDSS\tablenotemark{c}} &
  \colhead{Flags\tablenotemark{d}} &
  \colhead{Blueshift\tablenotemark{e}} &
  \colhead{EW} &
  \colhead{$D_{\rm C\,IV}$\tablenotemark{f}} &
  \colhead{$\log L_\nu(1450\,\mathrm{\AA})$\tablenotemark{g}} &
  \colhead{Q\tablenotemark{h}} &
  \colhead{FWHM(H$\beta$)\tablenotemark{i}} &
  \colhead{R(Fe\,{\sc ii})\tablenotemark{i}} \\
  \colhead{} & \colhead{} & \colhead{} & \colhead{} & \colhead{} &
  \colhead{} & \colhead{} &
  \colhead{(km\,s$^{-1}$)} & \colhead{(\AA)} & \colhead{} &
  \colhead{(erg\,s$^{-1}$\,Hz$^{-1}$)} & \colhead{} & \colhead{(km\,s$^{-1}$)} & \colhead{}
}
\startdata
"""
    # Footnote d: cat_flags carries the v22 notebook's CATALOG_BITS (K00 = 1,
    # B15 = 2, D15 = 4, Be15 = 8, S16 = 16, M21 = 32, R20 = 64, NLS1 = 128,
    # RK20 = 256), checked against known objects (PG 0804+761 = 9, Kaspi +
    # Bentz; NGC 5548 = 8, Bentz).  The PRINTED bitmask shifts all of them up
    # one place and puts Sulentic+2007 in bit 1 (see flags_out above).
    # footnote f: say so when the curve is extended (civ_distance_ext.py)
    EXT_NOTE = (r" Above $\log$\,EW\,=\,2.50 (EW\,=\,316\,\AA), where the curve ends, it is"
                r" continued vertically at its end point; objects beyond the end therefore have"
                r" $D_{\rm C\,IV}<0$ (%d objects).") % n_neg if EXTEND_CURVE else ""
    foot = r"""\enddata
\tablenotetext{a}{Systemic redshift used in the fits, quoted to five decimals so that the \civ\ velocities are reproducible to $\sim$1.5\,km\,s$^{-1}$, well below a 69\,km\,s$^{-1}$ pixel; four decimals would cost up to 15\,km\,s$^{-1}$ at the low-redshift end. No superscript: \citet{WuShen2022} $Z_{\rm SYS}$ (%d objects); $^{\rm S}$: \citet{Sulentic2007} (%d); $^{\rm N}$: NED (%d); $^{\rm B}$: \citet{Barth2015} or \citet{Bentz2015} (%d); $^{\rm K}$: \citet{Kaspi2000} (%d); $^{\rm L}$: individual literature values (%d: %s); $^{\rm X}$: BASS DR2, \citealt{Koss+2022_BASS-DR2_AGN} (%d). Changed in this work by the rules of Section~\ref{sec:redshifts}: $^{\rm O}$: narrow [\ion{O}{3}]\,$\lambda5007$ core (%d); $^{\rm H}$: Balmer-line peak (%d); $^{\rm P}$: lower bound, the lowest line peak (%d); $^{\rm G}$: host-galaxy gas (%d).}
\tablenotetext{b}{Every instrument the archive holds for this object: C\,=\,COS, F\,=\,FOS, S\,=\,STIS, I\,=\,IUE. \textbf{Bold} marks the one the measurement was actually made from, under the single-visit policy (\S2); %d objects have more than one. Two bold letters denote two instruments joined (\S2). Where the adopted spectrum is not among those listed it is given in parentheses (\#452, an instrument-listing error). IUE data are treated exactly as the HST data are: \textbf{I} marks the %d objects measured from IUE, and an unbolded I marks the other objects for which IUE data exist but the measurement came from elsewhere or could not be made. For four objects (\#5, \#45, \#260, \#313) the I is listed on the authority of this work rather than the input catalogue, which predates the retrieval of their IUE spectra.}
\tablenotetext{c}{SDSS spectroscopic coverage: 1\,=\,SDSS spectrum available; 2\,=\,SDSS spectrum covers rest-frame Mg\,\textsc{ii}\,$\lambda2798$ [$3800\,\text{\AA}/(1+z) \leq 2798\,\text{\AA}$].}
\tablenotetext{d}{Bitmask of catalog memberships Sul\,=\,1 (\citealt{Sulentic2007}; odd values are Sulentic objects); K00\,=\,2 (Kaspi+2000); B15\,=\,4 (Barth+2015); D15\,=\,8 (Du+2015); Be15\,=\,16 (Bentz \& Katz 2015); S16\,=\,32 (Shen+2016 SDSS-RM); NLS1\,=\,256 (Rakshit+2017); RK20\,=\,512 (Rakshit+2020 SDSS AGN catalog). Bits 64 (Matthews+2021) and 128 (Rankine+2020) are defined but set for no object here.}
\tablenotetext{e}{Positive values are blueshifted relative to systemic. Quantised at 69.03\,km\,s$^{-1}$ by construction.}
\tablenotetext{f}{\civ\ distance: position along the best-fit curve through the SDSS quasars in the blueshift--$\log$\,EW plane \citep{Rivera2020,Richards2021}, computed with the code of \citet{CIVDistance}.%s}
\tablenotetext{g}{Specific luminosity at rest-frame 1450\,\AA, from the calibrated continuum under the adopted fit, as plotted in Figure~1. $^{\dagger}$: the 1445--1465\,\AA\ window holds no unmasked data (the spectrum does not reach it, or it lies in a masked absorption trough), and the continuum is extrapolated along the object's own power law (%d objects).}
\tablenotetext{h}{Grade of the measurement (Section~\ref{sec:grades}): 3\,=\,measured; 2\,=\,measured, with a reservation.}
\tablenotetext{i}{Broad H$\beta$ FWHM and R(Fe\,{\sc ii})\,=\,EW(Fe\,{\sc ii}\,$\lambda\lambda$4434--4684)/EW(H$\beta$), as plotted in Figure~2: from \citet{Rakshit+2020} where available, otherwise from \citet{Sulentic2007} ($^{\rm S}$); $<$: upper limit.}
\end{deluxetable*}
\end{longrotatetable}
""" % ((n.get("", 0), n.get("S", 0), n.get("N", 0), n.get("B", 0),
       n.get("K", 0), n.get("L", 0), lit_note, n.get("X", 0),
       n.get("O", 0), n.get("H", 0), n.get("P", 0), n.get("G", 0),
       n_multi, n_iue) + (EXT_NOTE, n_est))

    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, "table1_master_sample_v23.tex")
    open(out, "w").write(head + "\n".join(lines) + "\n" + foot)
    t[["row_num", "designation", "common_name", "z", "z_code", "z_src_text",
       "instrument", "spectrum", "sdss_flag", "sul_flag", "cat_flags",
       "flags_out", "CIV_blue", "CIV_EW", "CIV_dist", "CIV_dist_trevor", "logLnu1450", "L_est", "CIVgood_manmask"]
      ].to_csv(out.replace(".tex", ".csv"), index=False)
    print("wrote", out)
    print("z sources:", n)
    print("Q:", t["CIVgood_manmask"].value_counts().sort_index().to_dict())


if __name__ == "__main__":
    main()
