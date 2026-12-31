"""Table of the objects that have data but no C IV measurement (grade 0).

    python build_excluded_table.py

Reads   Data/decisions.csv              grade and reject_reason of every object
        Data/CIV_measurements_v23.csv   name, redshift and instrument per row
        pipeline_output/work_queue.csv  ledger folder -> table row
        redshift_check_work/rules_final.json   final redshift, where the object has one
        query_check/below_half_window.csv      indices with fewer than 140 usable pixels
                                               at 1500-1600 A (query_check/coverage_profile.py)
Writes  Data/excluded_objects_v23.csv   one row per excluded object
        Tables/table_excluded_v23.tex   the same, as a LaTeX table

The ledger's reject_reason is a list of short codes separated by ";".  The
table shows one of seven plain reasons, chosen by a fixed rule so that anyone
can repeat it: take the FIRST code, except that "iue_only" and a "no_civ_data"
that is followed by an IUE code describe the HST data of an object whose
decision was made on its IUE spectrum, so there the IUE code is used.  The
code is then looked up in CATEGORY below (first matching fragment wins).  The
full code string is kept in the CSV, and the full reasoning is the ledger note.

A second column says whether less than half of 1500-1600 A is usable (fewer
than 140 of 280 pixels), which is the sample criterion of Section 2.1: "yes"
means the object is outside the sample.  It is independent of the reason, so
the two can disagree.  It is blank for an object the query no longer returns
at its final redshift (index 135), whose stored spectrum is at the old one.
"""
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = "/Users/gtr/Work/git/HST-Paper"
DECISIONS = os.path.join(PAPER, "Data", "decisions.csv")
TABLE = os.path.join(PAPER, "Data", "CIV_measurements_v23.csv")
QUEUE = os.path.join("/Users/gtr/Work/projects/hstica/finalrun", "pipeline_output", "work_queue.csv")
RULES = os.path.join("/Users/gtr/Work/projects/hstica/finalrun", "redshift_check_work", "rules_final.json")
BELOW_HALF = os.path.join("/Users/gtr/Work/projects/hstica/finalrun", "query_check", "below_half_window.csv")
OUT_CSV = os.path.join(PAPER, "Data", "excluded_objects_v23.csv")
OUT_TEX = os.path.join(PAPER, "Tables", "table_excluded_v23.tex")

#: (fragment of the code, reason shown).  Order matters: first match wins.
CATEGORY = [
    ("blazar", "Blazar; no \\civ\\ emission"),
    ("no_civ_coverage", "No usable \\civ\\ data"),
    ("no_civ_data", "No usable \\civ\\ data"),
    ("negative_1450_anchor", "No usable \\civ\\ data"),
    ("red_coverage", "\\civ\\ only partly covered"),
    ("insufficient_coverage", "\\civ\\ only partly covered"),
    ("not_covered", "\\civ\\ only partly covered"),
    ("core_unobserved", "\\civ\\ only partly covered"),
    ("truncated", "\\civ\\ only partly covered"),
    ("shredded_coverage", "\\civ\\ only partly covered"),
    ("coverage_ends", "\\civ\\ only partly covered"),
    ("absorbed", "\\civ\\ or its continuum absorbed"),
    ("lobal", "\\civ\\ or its continuum absorbed"),
    ("misplace", "No acceptable reconstruction"),
    ("not_detected", "No broad \\civ\\ line detected"),
    ("no_civ_at_line", "No broad \\civ\\ line detected"),
    ("no_civ_detection", "No broad \\civ\\ line detected"),
    ("no_civ_emission", "No broad \\civ\\ line detected"),
    ("belr", "No broad \\civ\\ line detected"),
    ("snr", "Signal too low"),
    ("signal", "Signal too low"),
    ("noise_dominated", "Signal too low"),
    ("bad_data", "Signal too low"),
    ("unphysical", "No acceptable reconstruction"),
    ("subcontinuum", "No acceptable reconstruction"),
    ("red_edge_collapse", "No acceptable reconstruction"),
    ("fit_unstable", "No acceptable reconstruction"),
    ("no_admissible", "No acceptable reconstruction"),
    ("model_at_half", "No acceptable reconstruction"),
    ("reconstruction_fails", "No acceptable reconstruction"),
    ("no_continuum_anchor", "No acceptable reconstruction"),
]


def primary_code(reason):
    codes = [c for c in reason.split(";") if c]
    if len(codes) > 1 and (codes[0] == "iue_only" or
                           (codes[0] == "no_civ_data" and codes[1].startswith("iue_"))):
        return codes[1]
    return codes[0] if codes else ""


def category(reason):
    code = primary_code(reason)
    for frag, text in CATEGORY:
        if frag in code:
            return text
    raise SystemExit("no category for reject_reason %r (code %r): add it to CATEGORY" % (reason, code))


def tex(s):
    return str(s).replace("_", "\\_").replace("&", "\\&").replace("#", "\\#")


def main():
    sys.path.insert(0, HERE)
    sys.path.insert(0, "/Users/gtr/Work/projects/hstica/finalrun")
    from object_paths import folder_for
    csv.field_size_limit(10 ** 9)
    by_folder = {}
    for q in csv.DictReader(open(QUEUE)):
        names = [q["name_mast_key"] + "_COMBINED", q["name_mast_key"] + "_SPLICE"]
        names += [s for s in q["stems"].split(";") if s]
        for n in names:
            by_folder[folder_for(n)] = int(q["row_num"])
    table = {int(float(r["row_num"])): r for r in csv.DictReader(open(TABLE))}
    # The measurements table carries the final redshift only for measured
    # objects; for the others take it from the final redshift rules where the
    # object has one (index 135: 0.3945 in the catalogue, 1.4725 final).
    import json
    zfinal = {int(r["row"]): float(r["z_final"]) for r in json.load(open(RULES))}
    below = {int(r["order"]) for r in csv.DictReader(open(BELOW_HALF))}
    NOT_RETURNED = {135}      # outside the query at the final redshift
    rows = []
    for d in csv.DictReader(open(DECISIONS)):
        if int(float(d["manmask"])) != 0:
            continue
        t = table[by_folder[d["folder"]]]
        assert not t["CIV_blue"], "excluded object %s has a measurement in the table" % d["folder"]
        rows.append(dict(index=int(d["folder"][:3]), row_num=int(float(t["row_num"])),
                         name=t["common_name"], z=zfinal.get(int(float(t["row_num"])), float(t["z"])), instrument=t["instrument"],
                         reason=category(d["reject_reason"]).replace("\\civ\\", "C IV"),
                         reason_tex=category(d["reject_reason"]), ledger_codes=d["reject_reason"]))
        i = rows[-1]["index"]
        rows[-1]["below_half_window"] = "" if i in NOT_RETURNED else ("yes" if i in below else "no")
    rows.sort(key=lambda r: r["row_num"])
    cols = ["row_num", "index", "name", "z", "instrument", "below_half_window", "reason", "ledger_codes"]
    with open(OUT_CSV, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows([dict(r, z="%.6f" % r["z"]) for r in rows])
    with open(OUT_TEX, "w") as fh:
        fh.write("%% Table generated by HST-Paper/finalrun/build_excluded_table.py\n"
                 "%% from Data/decisions.csv and Data/CIV_measurements_v23.csv\n\n"
                 "\\startlongtable\n\\begin{deluxetable}{rllcll}\n\\tabletypesize{\\scriptsize}\n"
                 "\\tablecaption{Objects with Spectra but No \\civ\\ Measurement\\label{tab:excluded}}\n"
                 "\\tablewidth{0pt}\n\\tablehead{\n  \\colhead{\\#} & \\colhead{Name} & \\colhead{$z$} & "
                 "\\colhead{Instrument} & \\colhead{$<$half} & \\colhead{Reason}\n}\n\\startdata\n")
        for k, r in enumerate(rows):
            fh.write("%d & %s & %.4f & %s & %s & %s%s\n" % (r["row_num"], tex(r["name"]), r["z"], tex(r["instrument"]),
                                                    r["below_half_window"] or "\\nodata",
                                                    r["reason_tex"], " \\\\" if k < len(rows) - 1 else ""))
        fh.write("\\enddata\n\\tablecomments{\\# is the row number of Table~\\ref{tab:master_sample}.  "
                 "``$<$half'' is yes where less than half of the rest-frame window 1500--1600\\,\\AA\\ is "
                 "usable, so that the object is outside the sample (Section~\\ref{sec:sample}); it is blank for "
                 "the object whose \\civ\\ falls outside its spectrum at the final redshift.  "
                 "The reason is the first one recorded for the object; the full record of each decision "
                 "is released with the paper.}\n\\end{deluxetable}\n")
    count = {}
    for r in rows:
        count[r["reason"]] = count.get(r["reason"], 0) + 1
    print("%d excluded objects -> %s\n                    and %s" % (len(rows), OUT_CSV, OUT_TEX))
    for k, v in sorted(count.items(), key=lambda kv: -kv[1]):
        print("  %3d  %s" % (v, k))


if __name__ == "__main__":
    main()
