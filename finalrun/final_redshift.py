"""The redshift every product is built with: z_final from GTR's confirmed list.

finalrun/redshift_check/rules_final.json holds, for each of the 366 catalogue
rows GTR reviewed (all marked OK on 2026-12-06), the final redshift and the
rule that set it.  It is the single source of every redshift: the co-added
products (rebuild_from_stage.py, splice_spectra.py, iue/rebin_iue.py) take it
from here by catalogue row, and ica/redshift_overrides.csv is generated from
the same file, so reduction and fit share one value.

Until 2026-12-06 the rebuild re-used each product's own Redshift column and
the override table was applied only at the fit; seven products then carried a
withdrawn override that nothing corrected.

A row that is not in the list (objects that were manmask 0 when the review
began) keeps the caller's fallback, and is reported as UNREVIEWED.
"""
import json, os

RULES = "/Users/gtr/Work/git/HST-Paper/finalrun/redshift_check/rules_final.json"
_cache = {}


def _rules():
    if not _cache:
        _cache.update({int(r["row"]): r for r in json.load(open(RULES))})
    return _cache


def z_final(row, fallback):
    """(z, how) for catalogue row `row`; how is the rule, or 'UNREVIEWED: ...' when the row is not in the list."""
    try:
        r = _rules().get(int(row))
    except (TypeError, ValueError):
        r = None
    if r is None:
        return float(fallback), "UNREVIEWED: row %s is not in rules_final.json; keeping %.6f" % (row, float(fallback))
    return float(r["z_final"]), "rule %s" % r["rule"]
