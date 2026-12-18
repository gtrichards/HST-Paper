"""
Where an object's files live, and what they are called.

Folders and final figures are prefixed with the work-queue order number, so that
after a few dozen objects the directory still sorts into the order the work was
done and a given object can be found without hunting. The order is looked up
from work_queue.csv rather than passed around, so every script names the same
folder for the same object without having to agree on anything.

    001_NGC4395_COMBINED/          iteration figures, records/ beneath
    final/plots/001_NGC 4395.png   the adopted figure

An object with no queue entry -- a scratch or trial spectrum -- gets order 000
rather than failing, so exploratory work does not need a queue row to exist.

Role in the measurement: none beyond naming.  iterate_fit.py calls folder_for
to choose where a record is written; no number depends on this file.
"""

import csv
import os

HERE = os.path.dirname(os.path.abspath(__file__))
QUEUE = os.path.join(HERE, "pipeline_output", "work_queue.csv")

_INDEX = None


def safe(s):
    """`s` with every character other than letters, digits and + . - _
    replaced by "_", for use in a folder name ("NGC 3516" -> "NGC_3516")."""
    return "".join(c if (c.isalnum() or c in "+.-_") else "_" for c in str(s))


def _index():
    """Map every name an object may be known by to its queue row.

    Built once from work_queue.csv and cached in _INDEX.  Each row is entered
    under its object-level names (<name_mast_key>_COMBINED, _SPLICE, _IUE) and
    under every spectrum stem listed in its "stems" column, both as written
    and passed through safe().  If two rows claim the same name, the later row
    wins.  With no work_queue.csv the map is empty.
    """
    global _INDEX
    if _INDEX is None:
        _INDEX = {}
        if os.path.exists(QUEUE):
            for r in csv.DictReader(open(QUEUE)):
                # _COMBINED is the inverse-variance merge of every spectrum;
                # _SPLICE is a hand-built join of pieces of them (first used
                # on UGC 12163: FOS for the line, STIS for the continuum).
                # Both are object-level names, not stems on disk.
                # IUE joined this list on 2026-11-06.  The IUE products are
                # named "<name_mast_key>_IUE", exactly like the COMBINED and
                # SPLICE object-level names, but the suffix was missing here --
                # so order_for returned 0 for every IUE object and all 31 fit
                # folders were created as 000_..., colliding with one another
                # and invisible to anything that keys on the index prefix
                # (build_paper_table's fit lookup, extract_f1450).  Both sets
                # had to be renamed by hand; registering the suffix means new
                # IUE objects land in the right folder to begin with, and the
                # interactive fitter shows the work-queue index for them the
                # same way it does for HST objects (GTR, 2026-11-06).
                for suffix in ("COMBINED", "SPLICE", "IUE"):
                    _INDEX["%s_%s" % (r["name_mast_key"], suffix)] = r
                    _INDEX[safe("%s_%s" % (r["name_mast_key"], suffix))] = r
                for st in r["stems"].split(";"):
                    if st:
                        _INDEX[st] = r
                        _INDEX[safe(st)] = r
    return _INDEX


def queue_row(name):
    """The work-queue row (a dict of strings) for `name`, or None."""
    return _index().get(name) or _index().get(safe(name))


def order_for(name):
    """The work-queue order number (the paper's index) for `name`; 0 if none."""
    r = queue_row(name)
    return int(r["order"]) if r else 0


def folder_for(name):
    """Iteration folder for a spectrum stem or <object>_COMBINED name:
    "<order, 3 digits>_<safe(name)>", e.g. "067_QSO_B1011-040_COS"."""
    return "%03d_%s" % (order_for(name), safe(name))


def pub_name(name):
    """The published name of the object (the queue's name_pub), else `name`.

    Not called when the adopted fits are made (traced 2026-12-18 on three objects); not part of the measurement.
    """
    r = queue_row(name)
    return r["name_pub"] if r else name
