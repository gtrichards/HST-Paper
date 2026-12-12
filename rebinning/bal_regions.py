"""
rebinning/bal_regions.py
Migrated from: Trevor Code/BAL_regions.py
Migration date: 2026-04-30
No algorithmic changes — only header added.

Note: BAL_regions.py is identical between Trevor Code/ and Trevor Code/ICA Scripts/.
Placed here (rebinning/) because spec_morph.py (rebinning version) imports it.
Phase 2 ICA code can import from this module: `from rebinning import bal_regions`.

Original description:
Name objects here that are affected by BAL troughs, and mask
appropriate region.  Following the Rankine+20 recipe exactly
won't quite work here, since we are limited in wavelength
coverage already, and don't want to mask anything unnecessary.
"""

#10 August
BlueEdges = {
    "B21425+26 - o65637010": 1180,
    "J13122+3515 - o65630010": 1370,
    "J13253-3824 - o56j01010": 1535, "J13253-3824 - o56j01020": 1535, "J13253-3824 - o56j01030": 1535, "J13253-3824 - o56j01040": 1535,
    "J21377-1432 - o65631010": 1375,
    "Mrk509 - odjh01040": 1570, "Mrk509 - odjh01050": 1570,
    "NGC3227 - o5kp01010": 1680, "NGC3227 - o5kp01020": 2950,
    "NGC3516 - o4st02020": 2900, "NGC3516 - o56c01050": 2900,
    "PG1351+640 - o65616010": 1505,
    "TONS180 - o58p01020": 1498
}

#: Rest-wavelength range [lo, hi] in Angstrom that spec_morph.cont_filtered must
#: NOT treat as continuum for the named object, because it lies in a broad
#: absorption trough.  One range per object; the key is the object name as
#: coadd.rebin receives it (the product stem without its instrument suffix).
#:
#: "PG1700+518" (index 125, IRAS 17002+5153; added 2026-12-11 on GTR's decision
#: to special-case this object and no other).  A low-ionisation BAL quasar with
#: one STIS G230L exposure.  In the raw spectrum the flux at 1440-1480 A rest is
#: 5-13 per cent of the continuum redward of C IV, and it is also depressed at
#: 1339 A (0.6e-15) and 1286 A (2.7e-15) against 6-7e-15 in the continuum, so
#: nothing blueward of C IV is unabsorbed.  cont_filtered counts 1440-1460 A as
#: line-free; left alone it took the continuum to be 0.7e-15 at 1450 A and
#: 7e-15 at 1690 A and divided the line by the straight line between them,
#: which raised the blue side of C IV 2.5 times relative to the red.  In the
#: product the line region stood at 2.2-3.1 times the 1650-1730 A level where
#: the raw exposure has it at 0.93-1.09, and fits returned EW 73-120 A for a
#: line that is barely there.  With 1220-1510 A excluded the continuum is
#: anchored redward of the line only and the product keeps the raw shape
#: (trough 0.14, line region 0.98-1.18 of the red level).  The fitter's own
#: continuum step is not told the object's name, so there the same range has
#: to be masked by hand; it skips masked pixels.
Troughs = {
    "J21148+0607": [1439, 1510],
    "PG1700+518": [1220, 1510],
}
