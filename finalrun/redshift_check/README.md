# Redshift check

GTR's object-by-object check of the systemic redshifts of the measured
objects (artifact: https://claude.ai/artifact/BsGXCfqSusid2qoQpqebng; his
verdicts live in its `zchecks` database collection).

## What the page shows
For each measured object: the redshift used (Table 1, with the live
`ica/redshift_overrides.csv` applied on top), NED's preferred value and every
published redshift NED lists (with refcodes), our fits' C III] / Mg II offsets,
and line-region spectra plotted against velocity relative to the redshift used,
with each candidate redshift drawn.  In the UV only the C III] peak and Mg II
are shown (Si IV, C IV, He II can be blueshifted -- that is the measurement).

## Pipeline
Work directory (persistent, NOT /tmp, which the system cleans):
`~/Work/projects/hstica/finalrun/redshift_check_work` with zcheck/ (scripts, data,
page), optical/ (NED spectra, linked to data_v23/optical_lit/ned) and optical2/
(archive spectra, linked to data_v23/optical_lit/archives).  Run each step from there.

1. `build_data.py WD/zcheck` -- Table 1 + overrides + NED (needs `WD/zcheck/ned/*.json`
   from the NED fetch; that cache was lost, so `zcheck_data.json` here is the
   preserved build product -- rerunning build_data needs the NED fetch redone).
   **To apply new redshift overrides, use `apply_overrides.py WD/zcheck`, NOT
   build_data.py**: it updates the preserved zcheck_data.json in place.  The
   page's reference (solid black, velocity zero) is always the current Table 1
   redshift; an override that differs from it is stored as z_rev and drawn as
   an amber dash-dot "revised (new)" line until Table 1 is rebuilt with it.
2. `build_spectra.py WD/zcheck` -- SDSS optical and UV (C III], Mg II) panels.
3. `ned_spectra.py WD` then `build_optical.py WD` -- NED-archive optical / H I
   spectra.  Excluded: Boroson & Green (1992) files (de-redshifted with their
   own z, not listed in NED); files whose header position is >120" from ours
   (NED attached other objects' spectra); files coarser than 250 km/s/pixel.
   Dispersion from W0/WPC or CDELT1 before CD1_1 (BG92's CD1_1 is rounded).
   6dF: the combined "SPECTRUM VR" extension.  Air -> vacuum unless the file
   says vacuum.  A file is treated as rest-frame (and excluded) only if a
   noise-weighted narrow-line template scores >2x better there.
4. `survey_archives.py WD`, `download.py WD/optical2`, `build_optical2.py WD`
   -- HST optical gratings on disk, SDSS DR18 re-query, LAMOST, ESO archive.
   ESO: air -> vacuum, topocentric -> barycentric (QC VRAD BARYCOR or computed
   for Paranal), outer 20 A and >50x-median spikes dropped; UVES binned to
   ~25 km/s.
5. `run_page_test.py WD/zcheck rows...` builds the page from `template.html` and
   the two JSON files, syntax-checks its script (`check.js`) and runs it under
   JavaScriptCore with a stand-in DOM (`stub_head.js`), expanding the given rows.

Downloaded spectra: `~/Work/projects/hstica/finalrun/data_v23/optical_lit/`.
DESI DR1: `get_desi.py` (run from optical_lit/desi/) fetches the healpix coadds
for objects in desi_hits.json (found through NOIRLab Data Lab TAP, desi_dr1.zpix),
keeps each target's B/R/Z spectrum and deletes the coadd; build_optical2.py joins
the arms at their overlap midpoints (vacuum).

CDS (SIMBAD, VizieR) has been degraded since 2026-11-09 by a security incident;
the Harvard VizieR mirror (vizier.cfa.harvard.edu) works.  Marziani et al. (2003)
(J/ApJS/145/199) has tables only, no spectra, and its redshifts are mostly 3 decimals.
The narrow-line redshift fit used for overrides: `../fit_narrow_redshift.py`.

## Boroson & Green (1992) PG spectra (checked 2026-12-03)
NED's BG92 spectra are de-redshifted.  BG92 (p. 110-112) measured each redshift by
fitting the upper half of [O III] 5007 (H-beta for eight objects with weak [O III],
incl. PG 2112+059) and divided the wavelength scale by (1+z); [O III] does sit
within ~35 km/s of rest in 9 of our 10 files.  But the z in their Table 1 is
Schmidt & Green (1983), 3 decimals -- NOT the [O III] value used for the shift,
which was never published.  So these spectra cannot test a redshift.  Scan:
data_v23/optical_lit/papers/BG92.pdf (ADS).

## UV multi-line fits for objects with no optical spectrum (2026-12-03)
After build_spectra / build_optical / build_optical2, run
`fit_uv_lines.py WD/zcheck 26 50 76 78 185 221 251 283 320 377 437 443 448 453 465 467`
(the 16 objects with C III] and/or Mg II but no optical spectrum).  It overlays the
fit (magenta) and marks the fitted peak; results in fit_uv_lines.json.
Calibration (fit_uv_lines_calibration.json): the same fit on 143 objects with a
good [O III] core gives peak minus [O III]: C III] FOS median -113 km/s (IQR
-259..+46), STIS +99 (-101..+334); Mg II +43 (-54..+237).  So C III] tests a
redshift only to ~450 km/s; Mg II to ~250 km/s.

Model tests (2026-12-03, 125 calibration objects with C III] and [O III]; env
switches UVFIT_SINGLE=1, UVFIT_FE3=1, default = two-Gaussian C III], no Fe III):
- one vs two C III] Gaussians: BIC favours two in ~half; peaks differ >200 km/s
  in 40/125; two gives the tighter FOS calibration (IQR 348 vs 428 km/s).
- adding Fe III UV34 (fixed ratios, one shift/width): BIC worse for the
  two-Gaussian model (median +11.5), no better calibration, and peaks become
  less stable (>200 km/s model disagreement in 49/125).  Not adopted.
Conclusion: the C III] peak is model-dependent at the 200-400 km/s level and is
only a coarse (~500 km/s) redshift check; count it only where stable across
models.  Mg II two-component is strongly favoured (BIC +43) and stable.

## NED text spectra (2026-12-03)
astroquery's Ned.get_spectra returns FITS only; NED also serves many spectra as
TEXT (UZC/FAST, Torrealba+2012 SPM, 6dF, 2dF, NFGS, H I profiles digitised from
papers, Cornell/ALFALFA H I ...).  GTR found the gap via CGCG 535-012.
survey_ned_all.py lists every file on NED's NEDspectra page (ned_all_listing.json);
missing .txt files are downloaded to data_v23/optical_lit/ned_txt/ (manifest
ned_txt_manifest.json) and read by build_optical3.py (run after build_optical2,
before fit_uv_lines).  Result: 108 objects gain panels; 345/366 with optical/H I.
Torrealba+2012 wavelength zero point: vs SDSS (1 object) -151 km/s, vs 3C 273
-114 km/s -- treat Torrealba [O III] offsets as uncertain by ~100-150 km/s.

## Redshift rules and full rebuild order (2026-12-04)
apply_rules.py decides every final redshift (rules 1-4; see its docstring) and
writes rules_final.json; ica/redshift_overrides.csv is generated from it.
Rebuild, from the work directory WD:
  apply_overrides.py WD/zcheck      (Table 1 z, final z, earlier revision, origin text)
  build_spectra.py WD/zcheck; build_optical.py WD; build_optical2.py WD; build_optical3.py WD
  fit_uv_lines.py WD/zcheck <16 UV-only rows>
  fit_narrow_overlay.py WD          (our [O III]/[O II] fit, drawn in magenta)
  run_page_test.py WD/zcheck <rows> (builds redshift_check.html and tests it)
Lines on the page: black = Table 1; amber = final (rules); purple dotted = earlier
revision; red dashed = rejected rule-1 candidate; magenta = our fits.

## NED preferred redshift (GTR 2026-12-06)
Where the catalog falls back on NED, it uses the redshift NED lists as
"Preferred" for the object (the basic-data redshift; astroquery
Ned.query_object 'Redshift'), queried 2026 November 19-21.  NED chooses it from
the published values and may change it, so the values used are recorded in
catalog_from_NED_preferred.csv and in rules_final.json (z_cat, catsrc = 'N').
Paper wording: "the redshift NED lists as preferred (queried November 2026)".
