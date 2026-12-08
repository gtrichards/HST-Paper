#!/bin/sh
# Mask-move replay:  ./run_maskfix_chain.sh [LABEL]      (default label: maskfix)
#   0. snapshot the fit folders and final/ -> archive_pre_LABEL_<stamp>  (the products are not touched)
#   1. shift_masks.py --replay LABEL : move every adopted fit's hand masks for the placement fix and
#      for redshift changes (see shift_masks.py), refit every measured object as iterNN_LABEL
#   2. before/after ledger, adopted fit against the replay  (diff_nread.py -> final/LABEL_diff.csv)
# BEST_ records are not changed.  Revert: rsync -a --delete $SNAP/fits/ pipeline_output/chosen_visit/fits/
set -u
LABEL=${1:-maskfix}
PY=/opt/homebrew/Caskroom/miniforge/base/bin/python
HERE=$(cd "$(dirname "$0")" && pwd)
LOG=$HERE/pipeline_output/final/${LABEL}_replay.log
SNAP=$HERE/pipeline_output/archive_pre_${LABEL}_$(date +%Y%m%d_%H%M)
cd "$HERE"
{
echo "START $(date)   label=$LABEL"
mkdir -p "$SNAP"
rsync -a pipeline_output/chosen_visit/fits/ "$SNAP/fits/"
rsync -a pipeline_output/final/ "$SNAP/final/"
git -C /Users/gtr/Work/git/HST-Paper rev-parse HEAD > "$SNAP/HST-Paper.commit"; git -C /Users/gtr/Work/git/HST-Paper status --short >> "$SNAP/HST-Paper.commit"
cp shift_masks.py "$SNAP/shift_masks.py.used"
ls "$SNAP/fits" | sed -n 's/^\([0-9][0-9][0-9]\)_.*/\1/p' | sort -u | sed 's/^0*//' > "$SNAP/INDICES.txt"
echo "snapshot verify (fits): $(diff -rq pipeline_output/chosen_visit/fits "$SNAP/fits" | wc -l) differing entries (want 0)"
echo "== 1. move masks and replay =="
$PY shift_masks.py --replay "$LABEL"
echo "== 2. ledger =="
$PY diff_nread.py --snap "$SNAP" --label "$LABEL" --csv "pipeline_output/final/${LABEL}_diff.csv"
echo "END $(date)"
echo MASKFIX_CHAIN_DONE
} > "$LOG" 2>&1
