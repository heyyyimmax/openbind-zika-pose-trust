#!/bin/bash
# gen4 shadow run on the blind set (PREREG-gen4shadow-2026-11-07). Label-free; Mac CPU; no Modal.
# TD and SA docking are independent (separate output folders), so they run side by side; every other step is sequential.
cd "$(dirname "$0")/../.." || exit 1
export OPENBIND_OPEN_HOLDOUT=yes-max-approved   # approved on 7 Nov for the shadow run (holdout crystals as templates)
PY=.venv/bin/python
DOCK=${DOCKMM_PYTHON:?set DOCKMM_PYTHON to the python of the conda-forge docking env (Vina, Meeko, RDKit)}
fail() { echo "CHAIN FAILED at $1 $(date +%H:%M)"; exit 1; }
echo "start $(date)"
$PY -I logs/zip-2026-11-11/gen4_blind_exclude7hp3.py prep blind --only "$(cat logs/zip-2026-11-11/gen4_blind_shadow_only.txt)" || fail prep
echo "prep done $(date +%H:%M)"
$DOCK -I scripts/gen4_blind_dock.py td blind > logs/gen4_blind_td.txt 2>&1 & P1=$!
$DOCK -I scripts/gen4_blind_dock.py sa blind > logs/gen4_blind_sa.txt 2>&1 & P2=$!
wait $P1 || fail td
echo "dock td done $(date +%H:%M)"
wait $P2 || fail sa
echo "dock sa done $(date +%H:%M)"
$PY -I logs/zip-2026-11-11/gen4_blind_exclude7hp3.py assemble blind || fail assemble
echo "assemble done $(date +%H:%M)"
$PY -I logs/zip-2026-11-11/gen4_blind_exclude7hp3.py pb blind > logs/gen4_blind_pb_chain.txt 2>&1 || fail pb
echo "pb done $(date +%H:%M)"
$PY -I logs/zip-2026-11-11/gen4_blind_exclude7hp3.py score blind > logs/gen4_blind_score.txt 2>&1 || fail score
echo "score done $(date +%H:%M)"
$PY -I logs/zip-2026-11-11/gen4_blind_exclude7hp3.py picks blind || fail picks
echo "CHAIN DONE $(date +%H:%M)"
