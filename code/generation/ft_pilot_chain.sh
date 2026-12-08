#!/bin/zsh
# Downloaded Protenix output -> flat layout -> PoseBusters -> official-scorer (Docker) for ONE fine-tune pilot/Phase D run.
# Tune compounds only for scoring (score_poses.py refuses holdout compounds unless the approved opening is declared; this script never sets that variable).
#
#   scripts/ft_pilot_chain.sh NAME EXPECT_COMPOUNDS EXPECT_SEEDS RAW_DIR [RAW_DIR ...]
# Output: $OUT_ROOT/ftpilot_NAME_flat/ (default OUT_ROOT=predictions) with sample_map.csv, posebusters_samples.csv and, unless NO_SCORE=1, scores_ost.csv.
# Optional env:
#   NAMES_FILE    exact compound set (one per line); always give it for the 21 held-out compounds (data/finetune/pilot_g1_order.txt)
#   SEED_LIST     exact seed numbers, e.g. 101,102,103 (a Phase D arm); checked in every compound folder
#   EXPECT_SAMPLES (default 5)   LIGANDS (default data/devset/devset.csv)   OUT_ROOT
#   NO_SCORE=1    label-free run (Phase D predictions of holdout compounds): flatten + PoseBusters only, the scorer is NEVER started
# Stops at the first failure and says which step failed. A failed flatten leaves a partial $OUT: remove it by hand before a rerun (reruns refuse to overwrite).
# Needs Docker running and the image ost-score:2.12.0 (unless NO_SCORE=1). It prints row counts only, never pass counts (held-out numbers are read by ft_pilot_readout.py).
cd "$(dirname "$0")/.." || exit 1
NAME=$1; NC=$2; NS=$3; shift 3
RAWS=("$@")
OUT_ROOT=${OUT_ROOT:-predictions}; LIG=${LIGANDS:-data/devset/devset.csv}; K=${EXPECT_SAMPLES:-5}
OUT=$OUT_ROOT/ftpilot_${NAME}_flat
[[ -z "$NAME" || -z "$NC" || -z "$NS" || ${#RAWS} -eq 0 ]] && { echo "usage: $0 NAME EXPECT_COMPOUNDS EXPECT_SEEDS RAW_DIR..."; exit 2; }
if [[ -z "$NO_SCORE" ]]; then
  docker info >/dev/null 2>&1 || { echo "FAIL: Docker is not running"; exit 1; }
  docker image inspect ost-score:2.12.0 >/dev/null 2>&1 || { echo "FAIL: image ost-score:2.12.0 missing"; exit 1; }
fi
[[ -e $OUT ]] && { echo "FAIL: $OUT exists; runs are never overwritten"; exit 1; }
EXTRA=(); [[ -n "$NAMES_FILE" ]] && EXTRA+=(--names-file "$NAMES_FILE"); [[ -n "$SEED_LIST" ]] && EXTRA+=(--seed-list "$SEED_LIST")
echo "[1/3] flatten $NAME"
.venv/bin/python -I scripts/protenix_flatten_multiseed.py $OUT $NAME $LIG "${RAWS[@]}" --expect-compounds $NC --expect-seeds $NS --expect-samples $K "${EXTRA[@]}" || { echo "FAIL at flatten"; exit 1; }
EXPECT=$(( NC * NS * K ))
echo "[2/3] PoseBusters (SMILES-redock gate) $NAME"
.venv/bin/python -I scripts/select_boltz_samples.py $OUT $OUT/submission $LIG > $OUT/pb.txt 2>&1 || { echo "FAIL at PoseBusters, see $OUT/pb.txt"; exit 1; }
PB=$(( $(wc -l < $OUT/posebusters_samples.csv) - 1 ))
[[ $PB -eq $EXPECT ]] || { echo "FAIL: posebusters_samples.csv has $PB rows, expected $EXPECT"; exit 1; }
PBERR=$(grep -c "error:" $OUT/posebusters_samples.csv)
[[ $PBERR -eq 0 ]] || { echo "FAIL: $PBERR PoseBusters rows carry an 'error:' (an exception counted as a failing sample); see $OUT/posebusters_samples.csv"; exit 1; }
if [[ -n "$NO_SCORE" ]]; then echo "OK $NAME: $EXPECT samples flattened and PB-gated; scoring skipped (NO_SCORE=1, label-free run) -> $OUT"; exit 0; fi
echo "[3/3] official scorer (Docker) $NAME"
docker run --rm --platform linux/amd64 -v "$PWD":/work -w /work --entrypoint ost ost-score:2.12.0 scripts/score_poses.py $OUT > $OUT/score.txt 2>&1 || { echo "FAIL at scoring, see $OUT/score.txt"; exit 1; }
SC=$(( $(wc -l < $OUT/scores_ost.csv) - 1 ))
[[ $SC -eq $EXPECT ]] || { echo "FAIL: scores_ost.csv has $SC rows, expected $EXPECT"; exit 1; }
echo "OK $NAME: $EXPECT samples flattened, PB-gated and scored -> $OUT"
