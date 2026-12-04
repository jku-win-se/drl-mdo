#!/bin/bash
# Evaluate the checkpoints of the RQ1a and RQ2 pilots (ac_fe100000.pth ... ac_fe1000000.pth), to set the
# training budget. Needs the pilot runs and a built server; runs one sampling at a time on port 8000.
#
# Usage: experiments/pilot_checkpoints.sh [rq1a|rq2]...   (default: rq1a rq2)
#
# rq1a: every checkpoint of every seed of experiments/rq1a_pilot.sh samples one batch of 20 episodes per
#       test model (the final test evaluation of the pilot, at every 100k FEs), on
#       models/generated/<case>/rq1/v2-seed-1/test.
# rq2:  every checkpoint of experiments/rq2_pilot.sh samples its benchmark instance in batches of one
#       episode per env (20 envs) until the EA budget B of experiments/ea/instances.csv, once per
#       sampling seed 1..SAMPLING_SEEDS (default 3). The pilot trained one seed, so the spread comes from
#       sampling alone.
#
# Environment: CASES="cra slb sp" (default all), SAMPLING_SEEDS=3, SMOKE=1 (only the 100k checkpoint of
# the first seed per case, rq2 with a 5k FE budget and one sampling seed, under the label ckpt-smoke).
#
# Results: <run>/sampling_curve/ckpt-eval/test-fe<k>/<model>/nn-solutions.txt (rq1a) and
#          <run>/sampling_curve/ckpt-eval/bench-fe<k>-s<seed>/<instance>/nn-solutions.txt (rq2): per batch
#          the cumulative FEs, then the archive so far; runtimes.json next to the model folders holds the
#          sampling wall time. Finished samplings (runtimes.json present) are skipped, so a rerun resumes.
#          Sampling logs: GNN-MT/models/rl/<case>/ckpt-eval/.
#
# Analysis (here or on another machine, after copying the run folders and, for rq2, the NSGA-II runs to
# evaluation/results/ea/<instance>/<group>/<config>/run_<n>.csv):
#   python evaluation/scripts/pilot_checkpoints.py
# writes evaluation/results/pilots/: test HV over training FEs (rq1a) and HV at B per checkpoint against
# NSGA-II (rq2), with the trade-off plane per checkpoint.

cd "$(dirname "$0")/.." || exit 1

PARTS=("$@")
[[ ${#PARTS[@]} -eq 0 ]] && PARTS=(rq1a rq2)
read -r -a CASE_LIST <<< "${CASES:-cra slb sp}"
SAMPLING_SEEDS=${SAMPLING_SEEDS:-3}
LABEL=ckpt-eval
SMOKE_FES=
if [[ -n $SMOKE ]]; then LABEL=ckpt-smoke; SAMPLING_SEEDS=1; SMOKE_FES=5000; fi

# Checkpoints of a run folder, in FE order (only the 100k one with SMOKE).
checkpoints() {
  local list
  list=$(ls "$1"/ac_fe*.pth 2>/dev/null | sort -V)
  if [[ -n $SMOKE ]]; then echo "$list" | head -1; else echo "$list"; fi
}

fe_of() {
  local name
  name=$(basename "$1" .pth)
  echo "${name#ac_fe}"
}

finished_runs() {
  local run
  for run in "$1"/*/; do
    [[ -f "$run/runtimes.json" ]] && echo "${run%/}"
  done
}

budget_of() {
  awk -F, -v c="$1" -v i="/$2.xmi" '$1 == c && index($2, i) == length($2) - length(i) + 1 { print $3 }' \
    experiments/ea/instances.csv
}

rq1a() {
  local c=$1
  local exp="GNN-MT/models/rl/$c/rq1a-pilot-$c-n20-gatv2-h8x16"
  local test="models/generated/$c/rq1/v2-seed-1/test"
  [[ -d $exp ]] || { echo "Skipping rq1a $c: no $exp" >&2; return 0; }
  [[ -d $test ]] || { echo "Error: no test dataset $test; run experiments/datasets.sh rq1" >&2; return 1; }
  local runs
  runs=$(finished_runs "$exp")
  [[ -n $SMOKE ]] && runs=$(echo "$runs" | head -1)
  local run ck fe
  for run in $runs; do
    for ck in $(checkpoints "$run"); do
      fe=$(fe_of "$ck")
      [[ -f "$run/sampling_curve/$LABEL/test-fe$fe/runtimes.json" ]] && continue
      echo "== rq1a $c $(basename "$run") fe $fe"
      ./run_policy.sh --case "$c" --mode batches --n-batches 1 --n-envs 20 \
        --checkpoint "$(realpath "$ck")" --models "$test" --label "$LABEL/test-fe$fe" || return 1
    done
  done
}

rq2() {
  local c=$1 instance
  case $c in
    cra) instance=CRA_160 ;;
    sp) instance=sprint-planning-model-6-stakeholders-124-items ;;
    slb) instance=model_hundred_stacks ;;
  esac
  local exp="GNN-MT/models/rl/$c/rq2pilot-$c-$instance"
  [[ -d $exp ]] || { echo "Skipping rq2 $c: no $exp" >&2; return 0; }
  local budget=${SMOKE_FES:-$(budget_of "$c" "$instance")}
  [[ -n $budget ]] || { echo "Error: no budget for $instance in experiments/ea/instances.csv" >&2; return 1; }
  local run ck fe s
  for run in $(finished_runs "$exp"); do
    for ck in $(checkpoints "$run"); do
      fe=$(fe_of "$ck")
      for s in $(seq 1 "$SAMPLING_SEEDS"); do
        [[ -f "$run/sampling_curve/$LABEL/bench-fe$fe-s$s/runtimes.json" ]] && continue
        echo "== rq2 $c $instance fe $fe sampling seed $s (budget $budget FEs)"
        ./run_policy.sh --case "$c" --mode batches --fes "$budget" --n-envs 20 --seed "$s" \
          --checkpoint "$(realpath "$ck")" --models "models/benchmark/$c/$instance.xmi" \
          --label "$LABEL/bench-fe$fe-s$s" || return 1
      done
    done
  done
}

for part in "${PARTS[@]}"; do
  [[ $part == rq1a || $part == rq2 ]] || { echo "unknown part '$part' (rq1a or rq2)" >&2; exit 1; }
  for c in "${CASE_LIST[@]}"; do
    "$part" "$c" || exit 1
  done
done
echo "Done. Analyze with: python evaluation/scripts/pilot_checkpoints.py${SMOKE:+ --label ckpt-smoke}"
