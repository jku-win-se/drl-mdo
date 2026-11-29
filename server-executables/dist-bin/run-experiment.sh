#!/usr/bin/env bash
# Run a set of fixed algorithm configurations on a set of instances, N runs each, one job after another.
#
# Usage: run-experiment.sh ALGORITHMS.csv INSTANCES.csv --runs N --out DIR [--first-run K] [--seed S] [--dry-run]
#
# ALGORITHMS.csv: one fixed configuration per algorithm and case (header row required)
#   case,algorithm,crossover,mutations,pc,pm,pop,alpha,gamma,explore_steps,eps,eps_min
#   cra,NSGAII,ONE_POINT,PLACEHOLDER+VARIABLE,1.0,0.1,100,,,,,
#   cra,QLEARNING,,,,,,0.5,0.99,10,1.0,0.05
#   algorithm: NSGAII, NSGAIII, SPEA2, MOEAD (crossover..pop required) or QLEARNING (alpha..eps_min required)
#
# INSTANCES.csv: the evaluation budget per instance (header row required)
#   case,instance,evaluations,solution_length
#   cra,models/benchmark/cra/CRA_18.xmi,50000,320
#   solution_length may be empty (case default); instance paths are relative to the current directory
#
# For every instance, every algorithm of the same case runs N times: runs K .. K+N-1 (K = --first-run, default 1),
# run k with seed S + k. Jobs and the runs within a job are strictly sequential. Jobs whose requested runs are
# already complete with the same settings are skipped, so an interrupted experiment can be started again.
# Adding runs: after --runs 3, the same command with --first-run 4 --runs 3 adds runs 4-6 (seeds S+4 .. S+6) to the
# same folders and keeps runs 1-3. Other settings (e.g. evaluations) than the existing runs remove those runs.
#
# Output in DIR:
#   <instance>/<population|qlearning>/<configId>/run_<k>.csv   archive snapshots; the last one is the run's
#                                                             non-dominated set (with elapsed_ms of the run)
#   <instance>/<population|qlearning>/<configId>/final_front.txt, DONE
#   jobs.csv   case, instance, algorithm, config_id, evaluations, start, end, status
#   runs.csv   case, instance, algorithm, config_id, run_file, nfe, elapsed_ms (from each run's final snapshot)
#
# JAVA_BIN and JAVA_OPTS as for run-tuning.sh.
set -euo pipefail

BIN="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

usage() { sed -n '2,30p' "$0"; exit 1; }
[[ $# -ge 2 ]] || usage
ALGORITHMS="$1"; INSTANCES="$2"; shift 2
RUNS=""; OUT=""; SEED=42; FIRST_RUN=1; DRY_RUN=false
while [[ $# -gt 0 ]]; do
  case "$1" in
    --runs) RUNS="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --first-run) FIRST_RUN="$2"; shift 2 ;;
    --dry-run) DRY_RUN=true; shift ;;
    *) echo "Unknown option: $1" >&2; usage ;;
  esac
done
[[ -n "$RUNS" && -n "$OUT" ]] || { echo "--runs and --out are required" >&2; usage; }
[[ "$RUNS" =~ ^[1-9][0-9]*$ && "$FIRST_RUN" =~ ^[1-9][0-9]*$ ]] || { echo "--runs and --first-run must be >= 1" >&2; exit 1; }
[[ -f "$ALGORITHMS" ]] || { echo "Not found: $ALGORITHMS" >&2; exit 1; }
[[ -f "$INSTANCES" ]] || { echo "Not found: $INSTANCES" >&2; exit 1; }
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"

# Rows without the header, blank lines and comments; CR from Windows editors removed.
rows() { tail -n +2 "$1" | tr -d '\r' | grep -v -E '^[[:space:]]*(#|$)' || true; }

# ---- validate the plan before anything runs
errors=0
err() { echo "Plan error: $*" >&2; errors=$((errors + 1)); }
declare -A CASE_HAS_ALGO=() CASE_HAS_INST=()
while IFS=, read -r case algo cx mut pc pm pop alpha gamma xsteps eps epsmin; do
  [[ "$case" =~ ^(cra|sp|slb)$ ]] || { err "$ALGORITHMS: unknown case '$case'"; continue; }
  CASE_HAS_ALGO[$case]=1
  case "$algo" in
    NSGAII|NSGAIII|SPEA2|MOEAD)
      [[ "$cx" =~ ^(ONE_POINT|TWO_POINT|UNIFORM)$ ]] || err "$ALGORITHMS: $case $algo: crossover '$cx'"
      [[ "$mut" =~ ^(PLACEHOLDER|PARAMETER|VARIABLE)(\+(PLACEHOLDER|PARAMETER|VARIABLE))*$ ]] \
        || err "$ALGORITHMS: $case $algo: mutations '$mut'"
      [[ -n "$pc" && -n "$pm" && "$pop" =~ ^[0-9]+$ ]] || err "$ALGORITHMS: $case $algo: pc, pm and pop are required" ;;
    QLEARNING)
      [[ -n "$alpha" && -n "$gamma" && "$xsteps" =~ ^[0-9]+$ && -n "$eps" && -n "$epsmin" ]] \
        || err "$ALGORITHMS: $case QLEARNING: alpha, gamma, explore_steps, eps and eps_min are required" ;;
    *) err "$ALGORITHMS: $case: unknown algorithm '$algo'" ;;
  esac
done < <(rows "$ALGORITHMS")
while IFS=, read -r case instance evals slen; do
  [[ "$case" =~ ^(cra|sp|slb)$ ]] || { err "$INSTANCES: unknown case '$case'"; continue; }
  CASE_HAS_INST[$case]=1
  [[ -f "$instance" ]] || err "$INSTANCES: instance not found: $instance"
  [[ "$evals" =~ ^[0-9]+$ ]] || err "$INSTANCES: $instance: evaluations '$evals'"
  [[ -z "$slen" || "$slen" =~ ^[0-9]+$ ]] || err "$INSTANCES: $instance: solution_length '$slen'"
done < <(rows "$INSTANCES")
for case in "${!CASE_HAS_INST[@]}"; do
  [[ -n "${CASE_HAS_ALGO[$case]:-}" ]] || err "case $case has instances but no algorithm"
done
for case in "${!CASE_HAS_ALGO[@]}"; do
  [[ -n "${CASE_HAS_INST[$case]:-}" ]] || err "case $case has algorithms but no instance"
done
(( errors == 0 )) || { echo "$errors plan error(s); nothing was run." >&2; exit 1; }

# ---- jobs: instance x algorithm of the same case
JOBS_CSV="$OUT/jobs.csv"
[[ -f "$JOBS_CSV" ]] || echo "case,instance,algorithm,config_id,evaluations,start,end,status" > "$JOBS_CSV"

tuning_args() { # algorithm row -> phase options
  local algo="$1" cx="$2" mut="$3" pc="$4" pm="$5" pop="$6" alpha="$7" gamma="$8" xsteps="$9" eps="${10}" epsmin="${11}"
  if [[ "$algo" == QLEARNING ]]; then
    echo "--phase qlearning --alpha-grid $alpha --gamma-grid $gamma --explore-steps-grid $xsteps --eps $eps --eps-min $epsmin"
  else
    echo "--phase population --algorithms $algo --pop-sizes $pop --crossover $cx --mutations $mut --pc $pc --pm $pm"
  fi
}

total=0; ran=0; skipped=0; failed=0
mapfile -t INSTANCE_ROWS < <(rows "$INSTANCES")
mapfile -t ALGORITHM_ROWS < <(rows "$ALGORITHMS")
for irow in "${INSTANCE_ROWS[@]}"; do
  IFS=, read -r icase instance evals slen <<< "$irow"
  for arow in "${ALGORITHM_ROWS[@]}"; do
    IFS=, read -r acase algo cx mut pc pm pop alpha gamma xsteps eps epsmin <<< "$arow"
    [[ "$acase" == "$icase" ]] || continue
    total=$((total + 1))
    read -r -a phase_args <<< "$(tuning_args "$algo" "$cx" "$mut" "$pc" "$pm" "$pop" "$alpha" "$gamma" "$xsteps" "$eps" "$epsmin")"
    args=("${phase_args[@]}" -e "$evals" -r "$RUNS" --first-run "$FIRST_RUN" --seed "$SEED" --out "$OUT")
    [[ -n "$slen" ]] && args+=(-s "$slen")

    # The runner's dry run names the configuration and says whether it is complete with these settings.
    plan="$("$BIN/run-tuning.sh" "$icase" "$instance" -- "${args[@]}" --dry-run 2>&1)" \
      || { echo "$plan" >&2; echo "Dry run failed for $instance / $algo" >&2; exit 1; }
    config_line="$(grep -A1 '^Configs: 1$' <<< "$plan" | tail -1 | sed 's/^ *//')"
    config_id="${config_line% (done)}"
    [[ -n "$config_id" ]] || { echo "$plan" >&2; echo "Could not read the configuration of $instance / $algo" >&2; exit 1; }
    label="[$total] $(basename "$instance" .xmi) / $config_id ($evals FEs, runs $FIRST_RUN-$((FIRST_RUN + RUNS - 1)))"

    if [[ "$config_line" == *" (done)" ]]; then
      echo "$label: done, skipped"
      skipped=$((skipped + 1))
      continue
    fi
    if $DRY_RUN; then
      echo "$label: to run"
      continue
    fi

    echo "$label: running"
    start="$(date -Is)"
    log="$OUT/$(basename "$instance" .xmi)-$config_id.log"
    if "$BIN/run-tuning.sh" "$icase" "$instance" -- "${args[@]}" > "$log" 2>&1 \
       && ! grep -q '^Failed configurations' "$log"; then
      status=ok; ran=$((ran + 1))
    else
      status=failed; failed=$((failed + 1))
      echo "  FAILED, see $log" >&2
    fi
    echo "$icase,$instance,$algo,$config_id,$evals,$start,$(date -Is),$status" >> "$JOBS_CSV"
  done
done

$DRY_RUN && { echo "Dry run: $total job(s), $skipped already done."; exit 0; }

# ---- runs.csv: nfe and elapsed time of every run's final snapshot
RUNS_CSV="$OUT/runs.csv"
echo "case,instance,algorithm,config_id,run_file,nfe,elapsed_ms" > "$RUNS_CSV"
for irow in "${INSTANCE_ROWS[@]}"; do
  IFS=, read -r icase instance evals slen <<< "$irow"
  name="$(basename "$instance" .xmi)"
  for config_dir in "$OUT/$name"/*/*/; do
    [[ -f "$config_dir/DONE" ]] || continue
    config_id="$(basename "$config_dir")"
    algo="${config_id%%_*}"
    for run_file in "$config_dir"run_*.csv; do
      [[ -f "$run_file" ]] || continue
      # last data row = final snapshot: generation,nfe,elapsed_ms,...
      tail -n 1 "$run_file" | awk -F, -v c="$icase" -v i="$instance" -v a="$algo" -v id="$config_id" \
        -v f="$(basename "$run_file")" '{ print c "," i "," a "," id "," f "," $2 "," $3 }' >> "$RUNS_CSV"
    done
  done
done

echo "Jobs: $total ($ran run, $skipped skipped, $failed failed). Results in $OUT (jobs.csv, runs.csv)."
(( failed == 0 ))
