#!/bin/bash
# Generate the datasets of the current plan; folders that already hold a dataset are skipped.
# Usage: experiments/datasets.sh [rq1] [rq2]   (default: both)
#
# rq1: per case, models/generated/<case>/rq1/v2-seed-1 with train-20/40/80/1000 (each nested in the next) and test/ (20);
#   no validation set. Sizes and properties are drawn uniformly from 0.95 x the smallest to 1.05 x the
#   largest benchmark value (generate_dataset.sh without --sizes); ranges.json records them.
#   "v2" keeps these apart from datasets of the earlier generator (rq1/12, rq1/seed-1).
# rq2: per benchmark instance, models/generated/<case>/rq2/<instance>/train-1000: 1,000 matched
#   models, size and properties within 5% of the instance's (generate_dataset.sh --match). The same
#   folders experiments/rq2_pilot.sh uses.
#
# Needs a server built from a MOMoT2 checkout with the current ModelGenerator.java
# (server-executables/build.sh); an older build rejects --benchmarks.
cd "$(dirname "$0")/.." || exit 1
set -e
PARTS=("$@")
(( ${#PARTS[@]} )) || PARTS=(rq1 rq2)

for part in "${PARTS[@]}"; do
  case $part in
    rq1)
      for c in cra slb sp; do
        ./generate_dataset.sh --case "$c" --train 20,40,80,1000 --test 20 --seed 1 \
          --out "models/generated/$c/rq1/v2-seed-1"
      done ;;
    rq2)
      for c in cra slb sp; do
        for benchmark in models/benchmark/"$c"/*.xmi; do
          instance=$(basename "$benchmark" .xmi)
          ./generate_dataset.sh --case "$c" --match "$benchmark" --train 1000 --seed 1 \
            --out "models/generated/$c/rq2/$instance"
        done
      done ;;
    *) echo "unknown part '$part' (rq1 or rq2)" >&2; exit 1 ;;
  esac
done
