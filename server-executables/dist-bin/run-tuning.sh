#!/usr/bin/env bash
# Run a MOMoT tuning phase (EA or Q-learning) of one case, on the case's own models or on .xmi files.
#
# Usage: run-tuning.sh <cra|sp|slb> [MODEL.xmi ...] -- <tuning options>
#   MODEL.xmi   instances to run on, one after the other (any path). Without them, the tuning options
#               choose the model (-m NAME) among the case's own models in cases/<case>/ (cra: problem/, sp: model/, slb: model/model/).
#
# Example, one fixed NSGA-II configuration for 100000 evaluations and 10 runs on two instances:
#   run-tuning.sh cra models/benchmark/cra/CRA_18.xmi models/benchmark/cra/CRA_35.xmi -- \
#     --phase population --algorithms NSGAII --pop-sizes 100 \
#     --crossover ONE_POINT --mutations PLACEHOLDER+VARIABLE --pc 1.0 --pm 0.1 \
#     -s 320 -e 100000 -r 10 --seed 42 --out "$PWD/results/nsga2"
#
# Results: <out>/<model>/<phase>/<configId>/ (default out: cases/<case>/output/tuning, relative to
# the case folder). Settings from the environment:
#   JAVA_BIN    java binary (default: java on PATH), Java 17 or newer
#   JAVA_OPTS   JVM options (default: -Xmx8g plus the --add-opens the tuning runner needs)
set -euo pipefail

DIST="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
JAVA="${JAVA_BIN:-java}"
JAVA_OPTS="${JAVA_OPTS:--Xmx8g --add-opens java.base/java.util=ALL-UNNAMED --add-opens java.base/java.lang=ALL-UNNAMED}"

[[ $# -ge 1 ]] || { sed -n '2,20p' "$0"; exit 1; }
case "$1" in
  cra) MAIN=icmt.tool.momot.demo.CraTuning; MODEL_DIR=problem ;;
  sp)  MAIN=sprintplanning.SprintTuning;    MODEL_DIR=model ;;
  # the stack example resolves models relative to its module folder model/
  slb) MAIN=at.ac.tuwien.big.momot.examples.stack.StackTuning; MODEL_DIR=model/model ;;
  *) echo "Unknown case '$1' (cra, sp or slb)" >&2; exit 1 ;;
esac
CASE_DIR="$DIST/cases/$1"
shift

INSTANCES=()
while [[ $# -gt 0 && "$1" != "--" ]]; do
  [[ -f "$1" ]] || { echo "Instance not found: $1" >&2; exit 1; }
  INSTANCES+=("$(cd "$(dirname "$1")" && pwd)/$(basename "$1")")
  shift
done
[[ "${1:-}" == "--" ]] && shift
TUNING_ARGS=("$@")

run() {
  (cd "$CASE_DIR" && "$JAVA" $JAVA_OPTS -cp "$DIST/classes:$DIST/lib/*" "$MAIN" "$@")
}

if [[ ${#INSTANCES[@]} -eq 0 ]]; then
  run "${TUNING_ARGS[@]}"
  exit
fi

for instance in "${INSTANCES[@]}"; do
  name="$(basename "$instance" .xmi)"
  target="$CASE_DIR/$MODEL_DIR/$name.xmi"
  # The tuning mains look a model up by name in the case folder, so the instance is linked there.
  if [[ -e "$target" && ! -L "$target" ]] && ! cmp -s "$target" "$instance"; then
    echo "Error: $target exists and differs from $instance; rename the instance" >&2
    exit 1
  fi
  ln -sfn "$instance" "$target"
  echo "=== $name ==="
  run "${TUNING_ARGS[@]}" -m "$name"
done
