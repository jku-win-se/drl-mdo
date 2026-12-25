#!/bin/bash
# RQ4 follow-up: at which step of an episode do the actions of policies trained without masks fail? Samples cell D of
# rq4.sh again for CRA (same seeds and budget), now with the counts per step in runtimes.json. No training.
#
# Usage: experiments/rq4_steps.sh   (2 instances x 10 seeds, 1-2 min each; a rerun skips finished samplings)
# Results: GNN-MT/models/rl/cra/rq4unmasked-cra-<instance>/<seed>-<ts>/sampling_curve/rq4steps-masking-off/.
# Analysis: evaluation/scripts/rq4_noop.py
cd "$(dirname "$0")/.." || exit 1
set -e
for instance in CRA_18 CRA_160; do
  ./run_policy.sh --case cra --mode batches --n-envs 20 --steps 100000 --masking off --label rq4steps \
    --policy-dir "rq4unmasked-cra-$instance" --checkpoint-name final_model.pth --models "models/benchmark/cra/$instance.xmi"
done
