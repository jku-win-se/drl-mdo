#!/usr/bin/env python
"""RQ4 follow-up on CRA_160: HV of the policies of experiments/rq4_noop.sh next to RQ4's cells A and C.

All three are sampled with masks and scored as in rq4_masking.py; they differ in training only:
  A     all masks (rq2matched)
  noop  all masks, but a feature may be assigned to its current class (rq4noop)
  C     no masks (rq4unmasked)

Prints the HV per seed, for the seeds that all three have, and the share of failed actions (noop: of actions
that did nothing) per tenth of the training.

Usage: rq4_noop.py [--models-dir GNN-MT/models/rl] [--rq2 evaluation/results/rq2]
"""

import argparse
import glob
import json
import os

import pandas as pd

import rq4_masking as rq4

INSTANCE = "CRA_160"
POLICIES = {"A": "rq2matched", "noop": "rq4noop", "C": "rq4unmasked"}


def hv_per_seed(models_dir, policy, indicator):
    values = {}
    for path in glob.glob(os.path.join(models_dir, "cra", f"{policy}-cra-{INSTANCE}", "*", "sampling_curve",
                                       "rq4-masking-on", "runtimes.json")):
        with open(path) as f:
            times = json.load(f)[INSTANCE]
        blocks = rq4.common.read_solutions(os.path.join(os.path.dirname(path), INSTANCE, "nn-solutions.txt"))
        seed = int(path.split(os.sep)[-4].split("-")[0])
        values[seed] = rq4.final_hv(blocks, times["batch_actions"], indicator)
    return pd.Series(values, dtype=float)


def failed_shares(models_dir, policy, seeds):
    rows = []
    for path in glob.glob(os.path.join(models_dir, "cra", f"{policy}-cra-{INSTANCE}", "*", "train_log.jsonl")):
        if int(path.split(os.sep)[-2].split("-")[0]) not in seeds:
            continue
        with open(path) as f:
            shares = pd.Series([json.loads(line)["invalid_action_share"] for line in f])
        rows.append(shares.groupby(shares.index * 10 // len(shares)).mean())
    return pd.concat(rows, axis=1).mean(axis=1) if rows else pd.Series(dtype=float)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models-dir", default=os.path.join(rq4.ROOT, "GNN-MT", "models", "rl"))
    parser.add_argument("--rq2", default=os.path.join(rq4.ROOT, "evaluation", "results", "rq2"))
    options = parser.parse_args()

    indicator = rq4.rq2_indicator(options.rq2, "cra", INSTANCE)
    table = pd.DataFrame({name: hv_per_seed(options.models_dir, policy, indicator) for name, policy in POLICIES.items()})
    shared = table.dropna()
    if shared.empty:
        raise SystemExit(f"No seed has finished samplings of all three:\n{table.notna().sum().to_string()}")
    print("HV per seed", shared.round(4).to_string(), sep="\n")
    print("\nMean", shared.mean().round(4).to_string(), sep="\n")
    shares = {name: failed_shares(options.models_dir, POLICIES[name], set(shared.index)) for name in ("noop", "C")}
    print("\nShare of failed actions per tenth of the training", pd.DataFrame(shares).round(3).to_string(), sep="\n")


if __name__ == "__main__":
    main()
