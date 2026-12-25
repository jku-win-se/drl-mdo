#!/usr/bin/env python
"""RQ4 follow-up on CRA: is a free action that does nothing why policies trained without masks do better?

1. Per tenth of an episode (experiments/rq4_steps.sh, rq4_noop.sh), averaged over the seeds: the share of actions
   that do nothing (failed, or doNothing) and the mean reward of the others. Also the number of seeds whose share is
   higher in the last tenth than in the first. Policies that do nothing on purpose do so late in an episode.
2. HV per seed on CRA_160, for the seeds that all three have, sampled with masks and scored as in rq4_masking.py.
   They differ in training only:
     A          all masks (rq2matched)
     doNothing  all masks, and the rule doNothing (rq4nothing)
     C          no masks (rq4unmasked)
   And the share of actions that did nothing per tenth of the training.

Usage: rq4_noop.py [--models-dir GNN-MT/models/rl] [--rq2 evaluation/results/rq2]
"""

import argparse
import glob
import json
import os

import pandas as pd

import rq4_masking as rq4

INSTANCE = "CRA_160"
POLICIES = {"A": "rq2matched", "doNothing": "rq4nothing", "C": "rq4unmasked"}
# Samplings with counts per step: policy, instance, label.
STEP_SAMPLINGS = (("rq4unmasked", "CRA_18", "rq4steps-masking-off"), ("rq4unmasked", "CRA_160", "rq4steps-masking-off"),
                  ("rq4nothing", "CRA_160", "rq4steps"))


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


def episode_tenths(models_dir, policy, instance, label):
    """Per seed (rows) and tenth of an episode: share of actions that did nothing, and mean reward of the others."""
    idle, reward = {}, {}
    for path in glob.glob(os.path.join(models_dir, "cra", f"{policy}-cra-{instance}", "*", "sampling_curve", label,
                                       "runtimes.json")):
        with open(path) as f:
            times = json.load(f)[instance]
        steps = pd.DataFrame({name: times[f"step_{name}"] for name in ("actions", "invalid_actions", "rewards")})
        tenths = steps.groupby(steps.index * 10 // len(steps)).sum()
        seed = int(path.split(os.sep)[-4].split("-")[0])
        idle[seed] = tenths["invalid_actions"] / tenths["actions"]
        applied = tenths["actions"] - tenths["invalid_actions"]
        reward[seed] = tenths["rewards"] / applied.where(applied > 0)
    return pd.DataFrame(idle).T, pd.DataFrame(reward).T


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models-dir", default=os.path.join(rq4.ROOT, "GNN-MT", "models", "rl"))
    parser.add_argument("--rq2", default=os.path.join(rq4.ROOT, "evaluation", "results", "rq2"))
    options = parser.parse_args()

    for policy, instance, label in STEP_SAMPLINGS:
        idle, reward = episode_tenths(options.models_dir, policy, instance, label)
        if idle.empty:
            print(f"{policy} on {instance}: no sampling {label} yet\n")
            continue
        print(f"{policy} on {instance}, per tenth of an episode ({len(idle)} seeds; share higher in the last tenth than "
              f"in the first: {(idle[9] > idle[0]).sum()})")
        print(pd.DataFrame({"does nothing": idle.mean(), "reward of the others": reward.mean()}).to_string(
            float_format="{:.4g}".format), end="\n\n")

    indicator = rq4.rq2_indicator(options.rq2, "cra", INSTANCE)
    table = pd.DataFrame({name: hv_per_seed(options.models_dir, policy, indicator) for name, policy in POLICIES.items()})
    shared = table.dropna()
    if shared.empty:
        raise SystemExit(f"No seed has finished samplings of all three:\n{table.notna().sum().to_string()}")
    print("HV per seed", shared.round(4).to_string(), sep="\n")
    print("\nMean", shared.mean().round(4).to_string(), sep="\n")
    shares = {name: failed_shares(options.models_dir, POLICIES[name], set(shared.index)) for name in ("doNothing", "C")}
    print("\nShare of actions that did nothing, per tenth of the training", pd.DataFrame(shares).round(3).to_string(), sep="\n")


if __name__ == "__main__":
    main()
