#!/usr/bin/env python3
"""Training reward over PPO updates: one line per configuration, IQM (or mean) over its runs with a CI band.

Pass the experiment folders of the configurations to compare (one domain), for example
    python train_reward_over_fes.py --runs ../../GNN-MT/models/rl/slb/rq1a-slb-n20-p5-{sage,gatv2}-rnn \\
        --out ../results/rq1a/slb

Reads each run's train_log.jsonl, one row per PPO update (--metric, default macro_episode_return: the
mean over envs of each env's mean return of the episodes it completed in that update's rollout; raw
returns, training models). Short episodes complete more often within a rollout, so this weighs small
models more than validation does and sits below the validation return; compare its shape, not its level.

--smooth N takes a trailing mean over the last N updates of each run before aggregating. The curve is
the current value (best-so-far with --curve best-so-far); a stopped run holds its last value, and an x
marks where each run stopped. Other options as in val_reward_over_fes.py.
"""

import json
import os

import numpy as np
import pandas as pd

import analysis_common as common


def training_values(run, metric, smooth):
    """(updates, FEs, values) of the run's training log."""
    with open(os.path.join(run.path, "train_log.jsonl")) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if not rows or metric not in rows[0]:
        raise SystemExit(f"{run.path}: no '{metric}' in train_log.jsonl")
    values = pd.Series([row[metric] for row in rows], dtype=np.float64).rolling(smooth, min_periods=1).mean()
    return (np.array([row["iteration"] for row in rows]), np.array([row["fe"] for row in rows]),
            values.to_numpy())


def main():
    parser = common.parser_with_runs(__doc__)
    parser.add_argument("--metric", default="macro_episode_return", help="Column of train_log.jsonl")
    parser.add_argument("--smooth", type=int, default=1, help="Trailing mean over this many updates (default 1: none)")
    common.add_curve_arguments(parser, curve="current")
    options = parser.parse_args()

    runs = common.find_runs(options.runs)
    points = {run: training_values(run, options.metric, options.smooth) for run in runs}
    curves, stops, fe_axis = common.curves_over_training(runs, points, options, hold="last")
    options.variant = "train"
    name = f"train_reward_{options.metric.replace('/', '-')}" + (f"_smooth{options.smooth}" if options.smooth > 1 else "")
    common.write_curves(curves, stops, fe_axis, runs, options, name, "training return",
                        "Training return (macro over envs)")


if __name__ == "__main__":
    main()
