#!/usr/bin/env python3
"""Validation reward over training FEs: one line per configuration, IQM (or mean) over its runs with a CI band.

Pass the experiment folders of the configurations to compare (one domain), for example
    python val_reward_over_fes.py --runs ../../GNN-MT/models/rl/sp/rq1a-sp-n20-{sage,gatv2}-rnn \
        --out ../results/rq1a/sp

Metrics, read from each run's val_returns.csv (every validation phase, including FE 0):
  eval_return        The logged eval_return_<variant>: mean raw return over all validation episodes
                     of all models. Same reward function and models for every configuration, so it
                     compares across configurations; models with larger returns weigh more.
  eval_macro_return  The logged eval_macro_return_<variant>: mean over models of the return divided by
                     a scale frozen in each run's first phase. The scale differs between runs.

Each run gives one value per phase. The line is the IQM over runs (with 5 runs, the mean of the middle
3), or with --aggregate mean the mean, and the band its 95% percentile bootstrap CI over runs.

Curves (--curve):
  best-so-far  Default. At each FE, the best validation value the run reached so far (the anytime,
               fixed-budget view of COCO and IOHprofiler). Monotone, and a run that stopped keeps its
               final best-so-far value, which is what it delivers at any larger budget. Early stopping
               only counts improvements above a minimum delta and selects on eval_macro_return, so the
               checkpoint a run returns can be slightly below this value.
  current      The value of the current policy at each phase; a run that stopped holds the value of
               its best checkpoint.

Runs stop at different FEs (early stopping). With --after-stop hold (default), all curves run to the
longest run of the passed configurations and an x marks each run's stop; the CSV's 'active' column
counts runs still training. With --after-stop cap, a configuration's curve ends at its shortest run.
"""

import os

import pandas as pd

import analysis_common as common

Y_LABELS = {
    "eval_return": "Validation return (mean over episodes)",
    "eval_macro_return": "Validation return (macro, per-run scale)",
}


def phase_values(run, metric, variant):
    """(updates, FEs, values) of the run's validation phases."""
    returns = pd.read_csv(os.path.join(run.path, "val_returns.csv"))
    returns = returns[returns["variant"] == variant]
    if returns.empty:
        raise SystemExit(f"{run.path}: no validation returns of variant '{variant}'")
    if metric == "eval_return":
        weighted = (returns["mean_return"] * returns["episodes"]).groupby([returns["update"], returns["fe"]]).sum()
        values = weighted / returns.groupby(["update", "fe"])["episodes"].sum()
    else:
        values = returns.groupby(["update", "fe"])["normalized_return"].mean()
    return (values.index.get_level_values("update").to_numpy(), values.index.get_level_values("fe").to_numpy(),
            values.to_numpy())


def main():
    parser = common.parser_with_runs(__doc__)
    parser.add_argument("--metric", choices=sorted(Y_LABELS), default="eval_return")
    common.add_curve_arguments(parser)
    options = parser.parse_args()

    runs = common.find_runs(options.runs)
    points = {run: phase_values(run, options.metric, options.variant) for run in runs}
    curves, stops, fe_axis = common.curves_over_training(runs, points, options)
    common.write_curves(curves, stops, fe_axis, runs, options, f"val_reward_{options.metric}",
                        f"validation return ({options.variant})", Y_LABELS[options.metric])


if __name__ == "__main__":
    main()
