#!/usr/bin/env python3
"""Hyperparameter sensitivity in rewards: the plots of hp_sensitivity.py, with validation return instead of HV.

A sanity check of the HV plots: the same domains, levels, seeds, aggregate and bootstrap CI, for
    R=../../GNN-MT/models/rl
    python hp_sensitivity_reward.py \\
        --slb $R/slb/rq1b-slb-sage-w32 $R/slb/rq1a-slb-n20-p5-sage-rnn $R/slb/rq1b-slb-sage-w128 \\
        --cra $R/cra/rq1b-cra-gatv2-w32 $R/cra/rq1a-cra-n20-p5-gatv2-rnn $R/cra/rq1b-cra-gatv2-w128 \\
        --sp $R/sp/rq1b-sp-gatv2-w32 $R/sp/rq1a-sp-n20-p5-gatv2-rnn $R/sp/rq1b-sp-gatv2-w128 \\
        --labels w32 w64 w128 --name width --param "Width (hidden units)" --aggregate iqm --out ../results/rq1b

Validation return per run, of the policy the run hands on: eval_return_<variant> at the best checkpoint,
as val_reward in results_table.py (mean raw return over all validation episodes of all validation models).
Raw returns compare across levels of a domain, but not across domains.

Written to <out>/sensitivity_reward_<name>_<aggregate>.pdf and .csv, plus _per_run.csv.
"""

import argparse

import analysis_common as common
import hp_sensitivity
from results_table import val_reward

METRICS = ["validation"]
COLORS = {"validation": common.COLORS[0]}


def reward_per_run(runs, metric, options):
    return {run: val_reward(run, options.variant) for run in runs}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    hp_sensitivity.add_arguments(parser, METRICS, METRICS)
    parser.add_argument("--variant", default="stochastic", help="Validation variant")
    options = parser.parse_args()
    stem = f"sensitivity_reward_{options.name}_{options.aggregate}"
    hp_sensitivity.run(options, METRICS, COLORS, reward_per_run, "return", stem)


if __name__ == "__main__":
    main()
