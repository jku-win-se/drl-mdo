#!/usr/bin/env python3
"""RQ4: HV and share of valid actions of policies trained and sampled with and without masks on nodes and values.
The mask on rules applies in every cell.

Reads the samplings of experiments/rq4.sh, four cells per instance:
  A  trained with masks, sampled with masks         rq2matched-<case>-<instance>, rq4-masking-on
  B  trained with masks, sampled without masks      rq2matched-<case>-<instance>, rq4-masking-off
  C  trained without masks, sampled with masks      rq4unmasked-<case>-<instance>, rq4-masking-on
  D  trained without masks, sampled without masks   rq4unmasked-<case>-<instance>, rq4-masking-off

HV is on the scale of RQ2: normalized by the ideal and nadir stored in RQ2's hv.json of the instance (written
by baseline_hv.py), reference point 1.1, without the input model (solution length 0). As in RQ2, batches
past 100,000 are dropped, here counted in environment steps, so all cells keep the same budget. A run without
any solution has HV 0. The share of valid actions covers the same batches as the sampling, dropped ones included.

Tests per instance, on the HV of the seeds, two-sided, Holm-adjusted over the four comparisons:
  A-B  the same policies, so paired by seed: Wilcoxon signed-rank
  A-D, B-D, A-C  different policies: Mann-Whitney U
A12 is the probability that a run of the first cell beats one of the second.

Usage: rq4_masking.py --out <dir> [--cases cra sp slb] [--models-dir GNN-MT/models/rl] [--rq2 evaluation/results/rq2]
                      [--expected-seeds 10]
Writes rq4_cells.csv/.tex (per instance and cell), rq4_tests.csv/.tex, rq4_per_run.csv and
rq4_failures.csv/.tex: the share of failed actions per cell, and how they split over the reasons, by the first
constraint an action violates (failure_reason in GNN-MT/drl/env/env_util.py), pooled over the seeds.
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
from pymoo.indicators.hv import HV
from scipy import stats

import analysis_common as common

BUDGET = 100000  # As in RQ2 (break_even.py).
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
INSTANCES = {
    "cra": ["CRA_18", "CRA_160"],
    #"sp": ["sprint-planning-model-4-stakeholders-42-items", "sprint-planning-model-6-stakeholders-124-items"],
    "slb": ["model_ten_stacks", "model_hundred_stacks"],
}
CELLS = {
    "A": ("rq2matched", "on"),
    "B": ("rq2matched", "off"),
    "C": ("rq4unmasked", "on"),
    "D": ("rq4unmasked", "off"),
}
TRAINED = {"rq2matched": "on", "rq4unmasked": "off"}
COMPARISONS = [("A", "D"), ("A", "B"), ("B", "D"), ("A", "C")]
PAIRED = {("A", "B")}


def rq2_indicator(rq2_dir, case, instance):
    path = os.path.join(rq2_dir, case, instance, "hv.json")
    if not os.path.exists(path):
        raise SystemExit(f"Missing {path}; RQ4 uses RQ2's normalization, so run rq2_hvs.sh first")
    with open(path) as f:
        rq2 = json.load(f)
    ideal, nadir = np.array(rq2["ideal"]), np.array(rq2["nadir"])
    return HV(ref_point=np.full(len(ideal), rq2["reference_point"]), ideal=ideal, nadir=nadir,
              zero_to_one=True, norm_ref_point=False)


def final_hv(blocks, batch_actions, indicator, budget=BUDGET):
    """HV of the archive after the last batch within ``budget`` environment steps."""
    if len(blocks) != len(batch_actions):
        raise SystemExit(f"{len(blocks)} batches of solutions, but {len(batch_actions)} of actions")
    within = [points for (_, points), steps in zip(blocks, np.cumsum(batch_actions)) if steps <= budget]
    if not within or within[-1].size == 0:
        return 0.0
    if within[-1].shape[1] != len(indicator.ideal):
        raise SystemExit(f"Solutions have {within[-1].shape[1]} objectives, RQ2's normalization {len(indicator.ideal)}; "
                         "was the sampling server built from another version than RQ2's?")
    points = within[-1][within[-1][:, -1] > 0]
    return float(indicator(points)) if len(points) else 0.0


def cell_rows(models_dir, case, instance, cell, indicator, expected_seeds):
    policy, masking = CELLS[cell]
    folder = os.path.join(models_dir, case, f"{policy}-{case}-{instance}")
    rows = []
    for run in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
        root = os.path.join(folder, run, "sampling_curve", f"rq4-masking-{masking}")
        if not os.path.exists(os.path.join(root, "runtimes.json")):  # Written last: the sampling is complete.
            continue
        with open(os.path.join(root, "runtimes.json")) as f:
            times = json.load(f)[instance]
        blocks = common.read_solutions(os.path.join(root, instance, "nn-solutions.txt"))
        rows.append({
            "case": case, "instance": instance, "cell": cell, "trained_masked": TRAINED[policy],
            "sampled_masked": masking, "seed": int(run.split("-")[0]),
            "hv": final_hv(blocks, times["batch_actions"], indicator),
            "valid_share": 1 - times["invalid_actions"] / times["actions"],
            "invalid": times["invalid_actions"],
            **{f"failed_{reason}": count for reason, count in times["failure_reasons"].items()},
            "steps": times["actions"], "fes": times["fes"], "seconds": times["seconds"],
        })
    seeds = {row["seed"] for row in rows}
    if len(rows) != expected_seeds or len(seeds) != expected_seeds:
        raise SystemExit(f"Cell {cell} of {instance}: {len(rows)} finished samplings of {len(seeds)} seeds in {folder}, "
                         f"expected {expected_seeds}")
    return rows


def compare(table, first, second):
    """p-value and A12 of one comparison of cells, on the HV per seed."""
    a = table[table["cell"] == first].set_index("seed")["hv"].sort_index()
    b = table[table["cell"] == second].set_index("seed")["hv"].sort_index()
    if (first, second) in PAIRED:
        if not a.index.equals(b.index):
            raise SystemExit(f"Cells {first} and {second} have different seeds")
        difference = a.values - b.values
        name, p = "wilcoxon", stats.wilcoxon(difference).pvalue if np.any(difference) else 1.0
    else:
        name, p = "mann-whitney-u", stats.mannwhitneyu(a, b, alternative="two-sided").pvalue
    return {"comparison": f"{first}-{second}", "test": name, "mean_hv_difference": a.mean() - b.mean(),
            "a12": common.a12(a.values, b.values), "p": p}


def tests(table):
    rows = [compare(table, *pair) for pair in COMPARISONS]
    for row, p in zip(rows, common.holm([row["p"] for row in rows])):
        row["p_holm"] = p
        row["significant"] = p < common.ALPHA
    return rows


def failure_shares(table, keys):
    """Per cell: failed actions as a share of all, and each reason as a share of the failed ones."""
    counts = table.groupby(keys, sort=False)[["steps", "invalid", *table.filter(like="failed_").columns]].sum()
    shares = counts.filter(like="failed_").div(counts["invalid"].where(counts["invalid"] > 0), axis=0)
    shares.insert(0, "failed_share", counts["invalid"] / counts["steps"])
    return shares.reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    parser.add_argument("--cases", nargs="+", choices=list(INSTANCES), default=list(INSTANCES))
    parser.add_argument("--models-dir", default=os.path.join(ROOT, "GNN-MT", "models", "rl"))
    parser.add_argument("--rq2", default=os.path.join(ROOT, "evaluation", "results", "rq2"))
    parser.add_argument("--expected-seeds", type=int, default=10)
    options = parser.parse_args()

    runs, comparisons = [], []
    for case in options.cases:
        for instance in INSTANCES[case]:
            indicator = rq2_indicator(options.rq2, case, instance)
            rows = [row for cell in CELLS
                    for row in cell_rows(options.models_dir, case, instance, cell, indicator, options.expected_seeds)]
            runs += rows
            comparisons += [{"case": case, "instance": instance, **row} for row in tests(pd.DataFrame(rows))]

    table = pd.DataFrame(runs)
    keys = ["case", "instance", "cell", "trained_masked", "sampled_masked"]
    cells = table.groupby(keys, sort=False).agg(
        seeds=("hv", "size"), mean_hv=("hv", "mean"), std_hv=("hv", lambda v: v.std(ddof=0)),
        mean_valid_share=("valid_share", "mean"), mean_steps=("steps", "mean"), mean_fes=("fes", "mean"),
        mean_seconds=("seconds", "mean"),
    ).reset_index()
    comparisons = pd.DataFrame(comparisons)
    failures = failure_shares(table, keys)
    common.write_table(failures, options.out, "rq4_failures", caption="Reasons of failed actions")
    common.write_table(cells, options.out, "rq4_cells", caption="HV with and without node masking")
    common.write_table(comparisons, options.out, "rq4_tests", caption="Effect of node masking on HV")
    table.to_csv(os.path.join(options.out, "rq4_per_run.csv"), index=False)
    print(cells.to_string(index=False), comparisons.to_string(index=False),
          failures.to_string(index=False), sep="\n\n")


if __name__ == "__main__":
    main()
