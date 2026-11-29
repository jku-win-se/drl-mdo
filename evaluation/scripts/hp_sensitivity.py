#!/usr/bin/env python3
"""Hyperparameter sensitivity: validation and test HV of each level of one hyperparameter, per domain.

Pass, per domain, one experiment folder per level in the same order as --labels, for example
    R=../../GNN-MT/models/rl
    python hp_sensitivity.py \\
        --slb $R/slb/rq1b-slb-sage-w32 $R/slb/rq1a-slb-n20-p5-sage-rnn $R/slb/rq1b-slb-sage-w128 \\
        --cra $R/cra/rq1b-cra-gatv2-w32 $R/cra/rq1a-cra-n20-p5-gatv2-rnn $R/cra/rq1b-cra-gatv2-w128 \\
        --sp $R/sp/rq1b-sp-gatv2-w32 $R/sp/rq1a-sp-n20-p5-gatv2-rnn $R/sp/rq1b-sp-gatv2-w128 \\
        --labels w32 w64 w128 --name width --param "Width (hidden units)" --aggregate iqm --out ../results/rq1b

The figure is a column with one panel per given domain (SLB, CRA, SP, in that order), titled with the
hyperparameter and its levels. In a panel each level is a row, labeled above its interval: the aggregate
over seeds with its 95% percentile bootstrap CI on the HV axis. --metrics picks test HV (default),
validation HV, or both, each in its own color. hp_sensitivity_reward.py draws the same for rewards.

HV per run (--metrics):
  test        HV of the best policy's final test solutions (final_eval/test, or test-greedy with
              --test-variant greedy), as test_hv in results_table.py: bounds per test model from all test
              solutions of the domain's passed runs, reference point 1.1, divided by 1.1^m, mean over
              test models.
  validation  HV at the run's best checkpoint, as in val_hv_over_fes.py (bounds per validation model from
              the best-checkpoint solutions of the domain's passed runs).
All levels of a domain share one normalization per metric, so their HVs are comparable with each other,
but not with another domain's or another call's.

Seeds: by default per domain only the seeds that every level finished, so each level averages over the
same seeds (the RQ1a folder can hold more seeds than the RQ1b ones). --all-seeds takes every finished run.

Written to <out>/sensitivity_<name>_<aggregate>.pdf and .csv, plus _per_run.csv.
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

import analysis_common as common
from results_table import test_hv
from val_hv_over_fes import phase_scores

DOMAINS = ["slb", "cra", "sp"]
METRICS = ["validation", "test"]
COLORS = {"validation": common.COLORS[0], "test": common.COLORS[1]}


def runs_per_level(folders, all_seeds):
    """Runs of the given experiment folders, restricted to the seeds all of them finished unless all_seeds."""
    settings = [os.path.basename(os.path.abspath(folder)) for folder in folders]
    if len(set(settings)) != len(settings):
        raise SystemExit(f"Experiment folders need distinct names: {settings}")
    runs = common.find_runs(folders)
    cases = sorted({run.case for run in runs})
    if len(cases) > 1:
        raise SystemExit(f"The folders mix domains {cases}; pass each domain's folders to its own option")
    seeds = {setting: {run.seed for run in runs if run.setting == setting} for setting in settings}
    missing = [setting for setting, found in seeds.items() if not found]
    if missing:
        raise SystemExit(f"No finished runs in {missing}")
    if not all_seeds:
        common_seeds = set.intersection(*seeds.values())
        if not common_seeds:
            raise SystemExit("The levels share no seed; use --all-seeds")
        dropped = {s: sorted(found - common_seeds) for s, found in seeds.items() if found - common_seeds}
        for setting, extra in dropped.items():
            print(f"Note: {setting}: leaving out seeds {extra}, which not every level finished (--all-seeds keeps them)")
        runs = [run for run in runs if run.seed in common_seeds]
    return settings, runs


def hv_per_run(runs, metric, options):
    if metric == "test":
        label = "test" if options.test_variant == "sampled" else "test-greedy"
        return test_hv(runs, label, options.objectives)
    scores = phase_scores(runs, options.variant, "best", options.objectives)
    return {run: float(values[list(fes).index(common.best_checkpoint_fe(run))])
            for run, (_, fes, values) in scores.items()}


def domain_tables(domain, folders, options, value_per_run):
    """Per-run values and the per-level summary of one domain, for each of options.metrics.

    value_per_run(runs, metric, options) returns {run: value} for the domain's runs.
    """
    settings, runs = runs_per_level(folders, options.all_seeds)
    level_of = dict(zip(settings, options.labels))
    ordered = sorted(runs, key=lambda run: (settings.index(run.setting), run.seed))
    per_run, summary = [], []
    for metric in options.metrics:
        value = value_per_run(runs, metric, options)
        per_run += [{"domain": domain, "metric": metric, "level": level_of[run.setting], "setting": run.setting,
                     "seed": run.seed, "value": value[run]} for run in ordered]
        for setting in settings:
            values = np.array([value[run] for run in ordered if run.setting == setting])
            indices = common.bootstrap_indices(len(values), 1, options.resamples, options.seed)
            point, low, high = common.stratified_ci(values[:, None], indices, options.aggregate)
            summary.append({"domain": domain, "metric": metric, "level": level_of[setting], "setting": setting,
                            "value": point, "ci_low": low, "ci_high": high,
                            "std": values.std(ddof=1) if len(values) > 1 else 0.0, "min": values.min(),
                            "max": values.max(), "seeds": len(values)})
    return per_run, summary


def plot_domain(ax, domain, labels, metrics, colors, summary):
    # Row offsets of the metrics; the y-axis is inverted, so the first metric is on top.
    offsets = dict(zip(metrics, [-0.12, 0.12] if len(metrics) == 2 else [0.0]))
    for row, level in enumerate(labels):
        for metric in metrics:
            stats = summary[(summary["metric"] == metric) & (summary["level"] == level)].iloc[0]
            ax.errorbar(stats["value"], row + offsets[metric],
                        xerr=[[stats["value"] - stats["ci_low"]], [stats["ci_high"] - stats["value"]]],
                        color=colors[metric], marker="o", markersize=5, capsize=3, elinewidth=1.4, zorder=3,
                        label=metric.capitalize() if row == 0 else None)
        top = summary[(summary["metric"] == metrics[0]) & (summary["level"] == level)].iloc[0]
        center = (top["ci_low"] + top["ci_high"]) / 2
        ax.text(center, row + offsets[metrics[0]] - 0.15, level, ha="center", va="bottom", fontsize=9)
    ax.set_ylim(len(labels) - 0.55, -0.7)
    ax.yaxis.set_visible(False)
    ax.grid(False)
    ax.set_title(domain.upper(), loc="left", fontsize=10)
    sns.despine(ax=ax, left=True)


def add_arguments(parser, metrics, default_metrics):
    """Arguments shared by the HV and the reward sensitivity plots."""
    for domain in DOMAINS:
        parser.add_argument(f"--{domain}", nargs="+", help=f"{domain.upper()} experiment folders, one per level")
    parser.add_argument("--labels", nargs="+", required=True, help="One label per level, in the folders' order")
    parser.add_argument("--name", required=True, help="Short name of the hyperparameter for the file names, e.g. lr")
    parser.add_argument("--param", help="Name of the hyperparameter in the title (default: --name)")
    parser.add_argument("--out", required=True, help="Output folder")
    parser.add_argument("--metrics", nargs="+", choices=metrics, default=default_metrics,
                        help=f"What to plot: any of {', '.join(metrics)} (default: {' '.join(default_metrics)})")
    parser.add_argument("--aggregate", choices=sorted(common.AGGREGATES), default="mean",
                        help="Statistic over seeds: mean (default) or iqm")
    parser.add_argument("--all-seeds", action="store_true", help="Every finished run, not only the shared seeds")
    parser.add_argument("--resamples", type=int, default=10000, help="Bootstrap resamples")
    parser.add_argument("--seed", type=int, default=0, help="Seed of the bootstrap")
    parser.add_argument("--title", help="Figure title (default: the --param name and the --labels)")


def run(options, metrics, colors, value_per_run, quantity, stem, prefix=""):
    """Tables and figure of the given domains: one panel each, one row per level, one interval per metric.

    The x-axis reads "<prefix> <metric> <quantity>", e.g. "Normalized test hypervolume". The CSVs and the
    PDF are written to <out>/<stem>.
    """
    options.metrics = [metric for metric in metrics if metric in options.metrics]
    domains = [domain for domain in DOMAINS if getattr(options, domain)]
    if not domains:
        raise SystemExit("Pass the folders of at least one domain (--slb, --cra, --sp)")
    for domain in domains:
        if len(getattr(options, domain)) != len(options.labels):
            raise SystemExit(f"--{domain}: {len(getattr(options, domain))} folders but {len(options.labels)} labels")

    per_run, summary = [], []
    for domain in domains:
        runs, levels = domain_tables(domain, getattr(options, domain), options, value_per_run)
        per_run += runs
        summary += levels
    per_run, summary = pd.DataFrame(per_run), pd.DataFrame(summary)

    os.makedirs(options.out, exist_ok=True)
    summary.to_csv(os.path.join(options.out, f"{stem}.csv"), index=False)
    per_run.to_csv(os.path.join(options.out, f"{stem}_per_run.csv"), index=False)

    height = (0.55 if len(options.metrics) == 2 else 0.4) * len(options.labels) + 0.9
    fig, axes = plt.subplots(len(domains), 1, figsize=(4.8, height * len(domains) + 0.4), squeeze=False)
    for ax, domain in zip(axes[:, 0], domains):
        plot_domain(ax, domain, options.labels, options.metrics, colors, summary[summary["domain"] == domain])
    aggregate = "IQM" if options.aggregate == "iqm" else "Mean"
    metric = options.metrics[0] if len(options.metrics) == 1 else ""
    name = " ".join(part for part in [prefix, metric, quantity] if part)
    axes[-1, 0].set_xlabel(f"{name[0].upper() + name[1:]} ({aggregate} with 95% bootstrap CI)")
    title = options.title or f"{options.param or options.name}: {', '.join(options.labels)}"
    fig.suptitle(title, x=0.02, ha="left", fontsize=11)
    if len(options.metrics) > 1:  # A row under the title.
        handles, legend_labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, legend_labels, loc="upper left", bbox_to_anchor=(0.01, 1 - 0.3 / fig.get_figheight()),
                   ncol=len(handles), frameon=False, fontsize=9)
    top = 0.3 if len(options.metrics) == 1 else 0.55  # Inches for the title, and the legend with two metrics.
    fig.tight_layout(rect=(0, 0, 1, 1 - top / fig.get_figheight()))
    fig.savefig(os.path.join(options.out, f"{stem}.pdf"))
    plt.close(fig)
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"Written to {os.path.join(options.out, stem)}.pdf, .csv and _per_run.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_arguments(parser, METRICS, ["test"])
    parser.add_argument("--test-variant", choices=["sampled", "greedy"], default="sampled",
                        help="Test solutions: sampled (final_eval/test, default) or greedy (test-greedy)")
    parser.add_argument("--variant", default="stochastic", help="Validation variant")
    parser.add_argument("--objectives", choices=["primary", "stored"], default="primary",
                        help="HV objectives, as in val_hv_over_fes.py (default: primary)")
    options = parser.parse_args()
    chosen = [metric for metric in METRICS if metric in options.metrics]
    stem = (f"sensitivity_{options.name}_{options.aggregate}"
            + ("" if chosen == ["test"] else "_" + "-".join(chosen))
            + ("_greedy" if options.test_variant == "greedy" else "")
            + ("_stored" if options.objectives == "stored" else ""))
    run(options, METRICS, COLORS, hv_per_run, "hypervolume", stem, prefix="normalized")


if __name__ == "__main__":
    main()
