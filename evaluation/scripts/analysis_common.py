"""Shared utilities of the analysis scripts: finding runs, reading solutions, HV and statistics.

The scripts only read run folders. All objectives are minimized (maximized ones are stored
negated), and infeasible and length-0 states never reach the solution files.
"""

import argparse
import ast
import csv
import json
import os
import re
import warnings
from collections import namedtuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from pymoo.indicators.hv import HV
from scipy import stats

ALPHA = 0.05
TIE_TOLERANCE = 1e-6
REFERENCE_POINT = 1.1
PHASE = re.compile(r"iter(\d+)-t(\d+)$")

# setting: experiment folder name. path: <experiment>/<seed>-<ts>.
Run = namedtuple("Run", "path setting seed case")

# Plots: seaborn's whitegrid theme with its colorblind palette. The line style is a second encoding,
# so identity survives grayscale printing.
sns.set_theme(context="paper", style="whitegrid", palette="colorblind")
COLORS = sns.color_palette("colorblind").as_hex()
STYLES = ["-", "--", "-.", ":"]


def find_runs(experiments):
    """Completed seeds (those with runtimes.json) of the given experiment folders."""
    runs = []
    for experiment in experiments:
        experiment = os.path.abspath(experiment)
        if not os.path.isdir(experiment):
            raise SystemExit(f"Not an experiment folder: {experiment}")
        seeds = {}
        for entry in sorted(os.listdir(experiment)):
            path = os.path.join(experiment, entry)
            if not re.match(r"\d+-", entry) or not os.path.isdir(path):
                continue
            if not os.path.exists(os.path.join(path, "runtimes.json")):
                print(f"Warning: skipping unfinished run {path}")
                continue
            seed = int(entry.split("-")[0])
            if seed in seeds:
                raise SystemExit(
                    f"Seed {seed} has two finished runs, which would be counted twice:\n"
                    f"  {seeds[seed]}\n  {path}\nRemove the outdated one."
                )
            seeds[seed] = path
            runs.append(
                Run(path, os.path.basename(experiment), seed, os.path.basename(os.path.dirname(experiment)))
            )
    if not runs:
        raise SystemExit(f"No finished runs in {list(experiments)}")
    return runs


def read_solutions(path):
    """Solution file as a list of (FE, points). A file without FE lines is one block at FE 0."""
    blocks = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith("["):
                if not blocks:
                    blocks.append((0, []))
                blocks[-1][1].append(ast.literal_eval(line))
            else:
                blocks.append((int(line), []))
    return [(fe, np.array(points, dtype=np.float64)) for fe, points in blocks]


def final_datasets(run, dataset, folder):
    """Dataset folders of ``dataset`` below ``folder``; ``any`` takes all of them."""
    root = os.path.join(run.path, folder)
    if not os.path.isdir(root):
        return []
    if dataset == "any":
        return sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
    return [dataset] if os.path.isdir(os.path.join(root, dataset)) else []


def final_curves(run, dataset, folder="final_eval"):
    """{model: [(inference FE, archive after that batch), ...]} below final_eval or sampling_curve."""
    curves = {}
    for name in final_datasets(run, dataset, folder):
        root = os.path.join(run.path, folder, name)
        for model in sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))):
            if model in curves:
                raise SystemExit(f"{model} is in several final datasets of {run.path}; name one with --dataset")
            curves[model] = read_solutions(os.path.join(root, model, "nn-solutions.txt"))
    return curves


def validation_phases(run, variant="stochastic"):
    """{model: {(update, fe): points}} of the stored validation solutions."""
    root = os.path.join(run.path, "eval_solutions", variant)
    if not os.path.isdir(root):
        raise SystemExit(f"{run.path} has no stored validation solutions (--eval-save-solutions)")
    phases = {}
    for model in sorted(os.listdir(root)):
        phases[model] = {}
        for phase in sorted(os.listdir(os.path.join(root, model))):
            match = PHASE.match(phase)
            if match:
                blocks = read_solutions(os.path.join(root, model, phase, "nn-solutions.txt"))
                points = blocks[0][1] if blocks else np.empty((0, 0))
                phases[model][(int(match.group(1)), int(match.group(2)))] = points
    return phases


def training_curves(run):
    """{model: [(training FE, archive), ...]} of the server's running-solutions.txt.

    Only for training on one model, because the server merges the fronts of all its models.
    """
    with open(os.path.join(run.path, "run_args.json")) as f:
        train_path = json.load(f)["run_info"]["datasets"]["train"]
    if not train_path.endswith(".xmi"):
        raise SystemExit(f"The training archive needs training on one model, but {run.path} used {train_path}.")
    logs = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "server-executables", "output", "nn_logs")
    path = os.path.join(logs, run.case, run.setting, os.path.basename(run.path), "running-solutions.txt")
    if not os.path.exists(path):
        raise SystemExit(f"Missing {path}")
    return {os.path.basename(train_path)[: -len(".xmi")]: read_solutions(path)}


def checkpoint_log(run):
    """Rows of checkpoints.csv: one per tick of the training metric."""
    with open(os.path.join(run.path, "checkpoints.csv"), newline="") as f:
        return list(csv.DictReader(f))


def best_training_metric(run):
    rows = checkpoint_log(run)
    best = [row for row in rows if row["is_best"] == "True"]
    return float(best[0]["metric"]) if best else float("nan")


class Bounds:
    """Per model: min and max of each objective over all solutions of the compared runs."""

    def __init__(self):
        self.low = {}
        self.high = {}

    def add(self, model, points):
        if points.size == 0:
            return
        low, high = points.min(axis=0), points.max(axis=0)
        self.low[model] = np.minimum(self.low[model], low) if model in self.low else low
        self.high[model] = np.maximum(self.high[model], high) if model in self.high else high

    def normalize(self, model, points):
        span = self.high[model] - self.low[model]
        span = np.where(span > 0, span, 1.0)
        return (points - self.low[model]) / span

    def hv(self, model, points):
        if points.size == 0:
            return 0.0
        return hypervolume(self.normalize(model, points))


def hypervolume(normalized_points):
    """HV of normalized objectives with reference point 1.1 in every objective."""
    indicator = HV(ref_point=np.full(normalized_points.shape[1], REFERENCE_POINT))
    return float(indicator(normalized_points))


def primary_objective(case, points):
    """The reported raw objective, in its natural sign."""
    if case == "cra":
        # Columns -Cohesion, Coupling, length: CRA-Index = Cohesion - Coupling. Runs before the split
        # stored -CRA-Index, length.
        if points.shape[1] >= 3:
            return -(points[:, 0] + points[:, 1])
        return -points[:, 0]
    if case in ("sp", "sp_uc"):
        return points[:, 0] + points[:, 1]
    return points[:, 0]


def primary_points(case, points):
    """Objectives (primary, solution length), both minimized: the scalar the environment optimizes.

    CRA: -CRA-Index = -Cohesion + Coupling; SP: the sum of its first two columns. Other cases already
    store (primary, length).
    """
    if case in ("cra", "sp", "sp_uc") and points.size and points.shape[1] >= 3:
        return np.column_stack([points[:, 0] + points[:, 1], points[:, 2]])
    return points


def best_primary(case, points):
    values = primary_objective(case, points)
    return float(values.max() if case == "cra" else values.min())


def a12(values_a, values_b, tolerance=TIE_TOLERANCE):
    """Vargha-Delaney A12: probability that a value of A beats a value of B."""
    a = np.asarray(values_a, dtype=np.float64)[:, None]
    b = np.asarray(values_b, dtype=np.float64)[None, :]
    difference = a - b
    wins = (difference > tolerance).sum()
    ties = (np.abs(difference) <= tolerance).sum()
    return float((wins + 0.5 * ties) / difference.size)


def iqm(scores, axis=None):
    """Interquartile mean (Agarwal et al., 2021): the mean of the middle 50% of the scores."""
    return stats.trim_mean(scores, 0.25, axis=axis)


def iqr(scores):
    """Interquartile range Q3 - Q1 of all scores."""
    q1, q3 = np.percentile(np.asarray(scores, dtype=np.float64).ravel(), [25, 75])
    return float(q3 - q1)


def bootstrap_indices(runs, tasks, resamples, seed):
    """Stratified bootstrap (Agarwal et al., 2021): runs drawn with replacement, separately per task.

    Shape (resamples, runs, tasks). Reuse it across FEs and metrics so every estimate sees the same
    resamples.
    """
    return np.random.default_rng(seed).integers(0, runs, size=(resamples, runs, tasks))


AGGREGATES = {"iqm": iqm, "mean": lambda scores, axis=None: np.mean(scores, axis=axis)}


def stratified_ci(scores, indices, aggregate="iqm", confidence=0.95):
    """Aggregate (iqm or mean) of a (runs, tasks) score matrix with its percentile bootstrap CI over ``indices``."""
    statistic = AGGREGATES[aggregate]
    scores = np.asarray(scores, dtype=np.float64)
    resampled = scores[indices, np.arange(scores.shape[1])]  # (resamples, runs, tasks)
    estimates = statistic(resampled.reshape(len(indices), -1), axis=1)
    tail = (1 - confidence) / 2 * 100
    low, high = np.percentile(estimates, [tail, 100 - tail])
    return float(statistic(scores.ravel())), float(low), float(high)


def holm(p_values):
    """Holm-adjusted p-values, in the given order."""
    p_values = np.asarray(p_values, dtype=np.float64)
    adjusted = np.empty_like(p_values)
    running = 0.0
    for position, index in enumerate(np.argsort(p_values)):
        running = max(running, (len(p_values) - position) * p_values[index])
        adjusted[index] = min(running, 1.0)
    return adjusted


def rank_within_blocks(table):
    """HV per complete (model, seed) block, and each setting's rank in it; rank 1 is the highest."""
    wide = table.pivot_table(index=["model", "seed"], columns="setting", values="hv", aggfunc="mean")
    incomplete = int(wide.isna().any(axis=1).sum())
    if incomplete:
        print(f"Warning: dropping {incomplete} blocks without a value for every setting")
        wide = wide.dropna()
    ranks = wide.apply(lambda row: stats.rankdata(-row.values), axis=1, result_type="expand")
    ranks.columns = wide.columns
    return wide, ranks


def parser_with_runs(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--runs", nargs="+", required=True, help="Experiment folders, one per setting")
    parser.add_argument("--out", required=True, help="Output folder")
    return parser


def write_table(table, directory, name, caption=None):
    """CSV for further use, LaTeX for the thesis."""
    os.makedirs(directory, exist_ok=True)
    table.to_csv(os.path.join(directory, f"{name}.csv"), index=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)  # to_latex's future defaults
        latex = table.to_latex(index=False, float_format="%.4f", caption=caption, escape=True)
    with open(os.path.join(directory, f"{name}.tex"), "w") as f:
        f.write(latex)


def read_runtimes(run):
    with open(os.path.join(run.path, "runtimes.json")) as f:
        return json.load(f)


def plot_curves(curves, path, title, x_label, y_label):
    """One line per setting with its spread: columns setting, fe, mean, std."""
    settings = list(dict.fromkeys(curves["setting"]))
    if len(settings) > len(COLORS):
        print(f"Warning: {len(settings)} settings exceed the {len(COLORS)} distinct colors; plot fewer.")
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    for i, setting in enumerate(settings):
        part = curves[curves["setting"] == setting]
        color = COLORS[i % len(COLORS)]
        ax.fill_between(part["fe"], part["mean"] - part["std"], part["mean"] + part["std"],
                        color=color, alpha=0.2, linewidth=0)
        sns.lineplot(data=part, x="fe", y="mean", ax=ax, color=color, linewidth=1.6,
                     linestyle=STYLES[i % len(STYLES)], label=setting, marker="o" if len(part) == 1 else None,
                     markersize=6, errorbar=None)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_title(title, loc="left")
    sns.despine(ax=ax)
    if len(settings) > 1:
        ax.legend(frameon=False)
    elif ax.get_legend():
        ax.get_legend().remove()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def curves_at_grid(rows, points=200):
    """Average step curves over seeds: rows of (setting, seed, fes, values) on a shared FE grid.

    A run that ended early holds its last value, so seeds that converged sooner still count.
    """
    highest = max(fes[-1] for _, _, fes, _ in rows)
    grid = np.unique(np.linspace(1, highest, points).astype(int))
    table = []
    for setting, seed, fes, values in rows:
        positions = np.searchsorted(fes, grid, side="right") - 1
        at_grid = np.where(positions >= 0, values[np.maximum(positions, 0)], np.nan)
        table += [{"setting": setting, "seed": seed, "fe": fe, "value": value}
                  for fe, value in zip(grid, at_grid)]
    return pd.DataFrame(table)


def summarize_curves(table, value="value"):
    """Mean over seeds per (setting, fe), with std and the number of seeds."""
    grouped = table.groupby(["setting", "fe"])[value]
    return pd.DataFrame({"mean": grouped.mean(), "std": grouped.std(ddof=1).fillna(0.0),
                         "seeds": grouped.count()}).reset_index()


def best_checkpoint(run):
    """(update, FE) of the policy the run hands on: the last checkpoint row marked best."""
    best = [row for row in checkpoint_log(run) if row["is_best"] == "True"]
    if not best:
        raise SystemExit(f"{run.path} marks no best checkpoint in checkpoints.csv")
    return int(best[-1]["update"]), int(best[-1]["fe"])


def best_checkpoint_fe(run):
    """FE of the policy the run hands on."""
    return best_checkpoint(run)[1]


def hold_after_stop(fes, values, grid, best_fe):
    """values at validation FEs read at the grid as a step curve; after the last phase, the best holds.

    A stopped run keeps the value of the policy it hands on, so it still counts at later FEs.
    """
    fes, values = np.asarray(fes), np.asarray(values)
    positions = np.searchsorted(fes, grid, side="right") - 1
    if (positions < 0).any():
        raise SystemExit("The FE grid starts before a run's first validation phase")
    at_grid = values[positions].astype(np.float64)
    at_grid[np.asarray(grid) > fes[-1]] = values[list(fes).index(best_fe)]
    return at_grid


def aggregate_curve(matrix, grid, resamples, seed, aggregate="iqm", confidence=0.95):
    """Aggregate (iqm or mean) with its stratified bootstrap CI at each FE of the grid.

    matrix: (runs, len(grid), tasks). With one task, this is the plain percentile bootstrap over runs.
    """
    runs, _, tasks = matrix.shape
    indices = bootstrap_indices(runs, tasks, resamples, seed)
    rows = [(x, *stratified_ci(matrix[:, g, :], indices, aggregate, confidence)) for g, x in enumerate(grid)]
    return pd.DataFrame(rows, columns=["x", "value", "ci_low", "ci_high"])


def add_curve_arguments(parser, curve="best-so-far"):
    """Options shared by the over-training plots."""
    parser.add_argument("--variant", default="stochastic", help="Validation variant: stochastic or greedy")
    parser.add_argument("--x", choices=["updates", "fes"], default="updates",
                        help="x-axis: PPO updates with FEs on a second axis (default), or FEs")
    parser.add_argument("--curve", choices=["best-so-far", "current"], default=curve,
                        help=f"best-so-far: running best per run; current: value of the current policy (default {curve})")
    parser.add_argument("--after-stop", choices=["hold", "cap"], default="hold",
                        help="hold: stopped runs keep their value (default); cap: end each curve at its shortest run")
    parser.add_argument("--aggregate", choices=sorted(AGGREGATES), default="iqm",
                        help="Statistic over runs: iqm (default) or mean")
    parser.add_argument("--resamples", type=int, default=10000, help="Bootstrap resamples")
    parser.add_argument("--seed", type=int, default=0, help="Seed of the bootstrap")
    parser.add_argument("--title", help="Plot title")


def curves_over_training(runs, points, options, hold="best-checkpoint"):
    """Aggregate curve per configuration; returns (curves, stops, fe_axis).

    points: {run: (updates, FEs, values)}, one entry per logged point. The x-axis is options.x.
    best-so-far takes the running max per run. A stopped run holds its last best-so-far value, with
    --curve current the value at its best checkpoint (hold="best-checkpoint") or its last value
    (hold="last"). The grid is the union of all runs' x values. fe_axis is (updates, mean FE over runs)
    to label FEs on a second axis, or None with --x fes.
    """
    column = 0 if options.x == "updates" else 1
    values = {run: (np.asarray(p[column]), np.asarray(p[2], dtype=np.float64)) for run, p in points.items()}
    if options.curve == "best-so-far":
        values = {run: (x, np.maximum.accumulate(v)) for run, (x, v) in values.items()}
    settings = list(dict.fromkeys(run.setting for run in runs))
    labels = short_labels(settings)
    grid = np.unique(np.concatenate([x for x, _ in values.values()]))
    curves, stops = [], {}
    for setting in settings:
        group = sorted((run for run in runs if run.setting == setting), key=lambda run: run.seed)
        run_stops = [values[run][0][-1].item() for run in group]
        if options.after_stop == "cap":
            setting_grid = grid[grid <= min(run_stops)]
            stops[labels[setting]] = [min(run_stops)]
        else:
            setting_grid = grid
            stops[labels[setting]] = run_stops
        if options.curve == "best-so-far" or hold == "last":
            held = {run: values[run][0][-1] for run in group}
        else:
            held = {run: best_checkpoint(run)[column] for run in group}
        matrix = np.stack([hold_after_stop(*values[run], setting_grid, held[run]) for run in group])[:, :, None]
        curve = aggregate_curve(matrix, setting_grid, options.resamples, options.seed, options.aggregate)
        curve.insert(0, "configuration", labels[setting])
        curve["runs"] = len(group)
        curve["active"] = [sum(x <= stop for stop in run_stops) for x in setting_grid]
        curves.append(curve)
        print(f"{labels[setting]}: {len(group)} runs (seeds {[run.seed for run in group]}), "
              f"stops at {options.x} {sorted(run_stops)}")
    curves = pd.concat(curves, ignore_index=True)
    fe_axis = None
    if options.x == "updates":
        pairs = pd.DataFrame(np.concatenate([np.column_stack(p[:2]) for p in points.values()]), columns=["u", "fe"])
        mean_fe = pairs.groupby("u")["fe"].mean()
        fe_axis = (mean_fe.index.to_numpy(np.float64), mean_fe.to_numpy(np.float64))
        curves.insert(2, "fe_mean", np.interp(curves["x"], *fe_axis))
    return curves.rename(columns={"x": "update" if options.x == "updates" else "fe"}), stops, fe_axis


def write_curves(curves, stops, fe_axis, runs, options, name, kind, y_label):
    """CSV and PDF named <name>_over_<x>_<variant>_<curve>_<aggregate>[_cap] in options.out."""
    os.makedirs(options.out, exist_ok=True)
    stem = f"{name}_over_{options.x}_{options.variant}_{options.curve}_{options.aggregate}" + (
        "_cap" if options.after_stop == "cap" else "")
    curves.to_csv(os.path.join(options.out, f"{stem}.csv"), index=False)
    domain = "/".join(sorted({run.case for run in runs}))
    if options.curve == "best-so-far":
        kind, y_label = "best-so-far " + kind, "Best-so-far " + y_label[0].lower() + y_label[1:]
    aggregate = "IQM" if options.aggregate == "iqm" else "Mean"
    title = options.title or f"{domain}: {kind}, {aggregate} with 95% bootstrap CI"
    plot_aggregate_curves(curves.rename(columns={"update": "x", "fe": "x"}), stops,
                          os.path.join(options.out, f"{stem}.pdf"), title, y_label, fe_axis)
    print(f"Written to {os.path.join(options.out, stem)}.pdf and .csv")


def short_labels(settings):
    """Settings without their shared prefix, cut at a '-': rq1a-sp-n20-sage-rnn -> sage-rnn."""
    if len(settings) == 1:
        return {settings[0]: settings[0]}
    prefix = os.path.commonprefix(list(settings))
    prefix = prefix[: prefix.rfind("-") + 1]
    return {s: s[len(prefix):] or s for s in settings}


def encodings(labels):
    """Color by encoder, line style by decoder for labels <encoder>-<decoder>; else by position."""
    parts = [label.rsplit("-", 1) for label in labels]
    if all(len(p) == 2 for p in parts):
        encoders = list(dict.fromkeys(p[0] for p in parts))
        decoders = list(dict.fromkeys(p[1] for p in parts))
        if len(encoders) <= len(COLORS) and len(decoders) <= len(STYLES):
            return ({l: COLORS[encoders.index(p[0])] for l, p in zip(labels, parts)},
                    {l: STYLES[decoders.index(p[1])] for l, p in zip(labels, parts)})
    return ({l: COLORS[i % len(COLORS)] for i, l in enumerate(labels)},
            {l: STYLES[i % len(STYLES)] for i, l in enumerate(labels)})


def plot_aggregate_curves(curves, stops, path, title, y_label, fe_axis=None):
    """One aggregate line per configuration with its CI band; an x marks where each run stopped.

    curves: columns configuration, x, value, ci_low, ci_high. stops: {configuration: [stop x per run]}.
    With fe_axis (updates, FEs), x is in updates and a second axis on top shows FEs in thousands;
    without it, x is in FEs.
    """
    labels = list(dict.fromkeys(curves["configuration"]))
    colors, styles = encodings(labels)
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for label in labels:
        part = curves[curves["configuration"] == label]
        color = colors[label]
        ax.fill_between(part["x"], part["ci_low"], part["ci_high"], color=color, alpha=0.2, linewidth=0,
                        step="post")
        sns.lineplot(data=part, x="x", y="value", ax=ax, color=color, linewidth=1.6, linestyle=styles[label],
                     drawstyle="steps-post", label=label, errorbar=None)
        for x in stops.get(label, []):
            y = part["value"].values[np.searchsorted(part["x"].values, x, side="right") - 1]
            ax.plot(x, y, marker="x", color=color, markersize=5, markeredgewidth=1.2, linestyle="none")
    if fe_axis is None:
        ax.set_xlabel("Training fitness evaluations")
    else:
        updates, fes = fe_axis
        ax.set_xlabel("PPO updates")
        top = ax.secondary_xaxis("top", functions=(lambda u: np.interp(u, updates, fes) / 1000,
                                                   lambda k: np.interp(k * 1000, fes, updates)))
        top.set_xlabel("Function evaluations (thousands)")
    ax.set_ylabel(y_label)
    ax.set_title(title, loc="left", y=1.0 if fe_axis is None else 1.2)
    sns.despine(ax=ax, top=fe_axis is None)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
