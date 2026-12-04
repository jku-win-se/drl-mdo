#!/usr/bin/env python3
"""Checkpoints of the RQ1a and RQ2 pilots: how much training does a policy need?

Reads the samplings of experiments/pilot_checkpoints.sh (<run>/sampling_curve/<label>/...). Everywhere,
length-0 points (the unchanged input model) and non-finite points are dropped, and each HV view is
normalized by the ideal and nadir of the non-dominated union of all compared archives, reference point
1.1. Views: all objectives (with solution length) and, for CRA and SP, the trade-off plane (the two
objectives, length ignored).

RQ1a (range policies, test set): per checkpoint, the HV of each test model's archive (one batch of 20
episodes), normalized per model over all seeds and checkpoints. The IQM over seeds x test models with a
95% stratified bootstrap CI gives the curve over training FEs. The suggested budget is the first
checkpoint whose IQM reaches the lower CI bound of the 1M checkpoint.

RQ2 (matched policy, benchmark): per checkpoint, the HV of the sampling archive at the EA budget B, IQM
over sampling seeds with a bootstrap CI, against the IQM of the NSGA-II runs at B (their archive over all
rows up to B). Supersedes: the first checkpoint whose IQM exceeds the NSGA-II IQM; clearly: whose CI lies
above the NSGA-II CI. Per checkpoint also S*, the sampling FEs at which the IQM over sampling seeds of the
sampling-archive HV (all objectives) first reaches the NSGA-II IQM at B, and the break-even instance
count T / (B - S*), with T the checkpoint's training FEs.

Writes to --out (default evaluation/results/pilots/):
  rq1a_checkpoints.csv, rq1a_checkpoints.md, rq1a_checkpoints.pdf
  rq2_checkpoints.csv, rq2_checkpoints.md, rq2_<case>.pdf (HV at B over training FEs, NSGA-II as a band)
  and rq2_<case>_tradeoff.pdf (per checkpoint, the front of its archives at B in the trade-off plane
  against that of the NSGA-II runs)

Example (from the repository root):
  python evaluation/scripts/pilot_checkpoints.py
  python evaluation/scripts/pilot_checkpoints.py --parts rq2 --ea-root /data/ea --ea-include 'NSGAII_cx-UNIFORM'
"""

import argparse
import csv
import glob
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analysis_common as common  # noqa: E402
from mo_reward_eval import ROOT, budget_of, ea_entries, nondominated  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

RUNS = os.path.join(ROOT, "GNN-MT", "models", "rl")
RQ1A = {c: f"rq1a-pilot-{c}-n20-gatv2-h8x16" for c in ("cra", "slb", "sp")}
RQ2 = {
    "cra": "CRA_160",
    "slb": "model_hundred_stacks",
    "sp": "sprint-planning-model-6-stakeholders-124-items",
}
# Axes of the trade-off plot per case: (label, function of the stored minimized points).
PLOT_AXES = {
    "cra": (("Cohesion (higher is better)", lambda p: -p[:, 0]), ("Coupling (lower is better)", lambda p: p[:, 1])),
    "sp": (("CustomerImportanceDev", lambda p: p[:, 0]), ("SprintEffortDev", lambda p: p[:, 1])),
    "slb": (("SolutionLength", lambda p: p[:, 1]), ("StandardDeviation", lambda p: p[:, 0])),
}
RESAMPLES = 2000


def views(points_columns):
    out = {"all objectives": lambda p: p}
    if points_columns >= 3:
        out["trade-off plane"] = lambda p: p[:, :-1]
    return out


def clean(points):
    """Feasible solutions only: finite, and not the unchanged input model."""
    if points.size == 0:
        return points.reshape(0, 0)
    points = points[np.all(np.isfinite(points), axis=1)]
    return points[points[:, -1] > 0]


def normalizer(fronts):
    """Function normalizing points by the ideal and nadir of the non-dominated union of ``fronts``."""
    union = nondominated(np.vstack([f for f in fronts if len(f)]))
    ideal, nadir = union.min(axis=0), union.max(axis=0)
    span = np.where(nadir > ideal, nadir - ideal, 1.0)
    return lambda p: (p - ideal) / span


def hv(points, normalize):
    return common.hypervolume(normalize(points)) if len(points) else 0.0


def iqm_ci(scores, seed=0):
    """IQM of a (runs, tasks) matrix with its 95% stratified bootstrap CI."""
    scores = np.asarray(scores, dtype=np.float64)
    indices = common.bootstrap_indices(scores.shape[0], scores.shape[1], RESAMPLES, seed)
    return common.stratified_ci(scores, indices)


def label_fes(run_dir, label, pattern):
    """{training FE: folder} of the samplings of a run whose folder name matches ``pattern`` (group 1: FE)."""
    root = os.path.join(run_dir, "sampling_curve", label)
    found = {}
    for path in glob.glob(os.path.join(root, "*")):
        match = re.fullmatch(pattern, os.path.basename(path))
        if match and os.path.exists(os.path.join(path, "runtimes.json")):
            found.setdefault(int(match.group(1)), []).append(path)
    return found


def write_md(path, title, header, rows):
    lines = [title, "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    text = "\n".join(lines) + "\n"
    with open(path, "w") as f:
        f.write(text)
    print(text)


def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


# ---------------------------------------------------------------- RQ1a


def rq1a_case(case, label):
    experiment = os.path.join(RUNS, case, RQ1A[case])
    if not os.path.isdir(experiment):
        print(f"Skipping RQ1a {case}: no {experiment}")
        return None
    runs = common.find_runs([experiment])
    # archives[run][fe][model]
    archives = {}
    for run in runs:
        by_fe = {}
        for fe, (folder,) in label_fes(run.path, label, r"test-fe(\d+)").items():
            by_fe[fe] = {
                model: clean(common.read_solutions(os.path.join(folder, model, "nn-solutions.txt"))[-1][1])
                for model in sorted(os.listdir(folder))
                if os.path.isdir(os.path.join(folder, model))
            }
        if by_fe:
            archives[run.seed] = by_fe
    if not archives:
        print(f"Skipping RQ1a {case}: no samplings under {label} in {experiment}")
        return None
    fes = sorted(set.intersection(*(set(by_fe) for by_fe in archives.values())))
    models = sorted(set.intersection(*(set(by_fe[fes[0]]) for by_fe in archives.values())))
    seeds = sorted(archives)
    missing = [s for s in seeds if set(archives[s]) != set(fes)]
    if missing:
        print(f"Note: RQ1a {case}: seeds {missing} lack some checkpoints; using the common ones {fes}")
    columns = next(p.shape[1] for s in seeds for p in archives[s][fes[0]].values() if p.size)
    results = {}
    for view, transform in views(columns).items():
        fronts = {
            (s, fe, m): nondominated(transform(archives[s][fe][m])) if archives[s][fe][m].size else np.empty((0, 1))
            for s in seeds for fe in fes for m in models
        }
        normalize = {m: normalizer([fronts[(s, fe, m)] for s in seeds for fe in fes]) for m in models}
        curve = []
        for fe in fes:
            scores = [[hv(fronts[(s, fe, m)], normalize[m]) for m in models] for s in seeds]
            curve.append((fe, *iqm_ci(scores)))
        results[view] = curve
    return {"seeds": len(seeds), "models": len(models), "curves": results}


def rq1a(label, out):
    rows, md_rows, cases = [], [], {}
    for case in RQ1A:
        result = rq1a_case(case, label)
        if result is None:
            continue
        cases[case] = result
        for view, curve in result["curves"].items():
            final_low = curve[-1][2]
            suggested = next(fe for fe, value, _, _ in curve if value >= final_low)
            for fe, value, low, high in curve:
                rows.append([case, view, fe, value, low, high, result["seeds"], result["models"]])
            md_rows.append([
                case, view, result["seeds"], result["models"],
                " ".join(f"{v:.3f}" for _, v, _, _ in curve),
                f"{curve[-1][1]:.3f} [{curve[-1][2]:.3f}, {curve[-1][3]:.3f}]",
                f"{suggested // 1000}k",
            ])
            result.setdefault("suggested", {})[view] = suggested
    if not cases:
        return
    write_csv(os.path.join(out, "rq1a_checkpoints.csv"),
              ["case", "view", "fe", "hv_iqm", "ci_low", "ci_high", "seeds", "test_models"], rows)
    fes = [fe for fe, *_ in next(iter(next(iter(cases.values()))["curves"].values()))]
    write_md(
        os.path.join(out, "rq1a_checkpoints.md"),
        "RQ1a pilot: test HV per checkpoint, IQM over seeds x test models (95% stratified bootstrap CI for "
        f"the last checkpoint). Checkpoints: {', '.join(f'{fe // 1000}k' for fe in fes)}. Suggested budget: "
        "the first checkpoint whose IQM reaches the lower CI bound of the last one.",
        ["case", "view", "seeds", "test models", "IQM per checkpoint", "last [CI]", "suggested"],
        md_rows,
    )
    view_names = list(dict.fromkeys(v for c in cases.values() for v in c["curves"]))
    fig, axes = plt.subplots(len(view_names), len(cases), figsize=(4.2 * len(cases), 3.2 * len(view_names)),
                             squeeze=False)
    for j, (case, result) in enumerate(cases.items()):
        for i, view in enumerate(view_names):
            ax = axes[i, j]
            if view not in result["curves"]:
                ax.set_visible(False)
                continue
            curve = np.array(result["curves"][view])
            x = curve[:, 0] / 1000
            ax.plot(x, curve[:, 1], marker="o", color=common.COLORS[0])
            ax.fill_between(x, curve[:, 2], curve[:, 3], alpha=0.25, color=common.COLORS[0])
            ax.axhline(curve[-1, 2], ls=":", color="0.5", lw=1)
            ax.axvline(result["suggested"][view] / 1000, ls="--", color=common.COLORS[1], lw=1,
                       label=f"suggested {result['suggested'][view] // 1000}k")
            ax.set_title(f"{case.upper()}: {view}", fontsize=9)
            ax.set_xlabel("training FEs (k)")
            ax.set_ylabel("test HV (IQM, 95% CI)")
            ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "rq1a_checkpoints.pdf"), bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- RQ2


def pick_ea(ea_root, instance, include, budget):
    entries = ea_entries(ea_root, instance, include, budget)
    if not entries:
        print(f"Note: no NSGA-II runs matching '{include}' under {os.path.join(ea_root, instance)}; "
              "plotting DRL only")
        return None, {}
    if len(entries) > 1:
        raise SystemExit(f"Several EA configs match '{include}' for {instance}: {sorted(entries)}; "
                         "narrow --ea-include")
    name, runs = next(iter(entries.items()))
    return name, {run: points for run, points in runs.items()}


def step_curve(blocks, grid, normalize, transform):
    """HV of the archive at each FE of ``grid``: that of the last batch at or below it (0 before the first)."""
    values = np.zeros(len(grid))
    hvs = [(fe, hv(nondominated(transform(clean(points))) if points.size else points, normalize))
           for fe, points in blocks]
    for k, x in enumerate(grid):
        below = [value for fe, value in hvs if fe <= x]
        values[k] = below[-1] if below else 0.0
    return values


def rq2_case(case, label, ea_root, ea_include, out):
    instance = RQ2[case]
    experiment = os.path.join(RUNS, case, f"rq2pilot-{case}-{instance}")
    if not os.path.isdir(experiment):
        print(f"Skipping RQ2 {case}: no {experiment}")
        return []
    runs = common.find_runs([experiment])
    if len(runs) > 1:
        print(f"Note: RQ2 {case} has {len(runs)} training seeds; their samplings are pooled")
    budget = budget_of(case, instance)
    # samplings[fe] = list of batch blocks [(sampling FE, archive)], one per training seed x sampling seed
    samplings = {}
    for run in runs:
        for fe, folders in label_fes(run.path, label, r"bench-fe(\d+)-s\d+").items():
            for folder in folders:
                blocks = common.read_solutions(os.path.join(folder, instance, "nn-solutions.txt"))
                samplings.setdefault(fe, []).append([(f, p) for f, p in blocks if f <= budget])
    if not samplings:
        print(f"Skipping RQ2 {case}: no samplings under {label} in {experiment}")
        return []
    fes = sorted(samplings)
    at_budget = {fe: [clean(blocks[-1][1]) if blocks else np.empty((0, 0)) for blocks in samplings[fe]]
                 for fe in fes}
    ea_name, ea = pick_ea(ea_root, instance, ea_include, budget)
    columns = next(p.shape[1] for fe in fes for p in at_budget[fe] if p.size)

    rows, plots = [], {}
    for view, transform in views(columns).items():
        drl_fronts = {fe: [nondominated(transform(p)) if p.size else p for p in at_budget[fe]] for fe in fes}
        ea_fronts = [nondominated(transform(p)) for p in ea.values() if p.size]
        normalize = normalizer([f for fs in drl_fronts.values() for f in fs] + ea_fronts)
        ea_stats = iqm_ci([[hv(f, normalize)] for f in ea_fronts]) if ea_fronts else None
        curve = []
        for fe in fes:
            scores = [[hv(f, normalize)] for f in drl_fronts[fe]]
            value, low, high = iqm_ci(scores)
            row = [case, instance, view, fe, len(scores), value, low, high]
            s_star = breakeven = ""
            if ea_stats and view == "all objectives":
                grid = np.array(sorted({f for blocks in samplings[fe] for f, _ in blocks}))
                per_seed = np.array([step_curve(blocks, grid, normalize, transform) for blocks in samplings[fe]])
                agg = common.iqm(per_seed, axis=0)
                reached = np.nonzero(agg >= ea_stats[0])[0]
                if len(reached):
                    s_star = int(grid[reached[0]])
                    breakeven = f"{fe / (budget - s_star):.1f}" if s_star < budget else "never"
                else:
                    s_star, breakeven = "not reached", "never"
            row += [ea_name or "", len(ea_fronts)] + (list(ea_stats) if ea_stats else ["", "", ""])
            row += [s_star, breakeven]
            rows.append(row)
            curve.append((fe, value, low, high, [s[0] for s in scores]))
        plots[view] = (curve, ea_stats)
    plot_rq2(case, instance, budget, plots, ea_name, len(ea), out)
    plot_tradeoff(case, instance, budget, at_budget, ea, out)
    return rows


def plot_rq2(case, instance, budget, plots, ea_name, ea_runs, out):
    fig, axes = plt.subplots(1, len(plots), figsize=(5 * len(plots), 3.6), squeeze=False)
    for ax, (view, (curve, ea_stats)) in zip(axes[0], plots.items()):
        x = np.array([c[0] for c in curve]) / 1000
        values = np.array([c[1] for c in curve])
        ax.plot(x, values, marker="o", color=common.COLORS[0], label="DRL checkpoint (IQM over sampling seeds)")
        ax.fill_between(x, [c[2] for c in curve], [c[3] for c in curve], alpha=0.25, color=common.COLORS[0])
        for xi, c in zip(x, curve):
            ax.scatter([xi] * len(c[4]), c[4], s=8, color=common.COLORS[0], alpha=0.5)
        if ea_stats:
            ax.axhline(ea_stats[0], color=common.COLORS[1], label=f"NSGA-II (IQM of {ea_runs} runs)")
            ax.axhspan(ea_stats[1], ea_stats[2], color=common.COLORS[1], alpha=0.2)
            above = np.nonzero(values > ea_stats[0])[0]
            if len(above):
                ax.axvline(x[above[0]], ls="--", color="0.3", lw=1, label=f"first above NSGA-II: {x[above[0]]:.0f}k")
            else:
                ax.text(0.98, 0.02, "never above NSGA-II", transform=ax.transAxes, ha="right", fontsize=8)
        ax.set_title(f"{instance}: {view}", fontsize=9)
        ax.set_xlabel("training FEs of the checkpoint (k)")
        ax.set_ylabel(f"HV at B = {budget // 1000}k sampling FEs")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, f"rq2_{case}.pdf"), bbox_inches="tight")
    plt.close(fig)


def plane_front(points):
    """Rows of ``points`` that are non-dominated in the plotted plane (both objectives for CRA and SP,
    objective and length for SLB), each point once."""
    plane = points[:, :-1] if points.shape[1] >= 3 else points
    plane, first = np.unique(plane, axis=0, return_index=True)
    points = points[first]
    keep = ~np.array([np.any(np.all(plane <= q, axis=1) & np.any(plane < q, axis=1)) for q in plane])
    return points[keep]


def plot_tradeoff(case, instance, budget, at_budget, ea, out):
    """Per checkpoint, the front of the union of its sampling archives at B against that of the NSGA-II runs."""
    (x_label, x_of), (y_label, y_of) = PLOT_AXES[case]
    fes = sorted(at_budget)
    ea_points = [p for p in ea.values() if p.size]
    ea_points = plane_front(np.vstack(ea_points)) if ea_points else None
    cols = min(5, len(fes))
    rows_n = int(np.ceil(len(fes) / cols))
    fig, axes = plt.subplots(rows_n, cols, figsize=(3.2 * cols, 2.9 * rows_n), sharex=True, sharey=True,
                             squeeze=False)
    for ax, fe in zip(axes.flat, fes):
        if ea_points is not None:
            ax.scatter(x_of(ea_points), y_of(ea_points), s=10, marker="x", color="0.5", label="NSGA-II, all runs")
        points = [p for p in at_budget[fe] if p.size]
        if points:
            points = plane_front(np.vstack(points))
            ax.scatter(x_of(points), y_of(points), s=9, color=common.COLORS[0], label="DRL, all sampling seeds")
        ax.set_title(f"checkpoint {fe // 1000}k", fontsize=9)
    for ax in axes.flat[len(fes):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel(x_label, fontsize=8)
    for ax in axes[:, 0]:
        ax.set_ylabel(y_label, fontsize=8)
    axes.flat[0].legend(fontsize=6)
    fig.suptitle(f"{instance}: non-dominated solutions in this plane at B = {budget // 1000}k FEs", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out, f"rq2_{case}_tradeoff.pdf"), bbox_inches="tight")
    plt.close(fig)


def rq2(label, ea_root, ea_include, out):
    rows = []
    for case in RQ2:
        rows += rq2_case(case, label, ea_root, ea_include, out)
    if not rows:
        return
    header = ["case", "instance", "view", "training_fe", "samplings", "hv_iqm", "ci_low", "ci_high",
              "ea_config", "ea_runs", "ea_hv_iqm", "ea_ci_low", "ea_ci_high", "s_star", "breakeven_instances"]
    write_csv(os.path.join(out, "rq2_checkpoints.csv"), header, rows)

    def fmt(v):
        return f"{v:.3f}" if isinstance(v, float) else str(v)

    md_rows = []
    for r in rows:
        drl = f"{r[5]:.3f} [{r[6]:.3f}, {r[7]:.3f}]"
        ea = f"{r[10]:.3f} [{r[11]:.3f}, {r[12]:.3f}]" if r[10] != "" else "-"
        verdict = "-"
        if r[10] != "":
            verdict = "clearly above" if r[6] > r[12] else "above" if r[5] > r[10] else \
                "clearly below" if r[7] < r[11] else "below"
        md_rows.append([r[0], r[2], f"{r[3] // 1000}k", r[4], drl, ea, verdict, fmt(r[13]) or "-", fmt(r[14]) or "-"])
    write_md(
        os.path.join(out, "rq2_checkpoints.md"),
        "RQ2 pilot: HV at the EA budget B on the benchmark instance per checkpoint, IQM [95% bootstrap CI] over "
        "sampling seeds, against NSGA-II at B (IQM [CI] over its runs). S*: sampling FEs at which the DRL IQM "
        "first reaches the NSGA-II IQM (all objectives); break-even: training FEs / (B - S*) instances.",
        ["case", "view", "checkpoint", "samplings", "DRL HV", "NSGA-II HV", "DRL vs NSGA-II", "S*", "break-even"],
        md_rows,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--parts", default="rq1a,rq2", help="rq1a, rq2 or both, comma-separated")
    parser.add_argument("--label", default="ckpt-eval", help="sampling label (ckpt-smoke for SMOKE=1 samplings)")
    parser.add_argument("--ea-root", default=os.path.join(ROOT, "evaluation", "results", "ea"))
    parser.add_argument("--ea-include", default=r"(^|/)NSGAII([_-]|$)",
                        help="regex on <group>/<config> of the EA runs; must match one NSGA-II config")
    parser.add_argument("--out", default=os.path.join(ROOT, "evaluation", "results", "pilots"))
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    parts = args.parts.split(",")
    if "rq1a" in parts:
        rq1a(args.label, args.out)
    if "rq2" in parts:
        rq2(args.label, args.ea_root, args.ea_include, args.out)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
