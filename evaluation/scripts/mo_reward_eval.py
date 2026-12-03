"""Compare the archives of the reward settings of experiments/mo_reward.sh with EA and Q-learning runs.

For one instance it reads, cut at the FE budget:
- per DRL experiment (<prefix>-<case>-<instance>-*), the archive in running-solutions.txt: the last
  block at or below the budget (training overshoots it by up to one rollout);
- per seed, the merged archive of all settings, and of all settings but the server-reward run;
- per EA or Q-learning config, its archive: the non-dominated set over all rows of a run up to the budget
  (<ea-root>/<instance>/<group>/<config>/run_<n>.csv).
Length-0 points (the unchanged input model) and non-finite points (infeasible solutions, stored as Infinity
in EA files) are dropped everywhere.

Writes to --out:
- hv.md / hv.csv: HV per entry (mean, std, median over seeds or runs) in three views: all objectives
  (with length), the trade-off plane (the two objectives, length ignored) and, for CRA, the CRA-Index view
  (-(Cohesion - Coupling), length). Each view is normalized by the ideal and nadir of the combined
  non-dominated set of all entries, reference point 1.1.
- tradeoff_settings.pdf: the trade-off plane, one panel per reward setting, shaded by length, with the
  EA archives overlaid; tradeoff_all.pdf: all settings in one panel.

Example (run from the repository root):
  python evaluation/scripts/mo_reward_eval.py --case cra
  python evaluation/scripts/mo_reward_eval.py --case sp --ea-root <dir> --ea-include qlearning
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
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
INSTANCES = {"cra": "CRA_80", "sp": "sprint-planning-model-5-stakeholders-119-items"}
# Trade-off plane per case: (label, function of the stored minimized points) for x and y.
PLANE = {
    "cra": (("Cohesion (higher is better)", lambda p: -p[:, 0]), ("Coupling (lower is better)", lambda p: p[:, 1])),
    "sp": (
        ("CustomerImportanceDev (lower is better)", lambda p: p[:, 0]),
        ("SprintEffortDev (lower is better)", lambda p: p[:, 1]),
    ),
}


def views(case):
    """Name -> function from stored minimized points to the minimized points of that view."""
    out = {"all objectives": lambda p: p, "trade-off plane": lambda p: p[:, :2]}
    if case == "cra":
        out["CRA-Index view"] = lambda p: np.column_stack([p[:, 0] + p[:, 1], p[:, 2]])
    return out


def nondominated(points):
    """The non-dominated rows (minimization), duplicates kept once."""
    if len(points) == 0:
        return points
    points = np.unique(points, axis=0)
    keep = np.ones(len(points), dtype=bool)
    for i, p in enumerate(points):
        if keep[i]:
            dominated = np.all(points >= p, axis=1) & np.any(points > p, axis=1)
            keep &= ~dominated
    return points[keep]


def budget_of(case, instance):
    with open(os.path.join(ROOT, "experiments", "ea", "instances.csv")) as f:
        for row in csv.DictReader(f):
            if row["case"] == case and os.path.basename(row["instance"]) == f"{instance}.xmi":
                return int(row["evaluations"])
    raise SystemExit(f"No budget for {instance} in experiments/ea/instances.csv; pass --budget")


def drl_archive(run_dir, budget):
    """The archive of a DRL run at the budget, without length-0 points."""
    path = os.path.join(run_dir, "running-solutions.txt")
    if not os.path.exists(path):
        return None
    blocks = [(fe, pts) for fe, pts in common.read_solutions(path) if len(pts) and fe <= budget]
    if not blocks:
        return None
    points = blocks[-1][1]
    points = points[np.all(np.isfinite(points), axis=1)]
    return points[points[:, -1] > 0]


def drl_entries(nn_root, case, instance, prefix, budget, include=""):
    """{setting: {seed: archive}} of the DRL experiments of this instance (settings matching ``include``)."""
    stem = f"{prefix}-{case}-{instance}-"
    entries = {}
    for experiment in sorted(glob.glob(os.path.join(nn_root, case, stem + "*"))):
        setting = os.path.basename(experiment)[len(stem):]
        if include and not re.search(include, setting):
            continue
        by_seed = {}
        for run_dir in sorted(glob.glob(os.path.join(experiment, "*-*"))):
            seed = os.path.basename(run_dir).split("-")[0]
            points = drl_archive(run_dir, budget)
            if points is None:
                print(f"Warning: no archive at or below {budget} FEs in {run_dir}")
                continue
            if seed in by_seed:
                print(f"Warning: seed {seed} of {setting} has several runs; using the latest, {run_dir}")
            by_seed[seed] = points
        if by_seed:
            entries[setting] = by_seed
    return entries


def ea_archive(path, budget):
    rows = []
    with open(path) as f:
        header = None
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            if header is None:
                header = line.strip().split(",")
                continue
            rows.append([float(v) for v in line.strip().split(",")])
    data = np.asarray(rows)
    data = data[data[:, 1] <= budget]
    points = data[:, 3:]
    # Infeasible solutions are stored as Infinity; like length-0 points they are no solutions.
    points = points[np.all(np.isfinite(points), axis=1)]
    return nondominated(points[points[:, -1] > 0])


def ea_entries(ea_root, instance, include, budget):
    """{group/config: {run: archive}} below <ea_root>/<instance>."""
    entries = {}
    for path in sorted(glob.glob(os.path.join(ea_root, instance, "*", "*", "run_*.csv"))):
        config = os.path.relpath(os.path.dirname(path), os.path.join(ea_root, instance))
        if include and not re.search(include, config):
            continue
        run = os.path.splitext(os.path.basename(path))[0]
        entries.setdefault(config, {})[run] = ea_archive(path, budget)
    return entries


def merged(drl, exclude=()):
    """Per seed, the union of the archives of all settings (seeds that have all of them)."""
    settings = [s for s in drl if s not in exclude]
    seeds = set.intersection(*(set(drl[s]) for s in settings)) if settings else set()
    return {seed: np.vstack([drl[s][seed] for s in settings]) for seed in sorted(seeds)}


def hv_table(entries, case):
    """Rows of (entry, kind, runs, view, mean, std, median)."""
    rows = []
    for view, transform in views(case).items():
        fronts = {
            name: {run: nondominated(transform(points)) for run, points in runs.items()}
            for name, (kind, runs) in entries.items()
        }
        combined = nondominated(np.vstack([p for runs in fronts.values() for p in runs.values() if len(p)]))
        ideal, nadir = combined.min(axis=0), combined.max(axis=0)
        span = np.where(nadir > ideal, nadir - ideal, 1.0)
        for name, (kind, _) in entries.items():
            values = [
                common.hypervolume((p - ideal) / span) if len(p) else 0.0 for p in fronts[name].values()
            ]
            rows.append((name, kind, len(values), view, np.mean(values), np.std(values), np.median(values)))
    return rows


def write_tables(rows, out, budget):
    with open(os.path.join(out, "hv.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["entry", "kind", "runs", "view", "hv_mean", "hv_std", "hv_median"])
        writer.writerows(rows)
    view_names = list(dict.fromkeys(r[3] for r in rows))
    entries = list(dict.fromkeys((r[0], r[1], r[2]) for r in rows))
    lookup = {(r[0], r[3]): r for r in rows}
    lines = [
        f"HV at {budget} FEs, mean ± std (median) over seeds or runs; normalized per view by the ideal "
        "and nadir of the combined non-dominated set, reference point 1.1.",
        "",
        "| entry | kind | runs | " + " | ".join(view_names) + " |",
        "|---|---|---|" + "---|" * len(view_names),
    ]
    for name, kind, runs in entries:
        cells = [f"{lookup[(name, v)][4]:.3f} ± {lookup[(name, v)][5]:.3f} ({lookup[(name, v)][6]:.3f})" for v in view_names]
        lines.append(f"| {name} | {kind} | {runs} | " + " | ".join(cells) + " |")
    text = "\n".join(lines) + "\n"
    with open(os.path.join(out, "hv.md"), "w") as f:
        f.write(text)
    print(text)


def plot_tradeoff(drl, ea, case, out):
    (x_label, x_of), (y_label, y_of) = PLANE[case]
    ea_points = [p for runs in ea.values() for p in runs.values() if len(p)]
    ea_points = np.vstack(ea_points) if ea_points else np.empty((0, 3))
    settings = list(drl)
    all_points = [p for runs in drl.values() for p in runs.values()]
    lengths = np.concatenate([p[:, -1] for p in all_points])
    norm = plt.Normalize(lengths.min(), lengths.max())

    cols = min(3, len(settings))
    rows_n = int(np.ceil(len(settings) / cols))
    fig, axes = plt.subplots(rows_n, cols, figsize=(4.2 * cols, 3.6 * rows_n), sharex=True, sharey=True, squeeze=False)
    for ax, setting in zip(axes.flat, settings):
        if len(ea_points):
            ax.scatter(x_of(ea_points), y_of(ea_points), s=8, marker="x", color="0.6", label="EA archives", zorder=1)
        points = np.vstack(list(drl[setting].values()))
        sc = ax.scatter(x_of(points), y_of(points), c=points[:, -1], cmap="viridis", norm=norm, s=10, zorder=2)
        ax.set_title(setting, fontsize=9)
    for ax in axes.flat[len(settings):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel(x_label)
    for ax in axes[:, 0]:
        ax.set_ylabel(y_label)
    fig.colorbar(sc, ax=axes, label="SolutionLength", shrink=0.8)
    if len(ea_points):
        axes.flat[0].legend(loc="best", fontsize=7)
    fig.savefig(os.path.join(out, "tradeoff_settings.pdf"), bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 5))
    if len(ea_points):
        ax.scatter(x_of(ea_points), y_of(ea_points), s=8, marker="x", color="0.6", label="EA archives")
    for i, setting in enumerate(settings):
        points = np.vstack(list(drl[setting].values()))
        ax.scatter(x_of(points), y_of(points), s=9, color=common.COLORS[i % len(common.COLORS)], label=setting, alpha=0.8)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.legend(fontsize=7, markerscale=2)
    fig.savefig(os.path.join(out, "tradeoff_all.pdf"), bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--case", required=True, choices=sorted(INSTANCES))
    parser.add_argument("--instance", help="default: CRA_80 or the 5-stakeholder 119-item SP model")
    parser.add_argument("--prefix", default="mo",
                        help="experiment name prefix (default mo); several, comma-separated, name the "
                             "settings <prefix>/<setting>")
    parser.add_argument("--include", default="", help="regex on the DRL settings, e.g. '^(server|sum-)'")
    parser.add_argument("--budget", type=int, help="FE budget (default: experiments/ea/instances.csv)")
    parser.add_argument("--nn-root", default=os.path.join(ROOT, "server-executables", "output", "nn_logs"))
    parser.add_argument("--ea-root", default=os.path.join(ROOT, "evaluation", "results", "ea"))
    parser.add_argument("--ea-include", default="", help="regex on <group>/<config> of the EA runs to compare")
    parser.add_argument("--out", help="default: evaluation/results/mo-reward/<prefix>-<case>-<instance>")
    args = parser.parse_args()

    instance = args.instance or INSTANCES[args.case]
    budget = args.budget or budget_of(args.case, instance)
    prefixes = args.prefix.split(",")
    out = args.out or os.path.join(
        ROOT, "evaluation", "results", "mo-reward", f"{'+'.join(prefixes)}-{args.case}-{instance}")
    os.makedirs(out, exist_ok=True)

    drl = {}
    for prefix in prefixes:
        found = drl_entries(args.nn_root, args.case, instance, prefix, budget, args.include)
        drl.update({(f"{prefix}/{name}" if len(prefixes) > 1 else name): runs for name, runs in found.items()})
    if not drl:
        raise SystemExit(f"No runs of {args.prefix}-{args.case}-{instance}-* in {args.nn_root}/{args.case}")
    ea = ea_entries(args.ea_root, instance, args.ea_include, budget)
    if not ea:
        print(f"Note: no EA runs under {os.path.join(args.ea_root, instance)}; comparing DRL settings only")

    entries = {name: ("drl", runs) for name, runs in drl.items()}
    # Merging only makes sense for the settings of one experiment batch, not across prefixes.
    if len(drl) > 1 and len(prefixes) == 1:
        entries["merged: all settings"] = ("merged", merged(drl))
        if "server" in drl and len(drl) > 2:
            entries["merged: without server reward"] = ("merged", merged(drl, exclude=("server",)))
    entries.update({name: ("ea", runs) for name, runs in ea.items()})

    write_tables(hv_table(entries, args.case), out, budget)
    plot_tradeoff(drl, ea, args.case, out)
    print(f"Wrote {out}/hv.md, hv.csv, tradeoff_settings.pdf, tradeoff_all.pdf")


if __name__ == "__main__":
    main()
