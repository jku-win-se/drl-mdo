#!/usr/bin/env python3
"""Results table: one row per configuration, aggregated over its runs (one domain).

Pass the experiment folders of the configurations to compare, for example
    python results_table.py --runs ../../GNN-MT/models/rl/sp/rq1a-sp-n20-p5-{sage,gatv2,transformer}-rnn \\
        --out ../results/rq1a/sp

Rows are ranked by the IQM (or mean) point estimate of the validation HV at the best checkpoint; the
first row is the selected configuration.

Per run, then IQM (or mean, --aggregate) over runs with the 95% percentile bootstrap CI:
  val_reward      eval_return_<variant> (mean raw return over all validation episodes) at the run's
                  best checkpoint, the policy it hands on.
  val_hv          Validation HV at the run's best checkpoint, computed as in val_hv_over_fes.py
                  (--objectives, bounds per validation model from the best-checkpoint solutions of the
                  passed runs). The per-run CSV also holds val_hv_max, the highest over all phases.
  test_hv         HV of the best policy's final test solutions (final_eval/test, or test-greedy with
                  --test-variant greedy): bounds per test model from all test solutions of the passed
                  runs, reference point 1.1, divided by 1.1^m, mean over test models.
Test against the first row, on test_hv over runs:
  a12_test_hv     Vargha-Delaney A12: probability that a run of the selected configuration beats a run
                  of this one; 0.5 = no difference. The values CSV adds the magnitude (negligible <
                  0.56 <= small < 0.64 <= medium < 0.71 <= large, symmetric below 0.5).
  p_test_hv       Two-sided Mann-Whitney U p-value (exact; asymptotic if there are ties), Holm-adjusted
                  over the comparisons of the table.
Over runs:
  runtime_100k    Mean wall time of training including validation (runtimes.json, without the final
                  test evaluation) per 100k training FEs, in minutes; min and max as well.
  fes_best        FE of the best checkpoint, min-max.
"""

import json
import os

import numpy as np
import pandas as pd

from scipy import stats

import analysis_common as common
from val_hv_over_fes import phase_scores
from val_reward_over_fes import phase_values


def val_reward(run, variant):
    _, fes, values = phase_values(run, "eval_return", variant)
    return float(values[list(fes).index(common.best_checkpoint_fe(run))])


def test_hv(runs, label, objectives):
    """{run: mean normalized HV over test models}."""
    fronts = {}
    for run in runs:
        curves = common.final_curves(run, label)
        if not curves:
            raise SystemExit(f"{run.path} has no final_eval/{label}")
        fronts[run] = {model: blocks[-1][1] if blocks else np.empty((0, 0)) for model, blocks in curves.items()}
        if objectives == "primary":
            fronts[run] = {m: common.primary_points(run.case, p) for m, p in fronts[run].items()}
    bounds = common.Bounds()
    for by_model in fronts.values():
        for model, points in by_model.items():
            bounds.add(model, points)
    models = set.intersection(*(set(by_model) for by_model in fronts.values()))
    return {run: float(np.mean([bounds.hv(m, p) / common.REFERENCE_POINT ** p.shape[1] if p.size else 0.0
                                for m, p in by_model.items() if m in models]))
            for run, by_model in fronts.items()}


def runtime_per_100k(run):
    with open(os.path.join(run.path, "runtimes.json")) as f:
        times = json.load(f)
    return (times["training_seconds"] + times["validation_seconds"]) / 60 / times["fes"] * 1e5


def mann_whitney_p(a, b):
    """Two-sided Mann-Whitney U p-value; exact unless the pooled values have ties."""
    pooled = np.concatenate([a, b])
    method = "exact" if len(np.unique(pooled)) == len(pooled) else "asymptotic"
    return float(stats.mannwhitneyu(a, b, alternative="two-sided", method=method).pvalue)


def magnitude(a12):
    distance = abs(a12 - 0.5)
    return "negligible" if distance < 0.06 else "small" if distance < 0.14 else "medium" if distance < 0.21 else "large"


def main():
    parser = common.parser_with_runs(__doc__)
    parser.add_argument("--variant", default="stochastic", help="Validation variant")
    parser.add_argument("--test-variant", choices=["sampled", "greedy"], default="sampled",
                        help="Test solutions: sampled (final_eval/test, default) or greedy (test-greedy)")
    parser.add_argument("--objectives", choices=["primary", "stored"], default="primary",
                        help="HV objectives, as in val_hv_over_fes.py (default: primary)")
    parser.add_argument("--aggregate", choices=sorted(common.AGGREGATES), default="iqm")
    parser.add_argument("--resamples", type=int, default=10000, help="Bootstrap resamples")
    parser.add_argument("--seed", type=int, default=0, help="Seed of the bootstrap")
    options = parser.parse_args()

    runs = common.find_runs(options.runs)
    label = "test" if options.test_variant == "sampled" else "test-greedy"
    val_hv = phase_scores(runs, options.variant, "best", options.objectives)
    hv = test_hv(runs, label, options.objectives)
    per_run = pd.DataFrame([{
        "setting": run.setting, "seed": run.seed,
        "val_reward": val_reward(run, options.variant),
        "val_hv": float(val_hv[run][2][list(val_hv[run][1]).index(common.best_checkpoint_fe(run))]),
        "val_hv_max": float(np.max(val_hv[run][2])),
        "test_hv": hv[run], "fes_best": common.best_checkpoint_fe(run), "runtime_100k": runtime_per_100k(run),
    } for run in runs])

    labels = common.short_labels(list(dict.fromkeys(per_run["setting"])))
    rows = []
    for setting, group in per_run.groupby("setting", sort=False):
        indices = common.bootstrap_indices(len(group), 1, options.resamples, options.seed)
        row = {"configuration": labels[setting], "setting": setting, "runs": len(group)}
        for column in ("val_reward", "val_hv", "test_hv"):
            value, low, high = common.stratified_ci(group[[column]].to_numpy(), indices, options.aggregate)
            row.update({column: value, f"{column}_ci_low": low, f"{column}_ci_high": high})
        row.update({"runtime_100k_mean": group["runtime_100k"].mean(), "runtime_100k_min": group["runtime_100k"].min(),
                    "runtime_100k_max": group["runtime_100k"].max(),
                    "fes_best_min": group["fes_best"].min(), "fes_best_max": group["fes_best"].max()})
        rows.append(row)
    table = pd.DataFrame(rows).sort_values("val_hv", ascending=False, ignore_index=True)
    best = per_run.loc[per_run["setting"] == table.loc[0, "setting"], "test_hv"].to_numpy()
    others = [per_run.loc[per_run["setting"] == s, "test_hv"].to_numpy() for s in table["setting"][1:]]
    a12 = [common.a12(best, other) for other in others]
    p = common.holm([mann_whitney_p(best, other) for other in others]) if others else []
    table["a12_test_hv"] = [np.nan] + a12
    table["a12_test_hv_magnitude"] = ["selected"] + [magnitude(a) for a in a12]
    table["p_test_hv"] = [np.nan] + list(p)
    table = table.drop(columns="setting")

    suffix = f"{options.variant}_{label}_{options.aggregate}" + ("_stored" if options.objectives == "stored" else "")
    os.makedirs(options.out, exist_ok=True)
    per_run.to_csv(os.path.join(options.out, f"results_per_run_{suffix}.csv"), index=False)
    table.to_csv(os.path.join(options.out, f"results_table_{suffix}_values.csv"), index=False)
    name = "IQM" if options.aggregate == "iqm" else "Mean"
    ci = lambda r, c, d: f"{getattr(r, c):.{d}f} [{getattr(r, c + '_ci_low'):.{d}f}, {getattr(r, c + '_ci_high'):.{d}f}]"
    effect = lambda r: "--" if pd.isna(r.a12_test_hv) else f"{r.a12_test_hv:.2f} (p = {r.p_test_hv:.2f})"
    readable = pd.DataFrame([{
        "Configuration": r.configuration,
        f"Val. reward {name}": ci(r, "val_reward", 2),
        f"Val. HV {name}": ci(r, "val_hv", 3),
        f"Test HV {name}": ci(r, "test_hv", 3),
        "A12 test HV": effect(r),
        "Min per 100k FEs": f"{r.runtime_100k_mean:.1f} ({r.runtime_100k_min:.1f}-{r.runtime_100k_max:.1f})",
    } for r in table.itertuples()])
    common.write_table(readable, options.out, f"results_table_{suffix}")
    print(readable.to_string(index=False))
    print(f"Written to {options.out}/results_table_{suffix}.csv/.tex, _values.csv and results_per_run_{suffix}.csv")


if __name__ == "__main__":
    main()
