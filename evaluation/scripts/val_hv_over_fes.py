#!/usr/bin/env python3
"""Validation HV over training FEs: one line per configuration, IQM (or mean) over its runs with a CI band.

Pass the experiment folders of the configurations to compare (one domain), for example
    python val_hv_over_fes.py --runs ../../GNN-MT/models/rl/sp/rq1a-sp-n20-p5-{sage,gatv2}-rnn \\
        --out ../results/rq1a/sp

HV per validation phase, from the stored solutions (eval_solutions/<variant>, saved with
--eval-save-solutions; only the stochastic variant is saved during training). Each phase's HV is that
of the current policy's solutions alone, not of all solutions found so far.

Objectives (--objectives):
  primary  Default. (primary objective, solution length), with the primary objective the scalar the
           environment optimizes: -CRA-Index for CRA, the sum of the first two columns for SP. SLB
           already stores (primary, length).
  stored   All stored columns as separate objectives (CRA: -Cohesion, Coupling, length).

  1. Bounds per validation model: ideal and nadir of the union of the solutions of all passed runs
     (--bounds best: only each run's best-checkpoint phase, as in the RQ1a spec; all: every phase).
  2. Objectives normalized to [0, 1] with these bounds, reference point 1.1 in every objective. HV of
     the solutions, divided by 1.1^m, so 1 is the whole box. Solutions outside the box add nothing.
  3. Run score at a phase: mean HV over the validation models.

The curves are built as in val_reward_over_fes.py (--curve, --after-stop, --aggregate); an x marks
where each run stopped.
"""

import numpy as np

import analysis_common as common


def phase_scores(runs, variant, bounds_from, objectives):
    """{run: (phase updates, phase FEs, mean normalized HV over models)}."""
    phases = {run: common.validation_phases(run, variant) for run in runs}
    if objectives == "primary":
        phases = {run: {model: {phase: common.primary_points(run.case, points) for phase, points in by_phase.items()}
                        for model, by_phase in by_model.items()} for run, by_model in phases.items()}
    bounds = common.Bounds()
    for run, by_model in phases.items():
        best_fe = common.best_checkpoint_fe(run) if bounds_from == "best" else None
        for model, by_phase in by_model.items():
            for (_, fe), points in by_phase.items():
                if best_fe is None or fe == best_fe:
                    bounds.add(model, points)
    scores = {}
    for run, by_model in phases.items():
        phase_keys = sorted({phase for by_phase in by_model.values() for phase in by_phase})
        fes = [fe for _, fe in phase_keys]
        per_model = []
        for model, by_phase in by_model.items():
            at_fe = {fe: points for (_, fe), points in by_phase.items()}
            if sorted(at_fe) != fes:
                raise SystemExit(f"{run.path}: model {model} misses validation phases")
            per_model.append([
                bounds.hv(model, at_fe[fe]) / common.REFERENCE_POINT ** at_fe[fe].shape[1]
                if at_fe[fe].size else 0.0 for fe in fes])
        scores[run] = (np.array([u for u, _ in phase_keys]), np.array(fes), np.mean(per_model, axis=0))
    return scores


def main():
    parser = common.parser_with_runs(__doc__)
    parser.add_argument("--bounds", choices=["best", "all"], default="best",
                        help="Phases whose solutions set the normalization bounds (default: best checkpoint)")
    parser.add_argument("--objectives", choices=["primary", "stored"], default="primary",
                        help="primary: (primary objective, length) (default); stored: all stored columns")
    common.add_curve_arguments(parser)
    options = parser.parse_args()

    runs = common.find_runs(options.runs)
    points = phase_scores(runs, options.variant, options.bounds, options.objectives)
    curves, stops, fe_axis = common.curves_over_training(runs, points, options)
    name = ("val_hv" + ("_stored" if options.objectives == "stored" else "")
            + ("_allbounds" if options.bounds == "all" else ""))
    common.write_curves(curves, stops, fe_axis, runs, options, name, f"validation HV ({options.variant})",
                        "Normalized hypervolume (validation)")


if __name__ == "__main__":
    main()
