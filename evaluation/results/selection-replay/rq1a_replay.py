"""Replay the decided selection rule on completed rq1a runs (saved stochastic validation archives).

Rule (decided): score(phase) = mean over validation instances of HV of the phase's archive, objectives
normalized per instance by ideal/nadir of the non-dominated union of all phases so far, reference 1.1,
divided by 1.1^m; recomputed at every phase. New best if > best earlier + max(1e-3, 1e-3*|best|).
Stop when the best phase is >= 5 phases old and FE >= 100k. Views: 'all' (all stored columns, incl.
length) and 'plane' (first two columns). Old pick: best checkpoint by validation return.
Comparison of picks under a common normalization (final union of all phases of the run, per instance):
HV all, HV plane, best primary objective (CRA-Index max; SP sum min), mean over instances.
"""
import os, sys, json
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, "/home/win-se-mlcuda01/Desktop/reclone/drl-mdo/evaluation/scripts")
import analysis_common as common
from pymoo.indicators.hv import HV

R = 1.1

def nd(p):
    if len(p) == 0:
        return p
    p = np.unique(p, axis=0)
    keep = np.ones(len(p), bool)
    for i in range(len(p)):
        if keep[i]:
            dom = np.all(p[i] <= p, axis=1) & np.any(p[i] < p, axis=1)
            keep &= ~dom
    return p[keep]

def hv(points, low, high):
    if points.size == 0:
        return 0.0
    span = np.where(high - low > 0, high - low, 1.0)
    q = (points - low) / span
    q = q[np.all(q < R, axis=1)]
    if len(q) == 0:
        return 0.0
    return float(HV(ref_point=np.full(q.shape[1], R))(q)) / R ** q.shape[1]

CASE = {"case": None}
def view(points, v):
    if v == "primary":
        return common.primary_points(CASE["case"], points) if points.size else points[:, :2]
    return points if v == "all" else points[:, :2]

def online(phases, keys, v):
    """Simulate the rule; returns (pick index, stop index or None, picks per phase)."""
    models = list(phases)
    nd_pts = {m: [nd(view(phases[m][k], v)) for k in keys] for m in models}
    union = {m: np.empty((0, nd_pts[m][0].shape[1] if nd_pts[m][0].size else (3 if v == "all" else 2))) for m in models}
    best = None
    stop = None
    for t, k in enumerate(keys):
        for m in models:
            if nd_pts[m][t].size:
                union[m] = nd(np.vstack([union[m], nd_pts[m][t]]) if union[m].size else nd_pts[m][t])
        bounds = {m: (union[m].min(axis=0), union[m].max(axis=0)) for m in models}
        scores = [np.mean([hv(nd_pts[m][s], *bounds[m]) for m in models]) for s in range(t + 1)]
        # best under current normalization with the margin rule, scanning phases in order
        b = 0
        for s in range(1, t + 1):
            if scores[s] > scores[b] + max(1e-3, 1e-3 * abs(scores[b])):
                b = s
        best = b
        if t - best >= 5 and k[1] >= 100_000:
            stop = t
            break
    return best, stop

def compare(phases, keys, idx, case):
    """Quality of the archive of phase idx under the final union normalization (both views)."""
    out = {"hv_all": [], "hv_plane": [], "best_primary": []}
    for m, by in phases.items():
        pts = [by[k] for k in keys if by[k].size]
        allu = nd(np.vstack(pts))
        planeu = nd(np.vstack(pts)[:, :2])
        a = by[keys[idx]]
        out["hv_all"].append(hv(nd(a), allu.min(0), allu.max(0)) if a.size else 0.0)
        out["hv_plane"].append(hv(nd(a[:, :2]), planeu.min(0), planeu.max(0)) if a.size else 0.0)
        out["best_primary"].append(common.best_primary(case, a) if a.size else np.nan)
    return {k: float(np.nanmean(v)) for k, v in out.items()}

def one(run_path):
    run = [r for r in common.find_runs([os.path.dirname(run_path)]) if r.path == run_path][0]
    phases = common.validation_phases(run)
    keys = sorted(next(iter(phases.values())).keys())
    old_fe = common.best_checkpoint_fe(run)
    old = [k[1] for k in keys].index(old_fe)
    CASE["case"] = run.case
    res = {"run": run_path, "case": run.case, "n_phases": len(keys), "fes": [k[1] for k in keys], "old": old}
    for v in ("all", "plane", "primary"):
        b, s = online(phases, keys, v)
        res[f"new_{v}"] = b
        res[f"stop_{v}"] = s
    # warm-up variant: only phases with FE >= 100k eligible (final normalization, all view)
    picks = {"old": old, "new_all": res["new_all"], "new_plane": res["new_plane"], "new_primary": res["new_primary"]}
    res["quality"] = {name: compare(phases, keys, i, run.case) for name, i in picks.items()}
    return res

if __name__ == "__main__":
    exps = sys.argv[1:]
    paths = [r.path for e in exps for r in common.find_runs([e])]
    with Pool(10) as pool:
        results = pool.map(one, paths)
    out = "/tmp/claude-1000/-home-win-se-mlcuda01-Desktop-reclone-drl-mdo/b0890425-b473-4ea6-82e4-8deb2187678d/scratchpad/rq1a_replay2.json"
    json.dump(results, open(out, "w"), indent=1)
    print("wrote", out, len(results))
