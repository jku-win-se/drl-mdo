"""Reward scaling per model, for training on models of very different return scales."""

import math

import numpy as np

from drl.utils.running_mean_std import RunningMeanStd

REWARD_NORM_EPS = 1e-8


def scale_reward(
    normalizer, discounted_return, raw_reward, reward_clip, update_stats, scale_from=None
):
    """Divide a reward by the instance return scale, in SB3 VecNormalize order.

    The running variance is updated with the discounted return first. The raw
    reward is then divided by sqrt(variance + eps) and clipped. It is not
    mean-centered. ``scale_from`` takes the variance from another normalizer,
    while ``normalizer`` still updates.
    """
    if update_stats:
        normalizer.update(np.array([discounted_return], dtype=np.float64))
    source = normalizer if scale_from is None else scale_from
    variance = float(np.asarray(source.var, dtype=np.float64).reshape(-1)[0])
    scaled = float(raw_reward) / math.sqrt(variance + REWARD_NORM_EPS)
    if scaled > reward_clip:
        return float(reward_clip)
    if scaled < -reward_clip:
        return float(-reward_clip)
    return scaled


class FeasibilityLog:
    """Share of feasible steps and of episodes ending feasible, from the constraint in the server infos.

    Only reads infos; cases without a constraint report nothing.
    """

    def __init__(self, num_envs):
        self.seen = False
        self.feasible = np.ones(num_envs, dtype=bool)
        self.next_feasible = [None] * num_envs
        self.steps = np.zeros(num_envs, dtype=np.int64)
        self.feasible_steps = np.zeros(num_envs, dtype=np.int64)
        self.episodes = []

    @staticmethod
    def _is_feasible(value):
        return value is not None and float(value) == 0.0

    def start(self, infos):
        for env_i, info in enumerate(infos):
            if info and "constraint" in info:
                self.seen = True
                self.feasible[env_i] = self._is_feasible(info["constraint"])

    def step(self, env_i, info):
        """A step of env_i; an info without a constraint leaves the model, and its feasibility, as it was."""
        if info and "constraint" in info:
            self.seen = True
            self.feasible[env_i] = self._is_feasible(info["constraint"])
        if info and "next_constraint" in info:
            self.next_feasible[env_i] = self._is_feasible(info["next_constraint"])
        self.steps[env_i] += 1
        self.feasible_steps[env_i] += int(self.feasible[env_i])

    def end(self, env_i):
        if self.seen:
            self.episodes.append((self.feasible_steps[env_i] / max(self.steps[env_i], 1), bool(self.feasible[env_i])))
        if self.next_feasible[env_i] is not None:
            self.feasible[env_i] = self.next_feasible[env_i]
            self.next_feasible[env_i] = None
        self.steps[env_i] = 0
        self.feasible_steps[env_i] = 0

    def take_stats(self):
        stats = {}
        if self.episodes:
            shares, ends = zip(*self.episodes)
            stats["feasible_step_share"] = float(np.mean(shares))
            stats["feasible_final_share"] = float(np.mean(ends))
        self.episodes = []
        return stats


class RewardNormalizer:
    """One return scale per model, and a pooled one until a model finished its first episode.

    The discounted return is tracked per env, like OpenAI Baselines, and must be reset with
    ``reset_return`` when an env's episode ends. With ``enabled`` off, rewards pass through.
    """

    def __init__(self, num_envs, num_models, gamma, reward_clip, freeze_after=-1, enabled=True):
        self.enabled = enabled
        self.gamma = gamma
        self.reward_clip = reward_clip
        self.freeze_after = freeze_after
        self.returns = np.zeros(num_envs)
        self.normalizers = [RunningMeanStd() for _ in range(num_models)]
        # The unit prior keeps this scale near 1 at the very start, where a tiny count would
        # inflate rewards.
        self.pooled = RunningMeanStd(epsilon=1.0)
        self.warmed_up = np.zeros(num_models, dtype=bool)
        self.updates = np.zeros(num_models, dtype=np.int64)
        self._scaled = 0
        self._clipped = 0
        self.feasibility = FeasibilityLog(num_envs)

    def normalize(self, env_i, model, raw_rew, info=None):
        """Scale the reward an env just got for a step on ``model``."""
        self.feasibility.step(env_i, info)
        if not self.enabled:
            return float(raw_rew)
        self.returns[env_i] = self.returns[env_i] * self.gamma + float(raw_rew)
        update_stats = self.freeze_after < 0 or self.updates[model] < self.freeze_after
        if update_stats:
            self.pooled.update(np.array([self.returns[env_i]], dtype=np.float64))
        scaled = scale_reward(
            self.normalizers[model],
            self.returns[env_i],
            raw_rew,
            self.reward_clip,
            update_stats,
            scale_from=None if self.warmed_up[model] else self.pooled,
        )
        if update_stats:
            self.updates[model] += 1
        self._scaled += 1
        self._clipped += int(abs(scaled) >= self.reward_clip)
        return scaled

    def end_of_episode(self, model):
        """From now on, ``model`` uses its own scale."""
        self.warmed_up[model] = True

    def reset_return(self, env_i):
        self.returns[env_i] = 0.0
        self.feasibility.end(env_i)

    # The hooks below let the rollout treat this class and ObjectiveReward alike.

    def on_reset(self, infos):
        """The envs were reset; the server reward needs no state, the feasibility log does."""
        self.feasibility.start(infos)

    def observe(self, env_i, info, raw_rew):
        """A step whose transition is not stored; the server reward needs no state for it."""
        self.feasibility.step(env_i, info)

    def stats_reward(self, env_i, raw_rew):
        """The reward that episode statistics count: the server reward."""
        return float(raw_rew)

    def take_stats(self):
        """Stats since the last call."""
        stats = {
            "models_on_pooled_scale": int((~self.warmed_up).sum()),
            "clipped_reward_share": self._clipped / max(self._scaled, 1),
            **self.feasibility.take_stats(),
        }
        self._scaled = 0
        self._clipped = 0
        return stats


def size_bin_edges(sizes, num_bins):
    """Edges of ``num_bins`` bins from the smallest to the largest size, each spanning the same size ratio."""
    return np.geomspace(min(sizes), max(sizes), num_bins + 1)


def size_bin(sizes, edges):
    """The bin index of each size; sizes outside the edges belong to the first or last bin."""
    return np.searchsorted(edges[1:-1], sizes, side="right")


SOLUTION_LENGTH = "solutionlength"
CONSTRAINT = "constraint"


def canonical_objective_name(name):
    """Objective names compare without spaces and case, so "Standard Deviation" is StandardDeviation."""
    return str(name).replace(" ", "").lower()


def resolve_reward_setting(objectives, weights, available):
    """Indices of the named objectives in the server's objective vector, and weights summing to 1.

    No weights means equal weights. Raises on SolutionLength, unknown or duplicate names, a weight
    count that does not match, negative weights or weights that are all zero.
    """
    objectives = list(objectives)
    if not objectives:
        raise ValueError("A reward setting needs at least one objective")
    lookup = {canonical_objective_name(name): i for i, name in enumerate(available)}
    seen = set()
    indices = []
    for name in objectives:
        key = canonical_objective_name(name)
        if key == SOLUTION_LENGTH:
            raise ValueError("SolutionLength cannot be a reward objective; the archive covers length")
        if key in seen:
            raise ValueError(f"Objective {name!r} is named twice")
        if key not in lookup:
            raise ValueError(f"Unknown objective {name!r}; the case has {list(available)}")
        seen.add(key)
        indices.append(lookup[key])
    w = np.ones(len(indices)) if not weights else np.asarray([float(x) for x in weights], dtype=np.float64)
    if len(w) != len(indices):
        raise ValueError(f"{len(w)} weights for {len(indices)} objectives")
    if np.any(w < 0) or not np.any(w > 0):
        raise ValueError(f"Weights must be non-negative and not all zero, got {[float(x) for x in w]}")
    return indices, w / w.sum()


class ObjectiveReward:
    """The reward of a reward setting: per-objective improvements, each scaled, then scalarized.

    The server sends the objective vector of every reset and every successful step (minimized, so an
    improvement ``prev - cur`` is positive). Each named objective's improvement is divided by the running
    std of its discounted return, kept per model, with the pooled warm-up and ``freeze_after`` of
    RewardNormalizer, so the scales do not depend on the weights. ``sum`` adds the weighted scaled
    improvements. ``tcheby`` rewards the increase of min_k G_k / w_k, where G_k is the scaled episode
    improvement of objective k (reference: the episode's start state), plus ``tcheby_rho`` times the
    weighted sum. With a constraint, its improvement (the decrease of the violation) is one more scaled
    component, added with ``constraint_weight`` outside the weights. Nothing is gated on feasibility,
    as in the server's potential reward, and a missing (NaN) value counts as 0. ``pooled_scale`` keeps
    one scale per component for all models instead, for datasets whose models share their scales.
    ``size_bins`` > 0 keeps one scale per component and size bin, for datasets with too few episodes per
    model: the models of a bin share their statistics, warm-up and ``freeze_after`` count. The bins
    follow from ``model_sizes``, the size of each input model.
    """

    def __init__(
        self, num_envs, num_models, gamma, reward_clip, objective_names, reward_objectives,
        reward_weights=(), freeze_after=-1, scalarization="sum", tcheby_rho=0.05,
        constraint_weight=1.0, has_constraint=False, model_names=None, pooled_scale=False,
        size_bins=0, model_sizes=None,
    ):
        if scalarization not in ("sum", "tcheby"):
            raise ValueError(f"Unsupported reward_scalarization {scalarization!r}; use sum or tcheby")
        self.objective_names = [str(name) for name in objective_names]
        self.indices, self.weights = resolve_reward_setting(
            reward_objectives, reward_weights, self.objective_names
        )
        self.gamma = gamma
        self.reward_clip = reward_clip
        self.freeze_after = freeze_after
        self.scalarization = scalarization
        self.tcheby_rho = float(tcheby_rho)
        self.constraint_weight = float(constraint_weight)
        self.has_constraint = bool(has_constraint)
        self.pooled_scale = bool(pooled_scale)
        self.model_names = list(model_names) if model_names else [str(m) for m in range(num_models)]
        self.num_objectives = len(self.indices)
        self.component_names = [self.objective_names[i] for i in self.indices]
        if self.has_constraint:
            self.component_names.append(CONSTRAINT)
        components = len(self.component_names)
        # Objectives whose raw episode improvement is logged: all but the length.
        self.logged = [
            i for i, name in enumerate(self.objective_names) if canonical_objective_name(name) != SOLUTION_LENGTH
        ]

        # Models of one group share their statistics: a group is a size bin, or else a single model.
        self.size_edges = None
        self.group_of = np.arange(num_models)
        self.group_names = self.model_names
        if size_bins:
            self.size_edges = size_bin_edges(model_sizes, size_bins)
            self.group_of = size_bin(model_sizes, self.size_edges)
            self.group_names = [f"bin{b}" for b in range(size_bins)]
        num_groups = len(self.group_names)

        self.returns = np.zeros((num_envs, components))
        self.normalizers = [[RunningMeanStd() for _ in range(components)] for _ in range(num_groups)]
        self.pooled = [RunningMeanStd(epsilon=1.0) for _ in range(components)]
        self.warmed_up = np.zeros(num_groups, dtype=bool)
        self.updates = np.zeros(num_groups, dtype=np.int64)

        width = len(self.objective_names)
        self.prev = np.zeros((num_envs, width))
        self.prev_constraint = np.zeros(num_envs)
        self.has_prev = np.zeros(num_envs, dtype=bool)
        self.episode_improvement = np.zeros((num_envs, self.num_objectives))
        self.last_reward = np.zeros(num_envs)
        # Per episode, raw: improvement of each objective, server return, feasible steps.
        self.raw_improvement = np.zeros((num_envs, width))
        self.server_return = np.zeros(num_envs)
        self.feasibility = FeasibilityLog(num_envs)

        self._episodes = []
        self._scaled = 0
        self._clipped = 0
        self._component_sum = np.zeros(components)
        self._component_sq = np.zeros(components)

    # --- server values ---

    @staticmethod
    def _finite(values):
        return np.asarray([0.0 if v is None else float(v) for v in values], dtype=np.float64)

    def _read(self, info, prefix=""):
        """(objective vector, constraint) of an info, or None if it carries no objectives."""
        if not info or info.get(prefix + "objectives") is None:
            return None
        values = np.nan_to_num(self._finite(info[prefix + "objectives"]), nan=0.0)
        constraint = info.get(prefix + CONSTRAINT)
        constraint = 0.0 if constraint is None else float(constraint)
        return values, (0.0 if math.isnan(constraint) else constraint)

    def _start(self, env_i, state):
        if state is None:
            self.has_prev[env_i] = False
            return
        self.prev[env_i], self.prev_constraint[env_i] = state
        self.has_prev[env_i] = True

    def on_reset(self, infos):
        """All envs were reset: their episodes start from the states in ``infos``."""
        for env_i, info in enumerate(infos):
            self._start(env_i, self._read(info))
            self._clear_episode(env_i)
        self.feasibility.start(infos)

    def _advance(self, env_i, info, raw_rew):
        """Improvements of the objective vector and the constraint since the env's last state."""
        width = self.prev.shape[1]
        state = self._read(info)
        if state is None or not self.has_prev[env_i]:
            # No objectives: the step left the model unchanged.
            delta, delta_c = np.zeros(width), 0.0
            if state is not None:
                self._start(env_i, state)
        else:
            values, constraint = state
            delta = self.prev[env_i] - values
            delta_c = self.prev_constraint[env_i] - constraint
            self.prev[env_i], self.prev_constraint[env_i] = values, constraint
        self.raw_improvement[env_i] += delta
        self.server_return[env_i] += float(raw_rew)
        self.feasibility.step(env_i, info)
        components = delta[self.indices]
        if self.has_constraint:
            components = np.append(components, delta_c)
        return components

    def _next_episode(self, env_i, info):
        """After an auto-reset the next episode starts from the state the server reports."""
        if info and info.get("next_objectives") is not None:
            self._start(env_i, self._read(info, "next_"))

    # --- scaling and scalarization ---

    def _scale(self, model, env_i, components, update_stats):
        own = self.normalizers[self.group_of[model]]
        scaled = np.empty(len(components))
        for c, delta in enumerate(components):
            ret = np.array([self.returns[env_i, c]], dtype=np.float64)
            if update_stats:
                self.pooled[c].update(ret)
                if not self.pooled_scale:
                    own[c].update(ret)
            source = self.pooled[c] if self._on_pooled(model) else own[c]
            variance = float(np.asarray(source.var, dtype=np.float64).reshape(-1)[0])
            scaled[c] = float(delta) / math.sqrt(variance + REWARD_NORM_EPS)
        return scaled

    def _tcheby_value(self, env_i):
        g = self.episode_improvement[env_i]
        active = self.weights > 0
        return float(np.min(g[active] / self.weights[active]))

    def _scalarize(self, env_i, scaled):
        objectives = scaled[: self.num_objectives]
        reward = float(np.dot(self.weights, objectives))
        if self.scalarization == "tcheby":
            before = self._tcheby_value(env_i)
            self.episode_improvement[env_i] += objectives
            reward = (self._tcheby_value(env_i) - before) + self.tcheby_rho * reward
        if self.has_constraint:
            reward += self.constraint_weight * float(scaled[self.num_objectives])
        return reward

    def normalize(self, env_i, model, raw_rew, info=None):
        """The clipped reward of a stored step on ``model``; ``info`` is the server's step info."""
        components = self._advance(env_i, info, raw_rew)
        self.returns[env_i] = self.returns[env_i] * self.gamma + components
        group = self.group_of[model]
        update_stats = self.freeze_after < 0 or self.updates[group] < self.freeze_after
        scaled = self._scale(model, env_i, components, update_stats)
        if update_stats:
            self.updates[group] += 1
        reward = self._scalarize(env_i, scaled)
        self.last_reward[env_i] = reward
        self._next_episode(env_i, info)
        self._scaled += 1
        self._component_sum += scaled
        self._component_sq += scaled * scaled
        clipped = min(max(reward, -self.reward_clip), self.reward_clip)
        self._clipped += int(abs(clipped) >= self.reward_clip)
        return clipped

    def observe(self, env_i, info, raw_rew):
        """A step whose transition is not stored: keep the env's state current, change no statistics."""
        model = int(info["model"]) if info and "model" in info else 0
        components = self._advance(env_i, info, raw_rew)
        self.last_reward[env_i] = self._scalarize(env_i, self._scale(model, env_i, components, False))
        self._next_episode(env_i, info)

    def stats_reward(self, env_i, raw_rew):
        """The reward that episode statistics count: the scaled, scalarized reward before clipping."""
        return float(self.last_reward[env_i])

    def end_of_episode(self, model):
        """From now on, ``model`` uses its own scales, or those of its size bin."""
        self.warmed_up[self.group_of[model]] = True

    def _clear_episode(self, env_i):
        self.returns[env_i] = 0.0
        self.episode_improvement[env_i] = 0.0
        self.raw_improvement[env_i] = 0.0
        self.server_return[env_i] = 0.0

    def reset_return(self, env_i):
        """The env's episode ended: record it and start the next one."""
        self._episodes.append((self.server_return[env_i], self.raw_improvement[env_i][self.logged].copy()))
        self.feasibility.end(env_i)
        self._clear_episode(env_i)

    def _on_pooled(self, model):
        return self.pooled_scale or not self.warmed_up[self.group_of[model]]

    def scales(self, model):
        """The current scale (std) of each component on ``model``."""
        sources = self.pooled if self._on_pooled(model) else self.normalizers[self.group_of[model]]
        return [math.sqrt(float(np.asarray(s.var).reshape(-1)[0]) + REWARD_NORM_EPS) for s in sources]

    def state(self):
        """The reward scale statistics as plain numbers, to store with the policy."""
        groups = []
        if not self.pooled_scale:
            for g, name in enumerate(self.group_names):
                groups.append({
                    "name": name,
                    "models": int(np.sum(self.group_of == g)),
                    "steps": int(self.updates[g]),
                    "statistics": self._statistics(self.normalizers[g]),
                })
        return {
            "gamma": self.gamma,
            "size_edges": None if self.size_edges is None else self.size_edges.tolist(),
            "pooled": self._statistics(self.pooled),
            "groups": groups,
        }

    def _statistics(self, normalizers):
        statistics = {}
        for name, stat in zip(self.component_names, normalizers):
            statistics[name] = {"mean": float(stat.mean), "var": float(stat.var), "count": float(stat.count)}
        return statistics

    def take_stats(self):
        """Stats since the last call."""
        stats = {
            "models_on_pooled_scale": len(self.model_names) if self.pooled_scale else int((~self.warmed_up[self.group_of]).sum()),
            "clipped_reward_share": self._clipped / max(self._scaled, 1),
        }
        if self._scaled:
            mean = self._component_sum / self._scaled
            std = np.sqrt(np.maximum(self._component_sq / self._scaled - mean * mean, 0.0))
            for name, value in zip(self.component_names, std):
                stats[f"reward_component_std/{name}"] = float(value)
        per_model = len(self.model_names) <= 4
        all_scales = np.asarray([self.scales(m) for m in range(len(self.model_names))])
        for c, name in enumerate(self.component_names):
            if per_model:
                for m, model_name in enumerate(self.model_names):
                    stats[f"reward_scale/{model_name}/{name}"] = float(all_scales[m, c])
            else:
                stats[f"reward_scale/{name}"] = float(all_scales[:, c].mean())
            if self.size_edges is not None:
                for g in np.unique(self.group_of):
                    first_model = int(np.argmax(self.group_of == g))
                    stats[f"reward_scale/{self.group_names[g]}/{name}"] = float(all_scales[first_model, c])
        if self._episodes:
            server, raw = zip(*self._episodes)
            stats["episode_server_return"] = float(np.mean(server))
            raw = np.mean(np.asarray(raw), axis=0)
            for i, value in zip(self.logged, raw):
                stats[f"episode_improvement_raw/{self.objective_names[i]}"] = float(value)
        stats.update(self.feasibility.take_stats())
        self._episodes = []
        self._scaled = 0
        self._clipped = 0
        self._component_sum[:] = 0.0
        self._component_sq[:] = 0.0
        return stats
