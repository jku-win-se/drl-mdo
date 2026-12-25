"""Tests without a server. Run from GNN-MT/: python -m unittest tests.test_unit"""

import dataclasses
import glob
import json
import os
import re
import subprocess
import sys
import types
import warnings
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Batch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "evaluation", "scripts"))

import analysis_common as common  # noqa: E402
from drl.env.batched_env import BatchedRemoteEnv  # noqa: E402
from drl.env.env_util import failure_reason, generate_tensors_from_arrays  # noqa: E402
from drl.main.hyperparams import Hyperparams  # noqa: E402
from drl.main.inference import (  # noqa: E402
    BatchStop,
    FixedEpisodeCount,
    OneEpisodePerEnv,
    ParetoArchive,
    UntilNoImprovement,
    isolated_rng,
    per_step_totals,
)
from drl.main.policy import Policy, model_config, training_masking  # noqa: E402
from drl.main.reward_norm import ObjectiveReward, RewardNormalizer, size_bin, size_bin_edges  # noqa: E402
from drl.main.rollout import (  # noqa: E402
    RolloutCollector,
    _Rollout,
    compute_gae,
    resolve_rollout_length,
    with_forced_action,
)
from drl.neural_model.early_stopping import EarlyStopping  # noqa: E402
from drl.utils.episode_stats import EpisodeStats  # noqa: E402
from drl.utils.pallete import Pallete, PalleteEncoder  # noqa: E402
from main import CASE_FILES, Config  # noqa: E402


class RewardNormalizationTests(unittest.TestCase):
    def make(self, num_models=3, freeze_after=-1):
        return RewardNormalizer(1, num_models, gamma=0.99, reward_clip=10.0, freeze_after=freeze_after)

    def test_no_clipping_from_variance_startup(self):
        norm = self.make()
        scaled = [norm.normalize(0, 0, 1.0) for _ in range(5)]
        self.assertTrue(all(abs(s) < 10.0 for s in scaled), scaled)
        self.assertEqual(norm.take_stats()["clipped_reward_share"], 0.0)

    def test_first_visit_uses_pooled_scale_then_its_own(self):
        norm = self.make()
        for _ in range(50):  # Model 0 has large rewards.
            norm.normalize(0, 0, 100.0)
        norm.reset_return(0)
        pooled_std = np.sqrt(norm.pooled.var)
        first = norm.normalize(0, 1, 1.0)
        self.assertAlmostEqual(first, 1.0 / pooled_std, delta=1e-2 / pooled_std + 1e-3)

        for _ in range(50):
            norm.normalize(0, 1, 1.0)
        norm.end_of_episode(1)
        after = norm.normalize(0, 1, 1.0)
        self.assertAlmostEqual(after, 1.0 / np.sqrt(norm.normalizers[1].var), places=6)

    def test_each_reward_updates_the_model_it_came_from(self):
        norm = self.make(num_models=4)
        norm.normalize(0, 2, 5.0)
        self.assertEqual(norm.updates.tolist(), [0, 0, 1, 0])

    def test_freeze_counts_per_model(self):
        norm = self.make(freeze_after=2)
        for _ in range(5):
            norm.normalize(0, 0, 1.0)
        norm.normalize(0, 1, 1.0)
        self.assertEqual(norm.updates.tolist(), [2, 1, 0])

    def test_pooled_model_count_is_reported(self):
        norm = self.make()
        norm.end_of_episode(0)
        self.assertEqual(norm.take_stats()["models_on_pooled_scale"], 2)

    def test_disabled_passes_rewards_through(self):
        norm = RewardNormalizer(1, 1, gamma=0.99, reward_clip=10.0, enabled=False)
        self.assertEqual(norm.normalize(0, 0, 123.0), 123.0)


CRA_NAMES = ["Cohesion", "Coupling", "SolutionLength"]


def step_info(objectives, constraint=None, model=0, next_objectives=None):
    """A server step info: the objective vector (minimized) and optionally the next episode's start."""
    info = {"model": model, "objectives": list(objectives)}
    if constraint is not None:
        info["constraint"] = constraint
    if next_objectives is not None:
        info["next_objectives"] = list(next_objectives)
    return info


class ObjectiveRewardTests(unittest.TestCase):
    def make(self, objectives, weights=(), num_envs=1, num_models=1, start=(0.0, 100.0, 0.0), **kwargs):
        names = kwargs.pop("names", CRA_NAMES)
        reward = ObjectiveReward(
            num_envs, num_models, gamma=0.99, reward_clip=10.0, objective_names=names,
            reward_objectives=objectives, reward_weights=weights, **kwargs,
        )
        reward.on_reset([step_info(start, kwargs.get("has_constraint") and 0.0 or None)] * num_envs)
        return reward

    def test_improvements_have_the_right_sign(self):
        # Minimized vector (-Cohesion, Coupling, length): Cohesion up and Coupling down are improvements.
        cohesion = self.make(["Cohesion"])
        self.assertGreater(cohesion.normalize(0, 0, 0.0, step_info([-2.0, 100.0, 1.0])), 0.0)
        self.assertLess(cohesion.normalize(0, 0, 0.0, step_info([-1.0, 100.0, 2.0])), 0.0)
        coupling = self.make(["Coupling"])
        self.assertGreater(coupling.normalize(0, 0, 0.0, step_info([0.0, 90.0, 1.0])), 0.0)
        self.assertLess(coupling.normalize(0, 0, 0.0, step_info([0.0, 95.0, 2.0])), 0.0)

    def test_components_reach_unit_scale_whatever_their_raw_scale(self):
        rng = np.random.default_rng(0)
        reward = self.make(["Cohesion", "Coupling"], num_envs=1)
        state = np.array([0.0, 100.0, 0.0])
        for episode in range(40):
            for t in range(50):
                # Coupling moves ten times as much per step as Cohesion.
                state = state + np.array([rng.normal(0, 1.0), rng.normal(0, 10.0), 1.0])
                reward.normalize(0, 0, 0.0, step_info(state))
            reward.end_of_episode(0)
            reward.reset_return(0)
            if episode == 4:
                reward.take_stats()
        stats = reward.take_stats()
        scales = (stats["reward_scale/0/Cohesion"], stats["reward_scale/0/Coupling"])
        self.assertAlmostEqual(scales[1] / scales[0], 10.0, delta=3.0)
        stds = (stats["reward_component_std/Cohesion"], stats["reward_component_std/Coupling"])
        self.assertAlmostEqual(stds[0] / stds[1], 1.0, delta=0.3)

    def test_weights_shift_the_focus(self):
        # One unit-scale improvement of each objective: 0.9/0.1 pays mostly for Cohesion.
        for weights, favored in (((0.9, 0.1), 0), ((0.1, 0.9), 1)):
            gains = []
            for k in (0, 1):
                reward = self.make(["Cohesion", "Coupling"], weights, freeze_after=0)
                step = np.array([0.0, 100.0, 1.0])
                step[k] -= 1.0
                gains.append(reward.normalize(0, 0, 0.0, step_info(step)))
            self.assertGreater(gains[favored], 5 * gains[1 - favored])

    def test_tcheby_rewards_the_objective_lagging_behind_its_weight(self):
        reward = self.make(["Cohesion", "Coupling"], (0.9, 0.1), scalarization="tcheby", freeze_after=0)
        # Coupling alone improves: Cohesion lags its 0.9 share, so only the rho term pays.
        only_coupling = reward.normalize(0, 0, 0.0, step_info([0.0, 99.0, 1.0]))
        self.assertAlmostEqual(only_coupling, 0.05 * 0.1, places=9)
        # Cohesion now improves: the min term grows.
        self.assertGreater(reward.normalize(0, 0, 0.0, step_info([-1.0, 99.0, 2.0])), 0.5)

    def test_freezing_stops_the_updates(self):
        reward = self.make(["Cohesion"], freeze_after=3)
        for t in range(3):
            reward.normalize(0, 0, 0.0, step_info([-(t + 1.0), 100.0, t + 1.0]))
        frozen = float(reward.normalizers[0][0].var), float(reward.pooled[0].var)
        for t in range(3, 10):
            reward.normalize(0, 0, 0.0, step_info([-(t + 1.0) * 5, 100.0, t + 1.0]))
        self.assertEqual(reward.updates.tolist(), [3])
        self.assertEqual((float(reward.normalizers[0][0].var), float(reward.pooled[0].var)), frozen)

    def test_episode_end_resets_returns_and_starts_from_the_next_state(self):
        reward = self.make(["Cohesion", "Coupling"], scalarization="tcheby")
        reward.normalize(0, 0, 1.5, step_info([-3.0, 90.0, 1.0], next_objectives=[0.0, 100.0, 0.0]))
        self.assertEqual(reward.prev[0].tolist(), [0.0, 100.0, 0.0])
        reward.reset_return(0)
        self.assertEqual(reward.returns[0].tolist(), [0.0, 0.0])
        self.assertEqual(reward.episode_improvement[0].tolist(), [0.0, 0.0])
        stats = reward.take_stats()
        self.assertEqual(stats["episode_server_return"], 1.5)
        self.assertEqual(stats["episode_improvement_raw/Cohesion"], 3.0)
        self.assertEqual(stats["episode_improvement_raw/Coupling"], 10.0)
        # The first step of the next episode compares against its start, not the old episode's end.
        reward.normalize(0, 0, 0.0, step_info([0.0, 100.0, 1.0]))
        self.assertEqual(reward.raw_improvement[0][:2].tolist(), [0.0, 0.0])

    def test_steps_without_objectives_leave_the_state_unchanged(self):
        reward = self.make(["Cohesion"])
        reward.normalize(0, 0, 0.0, step_info([-1.0, 100.0, 1.0]))
        prev, ret = reward.prev[0].copy(), reward.returns[0].copy()
        reward.observe(0, {"model": 0, "invalid": True}, 0.0)
        self.assertEqual(reward.last_reward[0], 0.0)
        self.assertEqual(reward.prev[0].tolist(), prev.tolist())
        self.assertEqual(reward.returns[0].tolist(), ret.tolist())

    def test_unstored_step_moves_the_state_but_not_the_statistics(self):
        reward = self.make(["Cohesion"])
        reward.normalize(0, 0, 0.0, step_info([-1.0, 100.0, 1.0]))
        updates, var = reward.updates.tolist(), float(reward.pooled[0].var)
        reward.observe(0, step_info([-2.0, 100.0, 2.0]), 0.0)
        self.assertEqual(reward.prev[0][0], -2.0)
        self.assertEqual((reward.updates.tolist(), float(reward.pooled[0].var)), (updates, var))

    def test_final_feasibility_is_the_finished_episodes_not_the_next_start(self):
        names = ["CustomerImportanceDev", "SprintEffortDev", "SolutionLength"]
        reward = self.make(["CustomerImportanceDev"], names=names, has_constraint=True, start=(5.0, 5.0, 0.0))
        reward.on_reset([step_info([5.0, 5.0, 0.0], constraint=138.0)])
        reward.normalize(0, 0, 0.0, step_info([5.0, 5.0, 1.0], 10.0))
        last = step_info([4.0, 4.0, 2.0], 0.0, next_objectives=[5.0, 5.0, 0.0])
        last["next_constraint"] = 138.0
        reward.normalize(0, 0, 0.0, last)
        reward.reset_return(0)
        stats = reward.take_stats()
        self.assertEqual(stats["feasible_final_share"], 1.0)
        self.assertEqual(stats["feasible_step_share"], 0.5)

    def test_constraint_is_a_component_outside_the_weights(self):
        names = ["CustomerImportanceDev", "SprintEffortDev", "SolutionLength"]
        reward = self.make(
            ["CustomerImportanceDev"], names=names, has_constraint=True, constraint_weight=2.0,
            freeze_after=0, start=(5.0, 5.0, 0.0),
        )
        reward.on_reset([step_info([5.0, 5.0, 0.0], constraint=3.0)])
        # Objective unchanged, violation down by 1 at unit scale: reward is the constraint weight.
        self.assertAlmostEqual(reward.normalize(0, 0, 0.0, step_info([5.0, 5.0, 1.0], 2.0)), 2.0, places=6)
        self.assertEqual(reward.component_names, ["CustomerImportanceDev", "constraint"])

    def test_missing_values_count_as_zero(self):
        names = ["CustomerImportanceDev", "SprintEffortDev", "SolutionLength"]
        reward = self.make(["SprintEffortDev"], names=names, freeze_after=0, start=(5.0, None, 0.0))
        self.assertAlmostEqual(reward.normalize(0, 0, 0.0, step_info([5.0, 2.0, 1.0])), -2.0, places=6)

    def test_names_match_without_spaces_and_case(self):
        reward = self.make(["standarddeviation"], names=["Standard Deviation", "SolutionLength"], start=(3.0, 0.0))
        self.assertEqual(reward.indices, [0])
        with self.assertRaises(ValueError):
            self.make(["Cohesionn"])

    def test_single_objective_equals_the_normalized_server_reward(self):
        # SLB-like: the server reward is the decrease of the one objective. Through warm-up, freeze
        # and clipping, the reward setting gives exactly what RewardNormalizer gives.
        rng = np.random.default_rng(1)
        names = ["Standard Deviation", "SolutionLength"]
        for freeze in (-1, 120):
            server = RewardNormalizer(2, 2, gamma=0.99, reward_clip=10.0, freeze_after=freeze)
            setting = ObjectiveReward(
                2, 2, gamma=0.99, reward_clip=10.0, objective_names=names,
                reward_objectives=["StandardDeviation"], freeze_after=freeze,
            )
            values = [10.0, 50.0]
            setting.on_reset([step_info([v, 0.0], model=m) for m, v in enumerate(values)])
            for t in range(400):
                for env_i, model in ((0, 0), (1, 1)):
                    cur = values[env_i] + rng.normal(0, 1.0 + 20 * model) + (30.0 if t == 77 else 0.0)
                    raw = -(cur - values[env_i])
                    values[env_i] = cur
                    expected = server.normalize(env_i, model, raw)
                    got = setting.normalize(env_i, model, raw, step_info([cur, t + 1.0], model=model))
                    self.assertEqual(got, expected)
                    if t % 50 == 49:
                        server.end_of_episode(model), setting.end_of_episode(model)
                        server.reset_return(env_i), setting.reset_return(env_i)

    def test_pooled_scale_is_shared_by_all_models(self):
        # Two models whose Coupling moves on scales 1 and 10: per-model scales differ by about 10x,
        # the pooled scale is one value for both, and the default path is untouched by the option.
        runs = {}
        for pooled in (False, True):
            rng = np.random.default_rng(2)
            reward = self.make(["Coupling"], num_envs=2, num_models=2, pooled_scale=pooled)
            state = [np.array([0.0, 100.0, 0.0]), np.array([0.0, 100.0, 0.0])]
            rewards = []
            for episode in range(20):
                for t in range(30):
                    for env_i in (0, 1):
                        state[env_i] = state[env_i] + np.array([0.0, rng.normal(0, 1.0 + 9.0 * env_i), 1.0])
                        rewards.append(reward.normalize(env_i, env_i, 0.0, step_info(state[env_i], model=env_i)))
                for env_i in (0, 1):
                    reward.end_of_episode(env_i)
                    reward.reset_return(env_i)
            runs[pooled] = (reward, rewards)
        per_model, pooled = runs[False][0], runs[True][0]
        self.assertGreater(per_model.scales(1)[0] / per_model.scales(0)[0], 5.0)
        self.assertEqual(pooled.scales(0), pooled.scales(1))
        self.assertEqual(pooled.take_stats()["models_on_pooled_scale"], 2)
        self.assertEqual(per_model.take_stats()["models_on_pooled_scale"], 0)
        # The first episode of each model ran on the pooled scale in both, so the rewards agree until then.
        self.assertEqual(runs[False][1][:60], runs[True][1][:60])

    def test_size_bins_span_equal_ratios_and_take_every_size(self):
        edges = size_bin_edges([40, 10, 160], 4)
        np.testing.assert_allclose(edges, [10, 20, 40, 80, 160])
        self.assertEqual(size_bin([5, 10, 15, 30, 70, 100, 160, 500], edges).tolist(), [0, 0, 0, 1, 2, 3, 3, 3])
        # Models of one size still get a bin.
        same = size_bin([7, 7], size_bin_edges([7, 7], 3))
        self.assertEqual(same[0], same[1])
        self.assertIn(same[0], range(3))

    def test_models_of_a_size_bin_share_their_scale(self):
        # Models 0 and 1 are small, 2 is large: the first episode on 0 also warms up 1, but not 2.
        reward = self.make(["Coupling"], num_envs=1, num_models=3, size_bins=2, model_sizes=[10, 12, 100])
        for t in range(5):
            reward.normalize(0, 0, 0.0, step_info([0.0, 100.0 - 3.0 * t, t + 1.0]))
        self.assertEqual(reward.take_stats()["models_on_pooled_scale"], 3)
        reward.end_of_episode(0)
        self.assertEqual(reward.updates.tolist(), [5, 0])
        self.assertEqual(reward.scales(0), reward.scales(1))
        self.assertNotEqual(reward.scales(0), reward.scales(2))
        stats = reward.take_stats()
        self.assertEqual(stats["models_on_pooled_scale"], 1)
        self.assertEqual(stats["reward_scale/bin0/Coupling"], reward.scales(0)[0])
        self.assertEqual(stats["reward_scale/bin1/Coupling"], reward.scales(2)[0])

    def test_one_model_per_size_bin_equals_model_scales(self):
        rewards = []
        for options in ({}, {"size_bins": 2, "model_sizes": [10, 100]}):
            rng = np.random.default_rng(3)
            reward = self.make(["Cohesion", "Coupling"], num_envs=2, num_models=2, **options)
            got = []
            for t in range(200):
                for env_i in (0, 1):
                    state = [rng.normal(0, 1.0), rng.normal(100, 1.0 + 9.0 * env_i), 1.0]
                    got.append(reward.normalize(env_i, env_i, 0.0, step_info(state, model=env_i)))
                    if t % 40 == 39:
                        reward.end_of_episode(env_i)
                        reward.reset_return(env_i)
            rewards.append(got)
        self.assertEqual(rewards[0], rewards[1])

    def test_state_holds_the_statistics_as_plain_numbers(self):
        reward = self.make(["Coupling"], num_models=3, size_bins=2, model_sizes=[10, 12, 1000])
        reward.normalize(0, 0, 0.0, step_info([0.0, 90.0, 1.0]))
        state = json.loads(json.dumps(reward.state()))
        np.testing.assert_allclose(state["size_edges"], [10, 100, 1000])
        self.assertEqual([(g["name"], g["models"], g["steps"]) for g in state["groups"]], [("bin0", 2, 1), ("bin1", 1, 0)])
        self.assertEqual(state["groups"][0]["statistics"]["Coupling"]["var"], float(reward.normalizers[0][0].var))
        self.assertEqual(state["pooled"]["Coupling"]["var"], float(reward.pooled[0].var))
        pooled = self.make(["Coupling"], num_models=3, pooled_scale=True).state()
        self.assertEqual((pooled["size_edges"], pooled["groups"]), (None, []))

    def test_server_reward_path_logs_feasibility_without_changing_rewards(self):
        norm = RewardNormalizer(1, 1, gamma=0.99, reward_clip=10.0)
        plain = RewardNormalizer(1, 1, gamma=0.99, reward_clip=10.0)
        norm.on_reset([{"model": 0, "constraint": 5}])
        steps = [(1.0, {"constraint": 3}), (2.0, {"constraint": 0}), (0.5, {"model": 0, "invalid": True}),
                 (-1.0, {"constraint": 0, "next_constraint": 7})]
        for r, info in steps:
            self.assertEqual(norm.normalize(0, 0, r, info), plain.normalize(0, 0, r))
        norm.reset_return(0)
        stats = norm.take_stats()
        self.assertEqual(stats["feasible_step_share"], 0.75)
        self.assertEqual(stats["feasible_final_share"], 1.0)
        self.assertFalse(norm.feasibility.feasible[0])  # the next episode starts infeasible
        self.assertNotIn("feasible_step_share", plain.take_stats())

    def test_server_reward_path_ignores_the_info(self):
        a = RewardNormalizer(1, 1, gamma=0.99, reward_clip=10.0)
        b = RewardNormalizer(1, 1, gamma=0.99, reward_clip=10.0)
        for t in range(20):
            r = float(np.sin(t)) * 3
            self.assertEqual(a.normalize(0, 0, r), b.normalize(0, 0, r, step_info([1.0, 2.0, 3.0])))
        self.assertEqual(b.stats_reward(0, 2.5), 2.5)


class RolloutTests(unittest.TestCase):
    def collector(self, step_model=1, next_model=3):
        env = types.SimpleNamespace(
            reset=lambda: [None], num_envs=1, step_models=[step_model], instance_ids=[next_model], step_infos=[None],
            reset_infos=[None],
        )
        stats = types.SimpleNamespace(
            add_step_reward=lambda _: None, add_episode=lambda *_, **__: None
        )
        norm = RewardNormalizer(1, 4, gamma=0.99, reward_clip=10.0)
        return RolloutCollector(env, None, None, stats, norm, 0.99, 0.95, 1, 1, "cpu"), norm

    def record(self, collector, rollout, done, next_obs="next", action=("rule", None, None)):
        collector.record_transition(0, "staged", action, [0.0, 0.0, 0.0], 0.5, 5.0, done, next_obs, rollout)

    def test_last_reward_of_episode_belongs_to_that_episodes_model(self):
        # The row with the last reward also moved the env on: its instance id names the next model.
        collector, norm = self.collector()
        rollout = _Rollout(1, False, types.SimpleNamespace(update=lambda _: None))
        self.record(collector, rollout, True)
        self.assertEqual(norm.updates.tolist(), [0, 1, 0, 0])
        self.assertEqual(norm.warmed_up.tolist(), [False, True, False, False])
        self.assertEqual(rollout.envs[0].models, [1])
        self.assertEqual(rollout.ep_lens, [1])

    def test_full_episode_rollout_keeps_only_finished_episodes(self):
        collector, _ = self.collector()
        rollout = _Rollout(1, True, types.SimpleNamespace(update=lambda _: None))
        self.record(collector, rollout, False)
        self.assertEqual(rollout.completed.obs, [])
        self.record(collector, rollout, True)
        self.assertEqual(rollout.completed.obs, ["staged", "staged"])
        self.assertEqual(rollout.envs[0].obs, [])

    def test_skipped_step_stores_nothing_and_keeps_the_observation(self):
        collector, _ = self.collector()
        rollout = _Rollout(1, False, types.SimpleNamespace(update=lambda _: None))
        self.record(collector, rollout, False, next_obs=None)
        self.assertEqual(rollout.envs[0].obs, [])
        self.assertEqual(rollout.skipped_invalid_steps, 1)
        self.assertEqual(collector.obs, [None])

    def test_invalid_node_action_counts_but_is_not_stored(self):
        collector, _ = self.collector()
        rollout = _Rollout(1, False, types.SimpleNamespace(update=lambda _: None))
        self.record(collector, rollout, False, action=("rule", torch.tensor([[-1]]), None))
        self.assertEqual(rollout.envs[0].obs, [])
        self.assertEqual(rollout.skipped_invalid_nodes, 1)
        self.assertEqual(collector.obs, ["next"])

    def test_invalid_action_share_resets(self):
        collector, _ = self.collector()
        collector.env.step_infos[0] = {"invalid": True}
        rollout = _Rollout(1, False, types.SimpleNamespace(update=lambda _: None))
        self.record(collector, rollout, False, next_obs=None)
        self.assertEqual(collector.take_step_stats()["invalid_action_share"], 1.0)
        self.assertEqual(collector.take_step_stats()["invalid_action_share"], 0.0)
        self.assertEqual(collector.env_steps, 1)  # The step budget is never reset.

    def test_group_overshoots_until_a_failing_env_catches_up(self):
        # Env 1's first 9 actions fail, its 10th ends the episode (the server's retry cap), stored as
        # a terminal transition. Env 0 keeps stepping meanwhile and stores the overshoot.
        sent, failures = [], [9]

        def wait_group(_group, _timers):
            indices = sent[-1]
            obs, dones = [], []
            for i in indices:
                stuck = i == 1 and failures[0] > 0
                capped = i == 1 and failures[0] == 0 and len(sent) == 10
                failures[0] -= stuck
                obs.append(None if stuck else "next")
                dones.append(capped)
            return obs, np.zeros(len(indices)), np.array(dones, dtype=bool)

        env = types.SimpleNamespace(
            reset=lambda: [None, None], num_envs=2, groups=[[0, 1]], step_models=[0, 0],
            step_infos=[None, None], reset_infos=[None, None], timed_wait_group=wait_group,
        )
        stats = types.SimpleNamespace(add_step_reward=lambda _: None, add_episode=lambda *_, **__: None)
        norm = RewardNormalizer(2, 1, gamma=0.99, reward_clip=10.0)
        collector = RolloutCollector(env, None, None, stats, norm, 0.99, 0.95, 3, 6, "cpu")

        def act(_group_index, indices):
            sent.append(list(indices))
            n = len(indices)
            return {"indices": indices, "staged": ["staged"] * n, "action": [("rule", None, None)] * n,
                    "log_prob": [[0.0, 0.0, 0.0]] * n, "value": [0.5] * n}

        collector._act_on_group = act
        rollout = _Rollout(2, False, types.SimpleNamespace(update=lambda _: None))
        collector.n_steps = 3
        collector._step_until_done(
            lambda group: list(group) if any(len(rollout.envs[i].obs) < 3 for i in group) else [], rollout
        )
        self.assertEqual([len(rollout.envs[i].obs) for i in range(2)], [12, 3])
        self.assertEqual([bool(d) for d in rollout.envs[1].dones], [True, False, False])
        self.assertEqual(rollout.skipped_invalid_steps, 9)

    def test_retry_cap_on_an_unstorable_action_ends_the_episode_and_counts(self):
        # Env 1 stores one step, then finds no legal node (index -1) 10 times in a row; the 10th ends its
        # episode (the server's retry cap). It is not stored, but it marks the stored step done and counts.
        sent = []

        def wait_group(_group, _timers):
            r = len(sent)
            obs = ["next", None if 2 <= r <= 10 else "next"]
            return obs, np.zeros(2), np.array([False, r == 11])

        env = types.SimpleNamespace(
            reset=lambda: [None, None], num_envs=2, groups=[[0, 1]], step_models=[0, 0],
            step_infos=[None, None], reset_infos=[None, None], timed_wait_group=wait_group,
        )
        stats = types.SimpleNamespace(add_step_reward=lambda _: None, add_episode=lambda *_, **__: None)
        norm = RewardNormalizer(2, 1, gamma=0.99, reward_clip=10.0)
        collector = RolloutCollector(env, None, None, stats, norm, 0.99, 0.95, 3, 6, "cpu")

        def act(_group_index, indices):
            sent.append(list(indices))
            failing = 2 <= len(sent) <= 11
            nodes = [torch.tensor([0]), torch.tensor([-1]) if failing else torch.tensor([0])]
            return {"indices": indices, "staged": ["staged"] * 2, "log_prob": [[0.0, 0.0, 0.0]] * 2,
                    "action": [("rule", nodes[k], None) for k in range(2)], "value": [0.5] * 2}

        collector._act_on_group = act
        rollout = _Rollout(2, False, types.SimpleNamespace(update=lambda _: None))
        collector._step_until_done(
            lambda group: list(group)
            if any(len(rollout.envs[i].obs) + rollout.unstored_ends[i] < 3 for i in group) else [],
            rollout,
        )
        self.assertEqual([len(rollout.envs[i].obs) for i in range(2)], [12, 2])
        self.assertEqual(rollout.envs[1].dones, [1.0, 0.0])
        self.assertEqual(rollout.unstored_ends.tolist(), [0, 1])

    def test_gae_by_hand(self):
        # One env, two steps, no terminal: gamma 0.5, lambda 1, next value 4.
        returns, advantages = compute_gae([[1.0, 2.0]], [[0.0, 0.0]], [[1.0, 1.0]], [4.0], 0.5, 1.0, "cpu")
        # t=1: 2 + 0.5*4 - 1 = 3. t=0: 1 + 0.5*1 - 1 + 0.5*3 = 2.
        self.assertEqual(advantages.tolist(), [2.0, 3.0])
        self.assertEqual(returns.tolist(), [3.0, 4.0])

    def test_gae_stops_at_a_finished_episode(self):
        _, advantages = compute_gae([[1.0, 2.0]], [[1.0, 0.0]], [[0.0, 0.0]], [0.0], 0.5, 1.0, "cpu")
        self.assertEqual(advantages.tolist(), [1.0, 2.0])

    def test_rollout_length(self):
        self.assertEqual(resolve_rollout_length(Hyperparams(), 4, 30), (30, 120))
        self.assertEqual(resolve_rollout_length(Hyperparams(timesteps_per_batch=100), 4, 25), (25, 100))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.assertEqual(resolve_rollout_length(Hyperparams(n_steps=10), 2, 30), (10, 20))


class InferenceTests(unittest.TestCase):
    def test_running_a_policy_does_not_need_the_training_code(self):
        code = (
            "import sys; import drl.main.inference; "
            "assert 'drl.main.ppo' not in sys.modules and 'drl.main.rollout' not in sys.modules"
        )
        root = os.path.join(os.path.dirname(__file__), "..")
        subprocess.run([sys.executable, "-W", "ignore", "-c", code], check=True, cwd=root)

    def test_archive_only_reports_changes_of_the_front(self):
        archive = ParetoArchive()
        self.assertTrue(archive.add([[1.0, 2.0]]))
        self.assertFalse(archive.add([[1.0, 2.0], [2.0, 3.0]]))  # A repeat and a dominated point.
        self.assertTrue(archive.add([[0.5, 3.0]]))
        self.assertEqual(len(archive), 2)

    def test_schedules(self):
        once = OneEpisodePerEnv(2)
        self.assertEqual([once.start_episode(0), once.start_episode(0)], [True, False])
        fixed = FixedEpisodeCount(1)
        self.assertEqual([fixed.start_episode(0), fixed.start_episode(1)], [True, False])
        patient = UntilNoImprovement(2)
        patient.on_episode_end(False)
        patient.on_episode_end(True)
        patient.on_episode_end(False)
        self.assertFalse(patient.stopped)
        patient.on_episode_end(False)
        self.assertTrue(patient.stopped)

    def test_step_budget_stops_without_any_fe(self):
        stop = BatchStop(step_budget=100)
        self.assertIsNone(stop.after_batch(0, False, steps=60))
        self.assertEqual(stop.after_batch(0, False, steps=120), "step_budget")

    def test_isolated_rng_repeats_and_leaves_the_outer_stream_alone(self):
        torch.manual_seed(1)
        expected = torch.rand(2)
        torch.manual_seed(1)
        with isolated_rng(7):
            first = torch.rand(1)
        with isolated_rng(7):
            second = torch.rand(1)
        self.assertEqual(first.item(), second.item())
        self.assertTrue(torch.equal(torch.rand(2), expected))


class MaskingTests(unittest.TestCase):
    """masking=False drops all masks, noop adds the rule doNothing to them."""

    def pallete(self, case):
        root = os.path.join(os.path.dirname(__file__), "..")
        case_config, metamodel, root_object = CASE_FILES[case]
        with open(os.path.join(root, case_config)) as f:
            conf = json.loads(f.read(), object_hook=lambda d: Config(**d) if "maxNodeParams" in d else d)
        return Pallete(os.path.join(root, metamodel), root_object, conf=conf)

    def policy(self, masking, case="slb"):
        pallete = self.pallete(case)
        config = json.loads(json.dumps(model_config(Hyperparams(masking=masking), 16, 0, 0.0)))
        return config, Policy.create(config, pallete, "cpu", training_masking(config))

    def largest_amount(self, policy, load):
        node_types = torch.tensor([[0.0, load], [0.0, load]])
        one = torch.tensor([0])
        return policy.ac.actor.value_decoder._scale_values(
            torch.tensor([1.0]), one, 0, torch.tensor([[0, 1]]), node_types, one, torch.tensor([2])
        ).item()

    def test_masking_off_drops_the_load_bound_and_keeps_the_range(self):
        self.assertEqual(self.largest_amount(self.policy(True)[1], 7.0), 7.0)
        self.assertEqual(self.largest_amount(self.policy(False)[1], 7.0), 50.0)

    def noop_policy(self):
        """A policy with doNothing, and observations of 12 features, each in a class of its own."""
        pallete = self.pallete("cra")
        pallete.add_do_nothing()
        pallete.add_do_nothing()  # Every seed of a run calls it.
        pallete.masking = "noop"
        policy = Policy.create(model_config(Hyperparams(masking="noop"), 16, 0, 0.0), pallete, "cpu", "noop")
        n = 12
        nodes = np.array([[pallete.dic_nodes["Feature"]]] * n + [[pallete.dic_nodes["Class"]]] * n, dtype=np.float32)
        edges = np.array([[i, n + i] for i in range(n)])
        labels = np.array([pallete.dic_edges["isEncapsulatedBy"]] * n)
        return policy, pallete, lambda: generate_tensors_from_arrays(nodes, edges, labels, pallete)

    def test_do_nothing_is_offered_only_with_noop(self):
        _, pallete, observe = self.noop_policy()
        self.assertEqual([pallete.is_do_nothing(i) for i in sorted(pallete.unitIdToSpec)], [False, True])
        self.assertEqual(observe().action_mask.tolist(), [True, True])
        pallete.masking = True
        self.assertEqual(observe().action_mask.tolist(), [True, False])
        with self.assertRaisesRegex(ValueError, "value parameters"):
            self.pallete("slb").add_do_nothing()

    def test_do_nothing_is_sent_as_a_skip_and_survives_the_saved_pallete(self):
        pallete = self.noop_policy()[1]
        loaded = self.pallete("cra")
        loaded.from_json(json.loads(json.dumps(pallete, cls=PalleteEncoder)))
        env = BatchedRemoteEnv.__new__(BatchedRemoteEnv)
        env.pallete, env.node_ids = loaded, [["f", "c"]]
        nodes = torch.tensor([[0, 1]])
        self.assertEqual(env.encode_action_payload(0, (torch.tensor(1), nodes, None)), {"_envId": 0, "_skip": True})
        self.assertEqual(env.encode_action_payload(0, (torch.tensor(0), nodes, None))["_paramValues"],
                         {"featureName": "f", "className": "c"})

    def test_do_nothing_trains_with_the_sampled_log_probs(self):
        torch.manual_seed(0)
        policy, pallete, observe = self.noop_policy()
        head = policy.ac.actor.action_decoder.fcAction2
        for bias, idle in ((0.0, None), (50.0, True)):  # Mixed rules, then a batch of doNothing only.
            with torch.no_grad():
                head.bias[1] = bias
            obs = [observe() for _ in range(64)]
            (actions, log_probs, masks), _ = policy.get_action_and_value(obs)
            chosen = torch.stack([a[0] for a in actions]).view(-1)
            self.assertEqual(set(chosen.tolist()), {1} if idle else {0, 1})
            batch = Batch.from_data_list(
                [with_forced_action(o, a, m, pallete.max_len) for o, a, m in zip(obs, actions, masks)])
            _, stats = policy.evaluate(batch, chosen, torch.stack([a[1][0] for a in actions]))
            sampled = torch.tensor(log_probs)
            self.assertTrue(torch.allclose(stats["logp"], sampled, atol=1e-5))
            self.assertTrue((stats["logp_node"][chosen == 1] == 0).all())
            self.assertTrue((stats["ent_node"][chosen == 1] == 0).all())
            policy.ac.zero_grad()
            stats["logp"].sum().backward()
            self.assertTrue(all(p.grad.isfinite().all() for p in policy.ac.parameters() if p.grad is not None))

    def test_per_step_totals_count_failures_and_rewards_by_step(self):
        self.assertEqual(per_step_totals([[1.0, None, 2.0], [0.5, None]]), {
            "step_actions": [2, 2, 1], "step_invalid_actions": [0, 2, 0], "step_rewards": [1.5, 0, 2.0]})
        self.assertEqual(per_step_totals([])["step_actions"], [])

    def test_failure_reasons_name_the_first_violated_constraint(self):
        pallete = self.policy(True)[1].ac.pallete
        stack, left = pallete.dic_nodes["Stack"], pallete.dic_edges["left"]
        # Stacks 0 (load 5), 1 (load 0) and 2 (load 5), and 3 of another type. The left neighbour of 0 is 1.
        data = types.SimpleNamespace(
            x=torch.tensor([[stack, 5.0], [stack, 0.0], [stack, 5.0], [99, 0.0]]),
            edge_index=torch.tensor([[0], [1]]), edge_attr=torch.tensor([[left]]),
        )
        for source, target, amount, reason in (
            (0, 3, 1, "node_type"), (1, 0, 1, "attribute"), (0, 0, 1, "same_node"), (0, 2, 1, "relation"),
            (0, 1, 6, "value"), (0, 1, 5, "other"), (0, -1, 1, "other"),
        ):
            action = (torch.tensor(0), torch.tensor([[source, target]]), (torch.tensor([[float(amount)]]), None))
            self.assertEqual(failure_reason(data, action, pallete), reason, (source, target, amount))

    def test_model_config_keeps_the_training_setting(self):
        for masking in (True, False):
            self.assertIs(training_masking(self.policy(masking)[0]), masking)
        self.assertTrue(training_masking({}))  # Configs from before the entry existed.


class HyperparamsTests(unittest.TestCase):
    def test_unknown_key_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "es_patienc"):
            Hyperparams.from_dict({"es_patienc": 15})

    def test_values_parse_as_exec_did(self):
        hp = Hyperparams.from_dict(
            {"masking": "False", "time_scale": "None", "target_kl": "None", "lr": 1e-3,
             "graph_encoder": "gatv2", "n_steps": "auto", "entropy_normalize": "yes", "value_ordinal": 0}
        )
        self.assertIs(hp.masking, False)
        self.assertIsNone(hp.time_scale)
        self.assertEqual(hp.target_kl, 0.0)
        self.assertEqual(hp.lr, 1e-3)
        self.assertEqual(hp.graph_encoder, "gatv2")
        self.assertEqual(hp.n_steps, "auto")
        self.assertIs(hp.entropy_normalize, True)
        self.assertIs(hp.value_ordinal, False)
        self.assertEqual(Hyperparams.from_dict({"n_steps": 100}).n_steps, 100)

    def test_entropy_coefficients_default_to_the_shared_one(self):
        hp = Hyperparams.from_dict({"entropy_coef": 0.5, "entropy_coef_node": 0.1})
        self.assertEqual((hp.entropy_coef_rule, hp.entropy_coef_node, hp.entropy_coef_val), (0.5, 0.1, 0.5))

    def test_unsupported_choice_is_rejected(self):
        for key in ("encoder", "value_head", "node_decoder", "graph_encoder"):
            with self.assertRaisesRegex(ValueError, key):
                Hyperparams.from_dict({key: "nope"})

    def test_pooled_reward_scale_needs_a_reward_setting(self):
        self.assertEqual(Hyperparams.from_dict({}).reward_scale, "model")
        hp = Hyperparams.from_dict({"reward_objectives": "Cohesion,Coupling", "reward_scale": "pooled"})
        self.assertEqual(hp.reward_scale, "pooled")
        with self.assertRaisesRegex(ValueError, "reward_scale"):
            Hyperparams.from_dict({"reward_scale": "pooled"})
        with self.assertRaisesRegex(ValueError, "reward_scale"):
            Hyperparams.from_dict({"reward_objectives": "Cohesion", "reward_scale": "nope"})

    def test_size_bins_need_a_reward_setting_and_a_bin(self):
        hp = Hyperparams.from_dict({"reward_objectives": "Cohesion", "reward_scale": "bins"})
        self.assertEqual((hp.reward_scale, hp.reward_size_bins), ("bins", 5))
        with self.assertRaisesRegex(ValueError, "reward_scale"):
            Hyperparams.from_dict({"reward_scale": "bins"})
        with self.assertRaisesRegex(ValueError, "reward_size_bins"):
            Hyperparams.from_dict({"reward_objectives": "Cohesion", "reward_scale": "bins", "reward_size_bins": "0"})

    def test_every_key_in_the_experiment_scripts_is_known(self):
        root = os.path.join(os.path.dirname(__file__), "..", "..")
        known = {field.name for field in dataclasses.fields(Hyperparams)} | {"hidden_dim"}
        pattern = re.compile(r"\b([a-z_0-9]+)=[^\s\"']+")
        paths = glob.glob(os.path.join(root, "experiments", "*.sh")) + [
            os.path.join(root, "server-executables", "py_train_scripts.sh")
        ]
        for path in paths:
            with open(path) as f:
                # Only hyperparameter strings: lines inside BASE_HP, or passed to rq1/--hyperparams.
                for line in f:
                    if "--hyperparams" in line or line.startswith(("BASE_HP", "entropy_coef", "target_kl")) or re.match(r"\s*(N=\S+ )?rq1 ", line):
                        keys = set(pattern.findall(line)) - {"BASE_HP", "N", "FES"}
                        self.assertEqual(keys - known, set(), f"{path}: {line}")


class WindowStatsTests(unittest.TestCase):
    def test_window_return_stats_use_the_last_returns_of_every_model(self):
        stats = EpisodeStats(buffer_size=10, num_envs=2, instance_ids=[0, 1], instance_names=["a", "b"])
        for ret in (100.0, 1.0, 3.0):
            stats.add_episode(ret, 5, env_id=0, instance_id=0)
        stats.add_episode(5.0, 5, env_id=1, instance_id=1)
        mean, std = stats.get_window_return_stats(2)
        self.assertAlmostEqual(mean, 3.0)
        self.assertAlmostEqual(std, np.std([1.0, 3.0, 5.0]))


class BestPolicyTests(unittest.TestCase):
    def make(self, **kwargs):
        stopping = EarlyStopping.__new__(EarlyStopping)
        stopping.min_delta = kwargs.get("min_delta", 0.0)
        stopping.min_delta_rel = kwargs.get("min_delta_rel", 0.0)
        stopping.patience = kwargs.get("patience", 0)
        stopping.best_reward = None
        stopping.num_bad_updates = 0
        stopping.min_timesteps = 0
        stopping._save_checkpoint = lambda *_: None
        return stopping

    def test_patience_zero_tracks_the_best_and_never_stops(self):
        stopping = self.make()
        outcomes = [stopping.step(metric, 0, 10**6) for metric in [1.0, 0.5, 0.5, 1.0001, 0.2]]
        self.assertEqual([improved for _, improved in outcomes], [True, False, False, True, False])
        self.assertFalse(any(stop for stop, _ in outcomes))

    def test_patience_still_stops(self):
        stopping = self.make(patience=1)
        self.assertEqual(stopping.step(1.0, 0, 0), (False, True))
        self.assertEqual(stopping.step(0.5, 0, 0), (True, False))


class AnalysisTests(unittest.TestCase):
    def test_hv_on_known_fronts(self):
        self.assertAlmostEqual(common.hypervolume(np.array([[0.0, 0.0]])), 1.21)
        self.assertAlmostEqual(common.hypervolume(np.array([[0.0, 1.0], [1.0, 0.0]])), 0.21)
        self.assertAlmostEqual(common.hypervolume(np.array([[0.0, 0.0, 0.0]])), 1.331)

    def test_bounds_normalize_per_model_and_handle_flat_objectives(self):
        bounds = common.Bounds()
        bounds.add("m", np.array([[0.0, 5.0], [10.0, 5.0]]))
        bounds.add("n", np.array([[100.0, 1.0]]))
        np.testing.assert_allclose(bounds.normalize("m", np.array([[5.0, 5.0]])), [[0.5, 0.0]])

    def test_a12_with_ties(self):
        self.assertEqual(common.a12([2, 2], [1, 1]), 1.0)
        self.assertEqual(common.a12([1, 1], [2, 2]), 0.0)
        self.assertEqual(common.a12([1.0], [1.0 + 1e-9]), 0.5)

    def test_holm_by_hand(self):
        np.testing.assert_allclose(common.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])

    def test_ranks_within_blocks(self):
        table = pd.DataFrame([
            {"setting": s, "model": m, "seed": 1, "hv": hv}
            for s, m, hv in [("a", "x", 0.9), ("b", "x", 0.5), ("a", "y", 0.2), ("b", "y", 0.4)]
        ])
        _, ranks = common.rank_within_blocks(table)
        self.assertEqual(ranks.mean().to_dict(), {"a": 1.5, "b": 1.5})

    def test_primary_objective(self):
        points = np.array([[-3.0, 1.0, 7.0], [-5.0, 2.0, 8.0]])
        self.assertEqual(common.best_primary("cra", points), 3.0)  # -(c0 + c1), the CRA-Index, maximized.
        self.assertEqual(common.best_primary("slb", points), -5.0)
        self.assertEqual(common.best_primary("sp", points), -3.0)

    def test_curves_share_one_grid_and_hold_their_last_value(self):
        rows = [
            ("a", 1, np.array([10, 20]), np.array([0.5, 0.6])),
            ("a", 2, np.array([10, 100]), np.array([0.1, 0.9])),
        ]
        table = common.curves_at_grid(rows)
        grids = table.groupby("seed")["fe"].apply(list)
        self.assertEqual(grids[1], grids[2])
        last = table[table["fe"] == table["fe"].max()].set_index("seed")["value"]
        self.assertEqual(last.to_dict(), {1: 0.6, 2: 0.9})  # Seed 1 ended early and holds 0.6.
        curves = common.summarize_curves(table.dropna())
        self.assertEqual(curves["seeds"].iloc[-1], 2)

    def test_read_solutions_with_and_without_fe_lines(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "f.txt")
            with open(path, "w") as f:
                f.write("\n100\n[1.0, 2.0]\n\n200\n[0.5, 2.0]\n[1.0, 1.5]\n")
            blocks = common.read_solutions(path)
            self.assertEqual([fe for fe, _ in blocks], [100, 200])
            self.assertEqual(blocks[1][1].shape, (2, 2))
            with open(path, "w") as f:
                f.write("[1.0, 2.0]\n")
            self.assertEqual(common.read_solutions(path)[0][0], 0)


if __name__ == "__main__":
    unittest.main()
