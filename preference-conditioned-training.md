# Plan: preference-conditioned training

Status: decided, **not built**. Implement only once the user says so. Follows up "Follow-up this
design must allow" in `multi-objective-reward.md`. Terms (preference, preference distribution,
conditioned policy, preference sweep): `GLOSSARY.md`.

## Goal

The overarching goal is still beating NSGA-II with trade-off solutions. This step answers a narrower
question: **does conditioning work?** A single conditioned policy should tend towards better
Cohesion when sampled with more weight on Cohesion, and towards better Coupling with more weight on
Coupling. A benchmark against NSGA-II and against merged fixed-weight runs comes later (see
[Later work](#later-work)).

Scope: CRA_80 only. Not in scope: generalizing to other instances (held-out models, validation HV)
and SP.

## Must not change existing setups

- `reward_preference` defaults to `none`. With `none`:
  - nothing is drawn;
  - the network has no extra layer;
  - rewards are bit-identical to `ObjectiveReward` today, which a unit test checks on a recorded
    sequence of infos.
- SLB (one objective), the server-reward runs and the fixed-weight reward settings are unaffected.
  A unit test covers the single-objective path.
- The sampler has its own RNG, seeded from the run seed. The torch and NumPy RNG streams of existing
  runs don't change.
- The server doesn't change: the preference lives on the Python side only.

## Decisions

| # | Decision | Chosen |
|---|---|---|
| D1 | Preference distribution | An 11-point grid for w₁ (0, 0.1, …, 1), with w₂ = 1 − w₁. ⅓ of episodes go to the end points (⅙ each), and the remaining ⅔ are spread evenly over the **9 interior** points |
| D1a | When to draw | Independently per env, at every episode start |
| D1b | Number of objectives | Exactly two for `reward_preference=grid`; validation rejects any other count |
| D2 | Where the preference enters | A linear projection added to the graph embedding h_G, like the time feature. The decoders see it only through h_G |
| D3 | Critic | A scalar V(s, w) on the existing Gaussian value head |
| D4 | Scalarization | `sum` only; validation rejects `tcheby` with a preference distribution |
| D5 | Reward scales | No freeze (`rew_norm_freeze_after=-1`, the default since 2026-12-02; see multi-objective-reward.md, "Freezing the scales"). With two objectives and a weighted sum, a scale change only relabels w, so the conditioning stays monotone in w |
| D6 | Solution length | Not a reward objective; γ stays 0.99. On CRA every successful step adds exactly 1 to the length, so the policy can't influence it, and a penalty would reward failed actions. γ < 1 is the implicit length pressure. γ = 0.95 may be tested later |

## What gets built

1. **Hyperparameters** (`drl/main/hyperparams.py`):
   - `reward_preference: str = "none"` (`none | grid`);
   - `reward_preference_points: int = 11`;
   - `reward_preference_extremes: float = 0.33`.
   - Validity checks: exactly two `reward_objectives`, no `reward_weights`, `reward_scalarization=sum`.
2. **Sampler**:
   - `PreferenceSampler(points, extremes, seed)` with `draw() -> np.ndarray`, and `FixedPreference(w)`
     for inference.
   - Unit tests:
     - preferences sum to 1;
     - the end-point share is about ⅓;
     - the interior points are drawn uniformly;
     - the sequence is deterministic for a given seed.
3. **Env** (`drl/env/batched_env.py`):
   - `preference_sampler=None`. At every episode start, draw a preference: in
     `store_reset_observations`, and in `_apply_next_model`, which covers auto-resets including the
     retry-cap path.
   - Keep the current preference in `self.preferences[env]` and attach it to every observation as
     `data.pref`, a `[1, 2]` tensor in a shallow copy, as `attach_time_feature` does.
   - Write it into `reset_infos[env]["preference"]`, and into `info["next_preference"]` on done.
   - PyG `Batch` turns `pref` into `[B, 2]`, so `rollout.py` stays unchanged. Bootstrapping a
     partial trajectory uses V(s_T, w) of the current episode.
4. **Reward** (`ObjectiveReward`):
   - `env_weights`, shape num_envs × K, filled with the fixed weights by default.
   - `on_reset` and `_next_episode` set an env's row from `preference` / `next_preference`.
   - `_scalarize` takes the dot product with that env's row.
   - Scales don't change; they already don't depend on the weights.
5. **Network and checkpoint**:
   - `model_config` gets `pref_dim` (0 = off) and `pref_objectives`.
   - `ActorCritic` gets `pref_proj = nn.Linear(pref_dim, hidden_dim)`, added to h_G in `encode()`.
   - `Policy._batch_pref` mirrors `_batch_time_feat`.
6. **Training logs**: per preference (w₁ rounded to the grid), the episode count, the mean return
   and the mean raw episode improvement per objective. For example:
   `pref/w0.3/episode_improvement_raw/Cohesion`.
7. **Sampling**:
   - `--preference 1,0` on `run_policy.sh` / `main.py --infer`. The run is refused for a policy
     without `pref_dim`, and `--preference` is required for one with it.
   - Inference writes the final objective vector of each episode to a CSV next to the existing
     outputs.
   - Sampling stays stochastic.
8. **Analysis**: one small script. For each preference it gives the medians and quartiles of the
   episodes' final Cohesion and Coupling, plus a trade-off-plane scatter of the preference archives
   and the reference.

## The experiment (started only when the user says)

- **Training:**
  - seed 42, 300k FEs, the s300k setup: 10 envs, `n_steps=160`, hidden_dim 64, lr 3e-4,
    `target_kl=0`, γ 0.99, no freeze;
  - `reward_objectives=Cohesion,Coupling reward_preference=grid`;
  - named `s300k-cra-CRA_80-pc-Cohesion-Coupling`.
  - It runs alone, never alongside other runs on port 8000.
- **Sampling:**
  - preferences (1, 0), (0.5, 0.5) and (0, 1), from `best_model.pth`;
  - `batches` mode, 10 batches × 10 envs, i.e. 100 episodes (about 16k FEs) per preference, with
    the same sampling seed for each.
  - from the final policy (`--keep-checkpoints all`, last `ac_*`), not `best_model.pth`: the
    best-policy metric is the scaled training return, whose scale drifts without a freeze.
- **Reference:** the s300k Cohesion-only policy (seed 42), sampled the same way. There's no
  Coupling-only reference, since Coupling ≈ 0 is easy to reach (every 0.5/0.5 seed did).
- **What shows that conditioning works:** the tendency in the sampled solutions, not significance.
  - (1, 0) gives better Cohesion than (0.5, 0.5) and (0, 1).
  - (0, 1) gives better Coupling than (0.5, 0.5) and (1, 0).
  - Where (0.5, 0.5) lands in between doesn't matter.
  - Mann-Whitney tests on the per-episode final values are reported alongside only.
  - How far (1, 0) is from the specialist (Cohesion ≈ 39) shows whether the Cohesion end is
    undertrained.
- The training archive (`running-solutions.txt`) is reported alongside.

## Risks and fallbacks

- **Collapse to one mode, or the preference ignored:** the per-preference training logs show this
  early. First fallback: feed the preference into the decoders as well (D2). Second: a vector critic
  V_k(s, w) combined as w·V (D3).
- **The Cohesion end stays undertrained:** raise `reward_preference_extremes`, or try hidden_dim
  128.
- **Collapses late in training** (seen at 650k–850k with fixed weights) are unlikely at 300k.

## Later work

Dropped for this step, kept for later:
- **Preference sweep over the whole grid:** one archive per preference plus their union, with the FE
  budget split evenly over the grid. `--preference-grid N` / `--preferences "…"`.
- **Benchmark:**
  - 5 seeds (42, 17, 92, 5, 88), one 600k run per seed, with archives cut at 300k and 600k;
  - compared against merged fixed-weight runs (Cohesion only + 0.5/0.5, 600k), sum 0.5/0.5 and
    NSGA-II;
  - the training archive is the primary entry and the sweep archive the second one.
- **Tooling:** a `mo_reward.sh pc` mode, with `N_ENVS=10 N_STEPS=160` for the s300k setup, and
  conditioned runs as entries in `mo_reward_eval.py`.
- **A Dirichlet(α) distribution, and Das–Dennis points for three or more objectives.**
- **Tchebycheff with preferences:** per-env weights in `_tcheby_value`.
- **Length:**
  - γ = 0.95 as a fixed-weight setting;
  - a stop or no-op action, so the length becomes controllable (server change; FE accounting);
  - length as a third preference objective, which needs the stop action and K = 3.
- **Generalization:** training on many models, held-out models, checkpoint selection by the HV of
  the validation archive (as decided in `multi-objective-reward.md`).
- **SP.**
