# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

DRL-MDO: model-driven optimization with deep RL. Two processes talk over TCP (procbridge):

- **RL agent** (`GNN-MT/`, Python, client): a GNN policy trained with PPO. At each step it chooses a transformation rule call: a Henshin unit plus its node/value parameters.
- **RL environment** (Java, server, `learnapi.MultiModelEnvServer`): runs Henshin rules on EMF models. It applies the chosen action to the current model and returns the reward and the successor model. It serves N training envs on `PORT`, and the validation and test datasets on `PORT+1` and `PORT+2`.

Cases: `cra` (class responsibility assignment), `slb` (stack load balancing), `sp` / `sp_uc` (sprint planning). The server calls `sp` `scrum` (`java_case()` in `server-executables/java_environment_server.sh` translates).

## Setup and build

- `.env` at the repo root (copy `.env.example`): `CONDA_ENV`, `JAVA_BIN` (JDK 17+), plus `ECLIPSE_PLUGINS` and `MOMOT_ROOT`, which only the build needs. Every top-level script sources `.env`.
- Python env: `GNN-MT/environment.yml` (Python 3.9). Install torch and torch-geometric (with scatter/sparse/cluster) to match your CUDA version.
- Build the server: `server-executables/build.sh [--frozen-rules] [--dist]` writes `server-executables/build/{classes,lib}`.
  - **Gotcha:** the build compiles Java from the external MOMoT2 checkout at `$MOMOT_ROOT` (branch with `examples/org.learnapi`). It does **not** compile the in-repo `momot-rl-env-api/` sources. That folder is a snapshot of the server state used for the RQ1 runs. To change server behaviour, edit it in `$MOMOT_ROOT`, or keep both in sync.
  - Without `--frozen-rules`, the build overwrites `server-executables/transformations/*.henshin` with MOMoT2's rules. The server loads the rules relative to its working directory, `server-executables/`.

## Common commands

```sh
# Generate datasets (never done by train_agent.sh); see generate_dataset.sh header
./generate_dataset.sh --case cra --sizes 16-176 --train 20,40,60 --val 10 --test 10 --seed 1 --out models/generated/cra/rq1/seed-1

# Train (starts/stops the Java server itself; results -> GNN-MT/models/rl/<case>/<name>/<seed>-<ts>/)
./train_agent.sh --case cra --runs 3 --experiment-name foo --train-path <dir> [--val-path <dir>] [--test-path <dir>] \
  [--hyperparams "lr=1e-4 graph_encoder=gatv2"] [--select-on val] [--final-mode both]

# Sample with trained policies
./run_policy.sh --help

# Tests (run from GNN-MT/ with the conda python)
python -m unittest tests.test_unit                       # no server needed
python -m unittest tests.test_unit.RewardNormalizationTests   # single class (append .test_name for one test)
python -m unittest tests.test_runs                       # needs a built server; several minutes
```

Runtime constraints:
- `train_agent.sh` refuses to start if port 8000 is in use. Runs are meant to go one at a time, so runtime measurements stay clean. `tests.test_runs` uses its own port (8310).
- The server's stdout goes to `server-executables/server_output.log`. Training logs go to `server-executables/logs/`.
- Seeds come from the fixed `SEEDS` list in `train_agent.sh`. `--runs N` takes the first N, `--run I` only the I-th. A rerun skips seeds whose run folder already has `runtimes.json`, the last file written. Use a new experiment name when a setting changes.
- Dataset paths are relative to the repo root. The scripts make them absolute because the server runs from `server-executables/`.

## Agent architecture (GNN-MT)

- `main.py`: the CLI entry point (`--train` or `--infer <mode>`). `CASE_FILES` maps each case to its `datasets/<case>/config.json` (Henshin units with typed node/value params), its metamodel `data/*.ecore` and its root class. `--hyperparams` is a space-separated `key=value` string parsed into `drl/main/hyperparams.py:Hyperparams`, which holds all defaults and validity checks. `server-executables/py_train_scripts.sh:run_training` prepends a baseline hyperparam string, and anything passed via `--hyperparams` overrides it.
- `drl/utils/pallete.py` ("Pallete", spelled that way): the vocabulary of node/edge types and rule actions, built from the config and metamodel. It is saved as `pallete.json` next to each checkpoint, and inference requires that file.
- `drl/env/`: the client side of the protocol. `batched_env.py` (`BatchedRemoteEnv`, vectorized over server envs and env groups), `pb_client.py` (persistent procbridge connection), `compact_obs.py` (decodes the compact graph observations), `time_feature.py` (horizon/time feature). `check_*` are parity and debug scripts.
- `drl/neural_model/gnn_predictor.py`: the actor-critic network. Graph encoder (`sage`/`gatv2`), autoregressive decoder (rule, then node parameters, `node_decoder=rnn`), action masking, and a value head (`bins` or `gaussian`). `early_stopping.py` holds the convergence criteria.
- `drl/main/`: `ppo.py` (training loop), `rollout.py` (collection, GAE, partial trajectories), `policy.py` (model config written next to checkpoints), `reward_norm.py`, `inference.py` (sampling modes, Pareto archive, periodic validation and the final test evaluation), `train_logging.py` (`train_log.jsonl`, tensorboard, optional W&B project `momot-rl`).
- Reward settings (`reward_objectives`, `reward_weights`, `reward_scalarization`, ... in `--hyperparams`) train on per-objective improvements, scaled per model and objective (`ObjectiveReward` in `reward_norm.py`), instead of the server reward; the server sends the objective vector in every reset and step info and `objective_names` in `getModelNames`. See `experiments/README.md` and `multi-objective-reward.md`. Domain terms: `GLOSSARY.md`.
- An FE (fitness evaluation) is one env step that returned a successor model. FE budgets (`--fes`) and convergence are counted in FEs.

## Experiments and evaluation

- `experiments/*.sh`: one script per research question (RQ1a encoder, RQ1b sensitivity, RQ1c masking, RQ1d training size, RQ1e gamma, RQ1f sampling, RQ2, RQ3). Each takes the case and calls `train_agent.sh` with every setting written out. Later scripts read earlier decisions from a `SEL` block at their top. `experiments/README.md` documents each RQ's outputs, the run-folder file layout (`best_model.pth`, `checkpoints.csv`, `final_eval/...`, `runtimes.json`, ...) and the analysis commands.
- `evaluation/scripts/`: analysis scripts (HV, rewards over FEs, rankings, runtimes, LaTeX tables). They share `analysis_common.py`, which the unit tests also import.
- `models/benchmark/<case>`: benchmark instances. `models/generated/` is gitignored.
