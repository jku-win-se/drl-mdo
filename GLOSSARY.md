# DRL-MDO

Model-driven optimization where a learned policy picks transformation rule calls on a model, guided by objectives and constraints of the case.

## Language

### Rewards

**Objective vector**:
The values of a case's objectives for one model state, each in minimized form (maximized objectives negated), in the order of the solution files.
_Avoid_: fitness, fitness values

**Server reward**:
The scalar reward the environment returns for a step, derived from the case's aggregated fitness; the reward used when no reward setting is given.
_Avoid_: current reward, default reward

**Server-reward run**:
A training run without a reward setting, so the agent learns from the server reward; the baseline against which reward settings are compared.

**Reward mode**:
How the server reward is formed from fitness changes: gated (objectives count only while feasible) or potential (difference of a potential over objectives and constraint violation).

**Reward setting**:
The combination of objectives, either weights or a preference distribution, and scalarization that turns per-objective improvements into the scalar reward the agent is trained on.
_Avoid_: reward mode, reward config

**Weights**:
The fixed share each objective of a reward setting gets, summing to 1.
_Avoid_: preference (reserved for weights drawn per episode)

**Preference**:
A weight vector drawn at the start of an episode; for that episode it weights the reward and is an input of the policy.
_Avoid_: weights (reserved for fixed shares), w (in prose)

**Preference distribution**:
The distribution a reward setting draws its preferences from, such as a grid of preferences with a fixed share of episodes on the one-objective preferences.

**Conditioned policy**:
A policy that takes a preference as input, trained under a preference distribution, so that one policy covers the whole trade-off.
_Avoid_: preference-conditioned model, universal policy

**Preference sweep**:
Running a conditioned policy on a model once per preference of a fixed set, giving one archive per preference and their union.
A sweep point (0.5, 0.5) is not a sum 0.5/0.5 run: same weighting, different policy.

**Improvement**:
The decrease of an objective's minimized value over one step; positive means better.
_Avoid_: delta, gain

**Episode improvement**:
The sum of an objective's improvements since the start of the episode.
_Avoid_: gain, accumulated gain

### Budget

**Fitness evaluation (FE)**:
One step that returned a successor model; failed transformations and the initial model count zero.
