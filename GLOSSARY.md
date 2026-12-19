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

**Reward scale**:
The number an objective's improvements are divided by, so that objectives and instances of different magnitude are comparable.
_Avoid_: normalizer, reward statistics

**Instance scale**:
A reward scale kept separately for each training instance.
_Avoid_: model scale, per-model scale

**Pooled scale**:
A reward scale shared by all training instances.
_Avoid_: global scale

**Size-bin scale**:
A reward scale shared by a group of training instances of similar size.
_Avoid_: group scale, bucket scale

### Budget

**Fitness evaluation (FE)**:
One step that returned a successor model; failed transformations and the initial model count zero.

**From-scratch run**:
A run that trains a new policy on the target instance alone, within that instance's FE budget; its training archive is the result.

**Pretrained policy**:
A policy trained on a training set and afterwards only sampled on instances it has not seen.

**Sampling budget**:
The FEs a pretrained policy may spend sampling one instance.

**Break-even analysis**:
Counting a pretrained policy's one-off training FEs plus the sampling FEs it needs per instance to reach another algorithm's result, against the FEs that algorithm spends per instance, to find after how many instances pretraining pays off.

**Break-even point (S\*)**:
The sampling FEs at which the interquartile mean over seeds of a pretrained policy's sampling-archive hypervolume first reaches the interquartile mean of another algorithm's hypervolume at that algorithm's full budget on the same instance.

### Instances

**Instance**:
An input model of a case that episodes start from.
_Avoid_: model (on its own; it also means the network), problem

**Benchmark instance**:
An instance of a case's published benchmark set, such as CRA_80; never trained or validated on.

**Training set, validation set, test set**:
Disjoint sets of generated instances, all disjoint from the benchmark instances: the policy learns on the training set and the test set reports the result of the final policy. A validation set, where a run has one, scores the policy during training.

**Range policy**:
A pretrained policy whose training set spans a range of instance sizes that covers several benchmark instances.

**Matched policy**:
A pretrained policy whose training set resembles one benchmark instance in size and characteristics; it is sampled only on that benchmark instance.
_Avoid_: size-specific policy, specialist

### Selection

**Archive**:
The non-dominated solutions found on one instance by a run, a validation phase or a sampling.
_Avoid_: Pareto front (reserved for the true optimum)

**Training archive**:
The archive of all solutions the training envs reached during a run, up to a given FE count.
_Avoid_: running solutions

**Sampling archive**:
The archive of all solutions a pretrained policy found while sampling one instance, up to a given FE count.

**Trade-off plane**:
The two conflicting objectives of a case, without solution length: Cohesion and Coupling for CRA, the customer-importance and sprint-effort deviations for SP.

**Validation phase**:
A pause in training in which the current policy samples a fixed number of episodes on each validation instance, without changing training.

**Validation archive**:
The archive of one validation phase on one validation instance.

**Selection metric**:
The number, computed at every validation phase, that picks the best policy and decides when training stops early.

**Final policy**:
The policy after a run's last update; the policy the run delivers.

**Best policy**:
The checkpoint with the best selection metric of a run, in a run that has a validation set.
_Avoid_: best model
