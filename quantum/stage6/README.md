# Stage 6 · When does sparse Viterbi save queries?

This experiment varies the number of viable predecessors competing for one intermediate destination. It separates an ideal query crossover from the cost of implementing a reversible score lookup. The final pooled comparison was studied in [Stage 5](../stage5/README.md). Here the last transition stays classical so that it cannot mask the effect of intermediate decisions.

## Run the experiment

Start with the NumPy setup in the [parent README](../README.md). From the `quantum` folder run

```sh
cd stage6
python -m unittest -v
python expectation.py --jobs 3
python sweep.py --jobs 4
python refine.py --jobs 3
python real.py --jobs 4
python synthetic.py
python decode.py --jobs 3
python pruning.py --jobs 3
python aggregate.py
python cost.py
```

All scripts use the same `output/` directory by default. Pass the same `--out` to each to use another directory. The full real census and synthetic propagation take the most work. Reduce the worker count for smaller machines. To inspect just the finite-budget calculation, run `expectation.py` and open `expected.csv` and `accuracy.csv`.

For OpenQASM programs representing individual predecessor comparisons, install the optional Qiskit dependencies in a Python 3.12 environment, then run

```sh
python -m pip install -r ../stage3/requirements-qiskit.txt
python cost.py --qasm
python aer_crosscheck.py
```

The exported OpenQASM 2 score and phase circuits use address wires in little-endian order with zeroed workspace. Each mapping gives the two input words and original candidate IDs. The phase programs use local incumbent zero. Aer checks one Grover iteration for the two filtered examples. No hardware job is submitted.

## Three different thresholds

Let n be the unpadded number of live candidates and D the next power of two. The exact classical reduction evaluates n scores. A phase query or measured check each costs one model query in the ideal comparison. The Stage 5 policy starts with one random check, schedules complete search rounds up to ceil(c √D), and charges one additional check if only invalid addresses were measured. Stable ties give every valid candidate a unique rank.

- **Mean saving** compares the expected number of completed queries, including the fallback, to n. At the inherited multiplier c = 16 it occurs for 252–256 and 356–1,024 within the solved range. The 251-candidate expectation is approximately 251.00001023.
- **Strict switch** uses search only if ceil(c √D) + 1 < n. The first eligible interval is 365–512. At 513 the width doubles and the bound equals the scan. Eligibility resumes at 514 and then continues. This is a sufficient test chosen by the controller.
- **Accuracy setting** finds the smallest integer budget whose conservative rank-failure probability is at most a target. With a 0.1% single-decision target the strict switch admits 100–128 and 141–1,024 in the solved range. The target is exploratory. A whole path makes many decisions.

## Finite-budget calculation

`expectation.py` conditions on incumbent rank r, remaining budget t and number of unsuccessful rounds since the last improvement. Rank zero is best. All invalid addresses share rank n. The round length j is uniform from zero to ceil(m)−1. An unsuccessful round multiplies m by 1.2 up to √D. An improvement resets it to one.

For a completed round, the probability of improving is sin²((2j+1) arcsin √(r/D)). On improvement, the new rank is uniform among 0 through r−1. Otherwise the incumbent rank is unchanged. If j+1 exceeds t the trajectory ends with t units unused. The implementation averages these branches for three quantities, the remaining budget, the probability of missing rank zero and the probability of never improving. The final average uses one initial address at each valid rank and D−n at the invalid rank. The fallback contributes a single query when no valid rank was measured. A fallback counts as a failure in the probability bound, even if evaluating the first live address recovers the best score.

This is a numerical evaluation of the full ideal search distribution through D = 1,024. It uses binary64 arithmetic. The tests compare it with an independent recursive calculation. The search rule follows the same [minimum-finding](https://arxiv.org/abs/quant-ph/9607014) and [unknown target count](https://arxiv.org/abs/quant-ph/9605034) methods as the earlier stages.

## Real and synthetic models

`real.py` reruns the ten original Stage 5 window censuses. The 144,307,724 intermediate comparisons reuse the same recording across lengths and load counts. For a separate sensitivity study it merges adjacent meter bins of width 0.1, 0.4, 1.6, 6.4 and 25.6 A and finally merges everything. Each width uses 33 evenly spaced eight-reading starts per model. A merged symbol has the union of the original positive emission supports. This sensitivity experiment counts support only. Transition probabilities and topology are held fixed. Even an uninformative reading cannot exceed the incoming degree of a state.

`synthetic.py` defines a balanced hidden Markov model with N states and K incoming and outgoing transitions per state. Offsets h from zero through K−1 connect state i to (i + 37h) modulo N, where N is a power of two. Independent exponential weights are normalized within each source. The initial distribution is also normalized. State i emits i modulo B, with B dividing N and K. Lower B means greater ambiguity. In this construction every observation retains N/B states, each with exactly K/B possible predecessors. A single bin is deliberately uninformative.

The structural grid has 175 combinations across N = 256 through 16,384, densities K/N from 1/16 to 1, and B in {1, 2, 4, 8, 16}. It projects query counts using the calibrated rank sweep. It does not instantiate 175 full matrices. The sensitivity table instead calculates the probability of switching for a uniform random K-subset of incoming states at a fixed compatible set size. This is a single-decision hypergeometric control.

`decode.py` instantiates 28 configurations, two separately seeded models each and 32 stochastic trajectories per model. The eight symbols are (0, 3, 13, 11, 6, 1, 7, 12) modulo B. Each of six intermediate transition layers can use search. The last transition is classical. The simulator applies the sampled rank to the actual scores of each trajectory and carries survivor costs and traceback pointers into later steps. Identical exact updates can be reused on the host. Query totals still charge every comparison. The three budgets share random trajectories. `target001` denotes 0.001 probability, or 0.1%. Aggregate switched savings use sums of queries over the eligible designs, weighted by classical work. The selected designs differ between policies.

`pruning.py` separately tests the Stage 4 dominance criterion within each destination. A candidate with a no-larger prefix and strictly smaller transition cost proves that the other candidate cannot win. All equal-score optima must survive. The filter requires classical processing.

## Files and interpretation

| File | What it measures |
|---|---|
| `expected.csv`, `boundaries.csv` | Finite-budget means and policy thresholds |
| `sweep.csv`, `refine.csv` | 16,384 trials per seed and size at six coupled budgets, plus 524,288 independent draws at each of eight boundary sizes |
| `accuracy.csv`, `accuracy_summary.csv` | Minimum budget by target, original eligibility and expected query savings |
| `real.csv`, `real/` | Frozen transition graph, emission sensitivity and census |
| `grid.csv`, `sensitivity.csv` | Balanced structural projections and irregular-support sensitivity |
| `paths.csv`, `policy_summary.csv` | Forced and switched path outcomes, and aggregates for selected designs |
| `pruning.csv` | Retained candidates and tied-optimum checks for every synthetic interior group |
| `cost.csv`, `aer.json` | Reversible costs, classical timings, independent circuit checks |

`error_upper95` in the simulation tables is a pointwise one-sided 95% binomial upper confidence limit obtained by inverting the binomial tail. It does not cover the whole sweep simultaneously. The exact distribution's `error_upper` is instead a conservative ideal probability including unresolved padding. Seeds 20261217 and 20261218 are used with separate experiment identifiers.

`cost.py` measures the first 60-predecessor comparison in the four-reading paper_15 census and one fixed synthetic destination at the fourth transition for each tested size. It executes a gate-derived trajectory, checks clean workspace, and estimates mean cost from 1,024 additional analytic trials with a threshold-specific circuit meter. The read fraction includes uncomputation. Each CX or CZ costs one CX equivalent and each CCX costs six. The estimates include diffusion and omit individual single-qubit gates, routing, error correction, feedback and readout.

CPU times are local medians over five batches, with input words already available. The compile column covers the first phase program. The direct scan and filtered scan include choosing the minimum. Under an ideal linear per-score cost, `phase_ceiling` is (n − mean checks) / mean phases. A phase would have to cost less than that many classical score evaluations even before setup. No elapsed-time advantage can be inferred from query savings alone.
