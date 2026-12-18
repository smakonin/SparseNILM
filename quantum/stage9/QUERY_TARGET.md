# What would it take to save one quarter of the work?

This is a separate question asked after the common-error experiment.
Use the actual list-size distributions of the 52-day AMPds and R1Hz
fits. Each occurrence of a reading pair incurs a fresh decision. The
alternative with caching counts a distinct pair only once within each
fitted model. The two sets of weights answer different questions.

## Reproduce the projection

From the extracted Online Resource 1, work in `quantum/stage9`.
The first command uses only the standard Python library.

```sh
python query_target9.py
```

Read the results in `output/query_target`. The archived counterparts are
in `evidence/query_target`.

* `projection.csv` charges the complete budget plus a possible fallback.
  The `factor_squared`, `exact_price` and `exact_saving` fields are
  rational numbers. The primary denominator counts all live entries that
  the reference scan would evaluate across all decisions, including those
  for which a search would be more expensive.
* `boundaries.csv` gives the largest feasible budget factor and the
  maximum effective price per phase or check at factor 21, for a target
  saving of 25%. The setup charge is paid only for a search. It is in
  units of the cost of one classical score. The final columns use zero
  setup and identify when the last eligible list becomes a scan.
* `growth.csv` keeps the multiplicity of each decision and multiplies
  its candidate count by one, two, three or four where the original list
  had at least two entries. The padded address size is recomputed. These
  are hypothetical sizes. No new scores, appliances or homes were observed.

For n candidates and D padded addresses, let B be the ceiling of F times
the square root of D. An empty or single-entry list costs n. Otherwise
charge the smaller of n and s + rho (B + 1), with setup s and effective
price rho. Sum costs before dividing by the full scan cost. With a fixed
price, the allowance changes only when F crosses an integer divided by
the square root of D. Squaring these endpoints gives rational comparisons
and avoids a floating-point rounding decision. With a fixed factor, the
total saving is a continuous piecewise-linear function of price. The
active set changes at (n − s)/(B + 1).

At zero setup and unit price, F = 10.5 gives 25.11% on AMPds and 31.18%
on R1Hz. Using F = 11.75 on R1Hz gives 25.13%. The exact largest factors
are 10.5 and the square root of 17689/128. Values slightly above a step
can miss the target even if the rounded percentage looks like 25%.
At F = 21, a list with 898 entries is the first to save at least a quarter
on its own. The largest matched lists have 827 and 693 entries. Prices
of 1.25 or greater remove every opportunity for a search on these fits.

## Check the effect on errors and estimated loads

Changing the budget or price changes which lists are searched. Recreate
the newly eligible lists from the saved models and observations. Use a
local C++17 compiler and NumPy as in [the replay guide](LARGE_REPLAY.md).

```sh
python query_target9.py --errors --jobs 4
python query_current9.py --jobs 4
python query_target9.py --errors --out output/query_repeat --jobs 4 --period-mult 192 --bits 46
python query_current9.py --out output/query_repeat --jobs 4 --period-mult 192 --bits 46
```

* `errors.csv` gives the expected numbers of wrong addresses and changed
  destinations under the ideal finite search. Recompute both limits from
  fixed 21 at factor 20 on each newly selected set. Compare the proposed
  budget and factor 21 with those limits. Direct scans of other lists
  return the complete 21-bit key. These limits are specific to the
  selected set. They cannot be carried over from a different set.
* `current.csv` evaluates the two-bit adaptive start. Compare a common
  factor of 10.5 and the separate 11.75 case on R1Hz with a scan of all
  21-bit keys. Each factor-21 row repeats the search on the indicated
  smaller-budget selection without further filtering.

The submeter readings enter only the offline accuracy calculation. For
each stored reading pair, group the actual times at which it occurs. For
every possible terminal rank, sum the changes in absolute estimation
error over those times and all fitted loads relative to the optimal
integer address. Replace the terminal state-change indicator by this
signed sum, with unit list weight to avoid counting occurrences twice.
Use the same probability calculation, including the fallback to original
address zero. The sign of this change can vary. The expectation is a
linear combination because the measured-current denominator is fixed.
We separately calculate the expected absolute distance of the predictions
from those of the scan. The triangle inequality gives an upper bound on
the magnitude of the change in pooled disaggregation accuracy.

All readings and absolute errors are accumulated in tenths of an ampere.
The pooled percentage divides the sum of the errors across model decisions
and loads by twice the sum of measured current across the same predictions.
The column `delta_accuracy_pp` gives the change in percentage points,
including errors that offset one another. The column `absolute_bound_pp`
uses the absolute prediction distance. This is an expectation conditional
on the measured inputs. It says little about a particular appliance or a
new household.

The effect of shortening a search on the two verification errors is
distinct from its effect on the current estimates. A small pooled change
cannot be used as evidence that the two original error limits are met.
A saving in this cost model is a projection, with no measured conversion
from reversible lookup, feedback or verification to classical scoring
time. No circuit is submitted to a processor by any of these commands.

## Original and forward workloads

Recompute these counts using NumPy and the fitted models.

```sh
python query_workloads9.py
```

The files `list_sizes.csv` and `workloads.csv` give counts for every fit and
separate totals for each group. The two sets of 52-day fits retain only
metered channels. The other three groups use the original load definitions.
Groups overlap. Do not add them together to estimate performance on a
new population.

At factor 21, zero setup and unit price, 94,425 calls in the original ten
models qualify. A scan needs 198,303,476 scores. The hybrid allows
95,180,232 phase calls and checks, including a potential fallback for
each search, plus 43,765,287 direct scores. This gives 29.93% projected
saving, or 27.55% if both sides cache each identical pair within a model.
The largest effective prices that would retain 25% are approximately
1.106 and 1.053. Charging twice as much leaves 0.29% and 0.21%. Changing
the price can change the selected set. These price limits describe cost.
The large-list replay recomputes the two errors for the unit-price selection.

### How many quantum invocations would be needed?

Run the first command after generating the workload counts. Add the second
command once the integer and alternative numerical runs for the original
models have finished.

```sh
python query_selection9.py
python query_selection9.py --errors --jobs 4
```
For each decision subtract the full factor-21 allowance, including the
possible fallback, from the list length. Sort the positive differences
in decreasing order. With a fixed number of calls, replacing any chosen
difference by a larger unchosen one never reduces the saving. Thus the
first prefix to reach one quarter of the full score count gives the
smallest possible number of calls under this additive cost assumption.
For the cached case, the unit is a distinct model and reading pair.

The `selection.csv` file gives the minimum, the saving with one fewer
call and the result of including all ties at the last difference. Using
every tied call avoids making a different choice for identical lengths.
It was the latter choice that we checked for errors on the original ten
models with a fresh search at each selected occurrence. On these data,
52,843 differences exceed 590. Of the 965 occurrences saving exactly
590, the first 144 suffice to bring the total to 25%. This gives a minimum
of 52,987 searches. Including all ties uses 53,808 and saves 25.24%.

The calculation of `selection_errors.csv` recomputes both limits for the
selected calls. At 2,048 padded addresses we use the two inversion periods
128 and 192 times the square root of the address count, rounded up to the
next even integer, with alias weights 2^-44 and 2^-46. At 4,096 addresses,
every list qualifies. The program uses the original and alternate complete
width results there. The setting column identifies the multiplier on the
partially selected width. The other widths have no selected calls. The mass and fallback columns
are raw numerical diagnostics. The shorter inversion can produce a tiny
negative residual when the actual fallback probability is near zero.
Treat it as roundoff. The mass includes the known positive alias described
in the appendix. The two error estimates agree on both decisions.
This test concerned the all-ties choice for fresh searches only. Costs
for the split tie and cached rules do not imply the same error result.
The cutoff is specific to the observed list lengths. It was selected
after the main experiment and is not a recommendation for a new home.

### A classical alternative that uses the same bound

Read the first full score on a nonempty list. Check both truncated terms
of each later entry against the running minimum at two fractional bits.
Only a passing entry needs a full read. Every strict improvement must
pass, and the earliest address wins ties. The program uses a vectorized
prefix minimum to count these tests offline and checks every output
against direct evaluation.

Fix the choice of searches made at factor 21 and unit price. Charge one
unit to a target read, gamma to a preliminary test, and one unit to a
quantum query. Use the same screened classical procedure on the remaining
lists for both methods. With R reads and C checks in the entire classical
calculation, r and c on the selected lists, and Q allowed search units,
the fractional saving over screened classical work is

    (r + gamma c - Q) / (R + gamma C).

The price at equality is (Q - r) / c if c is positive. For a saving of
one quarter, gamma must be at least (4(Q - r) + R) / (4c - C) when the
denominator is positive. The column is blank otherwise. On the ten original
models, without caching, these thresholds are 0.611 and 0.904 to three
decimal places. At gamma = 0.5 this choice of searches costs 16.98% more
than the screened classical procedure. This is a sensitivity to assumed
prices, not an optimization of which lists to search at every price.

### Timing the classical procedures

Run this separately after the CPU-intensive probability calculations.

```sh
python classical_screen9.py
```

The four single-threaded C++17 procedures operate on prepared arrays.
They add two 32-bit words directly, compute a two-bit bound on the fly,
read a stored 16-bit bound before adding any necessary full words, or
read a stored exact 32-bit sum. Every candidate value fits its indicated
storage type. All procedures return the first address attaining the
minimum integer score. Each call checks the complete output against a
separate NumPy reference outside the timed region.

The fresh evaluation follows the recorded order. The cached evaluation
visits each distinct pair once, in order of first occurrence. List
construction, precomputation, finding the list number, cache retrieval
and loading files are excluded. Sixteen timed calls per method, order
and model follow four warm-up calls. Each of four blocks uses a balanced
order of the four methods with a fixed random permutation of its rows.
Each method occurs once in every position per block. Each ordered pair
of different methods occurs once in adjacent positions per block.
Add the medians for the individual models. The raw nanosecond times,
summaries and compiler settings accompany the paper. A second execution
on the same host is under `evidence/query_target/timing_repeat`. The first
used a Python 3.12 driver and the repeat used Python 3.15. Both drivers
invoke the same compiled C++ kernels. These measurements
concern classical code only. They do not identify either a hardware
price per quantum query or a unique value for gamma.

The alternate inversion runs are archived as `repeat_errors.csv` and
`repeat_current.csv`. The quick check recalculates the exact savings and
price conditions, checks both numerical settings and recomputes the
classical medians. The full runs regenerate outputs from the inputs.
