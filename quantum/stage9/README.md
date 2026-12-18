# Stage 9 · Adaptive-precision quantum sparse Viterbi algorithm (AP-QSVA)

How much of each probability term must a quantum circuit read? We start
with a cheap comparison and increase precision when a measured candidate
passes the comparison but loses verification. The incumbent retains its
target score throughout. The circuit can never discard a true improvement
to that integer score. A finite search can still fail to measure one.

## Check the paper from Online Resource 1

For the [simulator tests](#run-locally) and [IBM Fez feedback replay](#check-measurement-driven-feedback-on-ibm-fez), use this checkout directly. The full paper audit requires the derived evidence in Online Resource 1 (`ESM_1.zip`). The GitHub source ZIP is a different file.

Extract the complete supplement into a separate directory. From the directory containing its `SOURCE.txt`, run

```sh
python quantum/stage9/paper_checks9.py
```

The audit uses the Python standard library. It verifies 431 file checksums, checks 544 fields across all 15 tables and checks the plotted values in Figures 3, 5 and 7. Leave the extracted files unchanged. The public copy omits IBM job identifiers and updates the checksum of the edited feedback protocol. Circuit files and measurement counts are unchanged.

To run the same audit from this checkout, start in `quantum/stage9/` and point `--stage` to the extracted supplement. To reproduce Table 15 alone, pass the original ZIP to the second command. Replace both example paths with your own.

```sh
python paper_checks9.py --stage /path/to/extracted/quantum/stage9
python check_precision.py /path/to/ESM_1.zip > reproduced.csv
```

Compare `reproduced.csv` with `quantum/stage9/evidence/decisions.csv` in the supplement. Of 78 workload and policy combinations, the four rows with `address_only_changes_choice=1` give Table 15. In each case, checking the address alone accepts a smaller budget than checking both the address and the destination. Neither adaptive starting precision changes. A blank factor means no tested factor through 80 met that limit.

See [repeating the large-list experiment](LARGE_REPLAY.md) for the two
error limits, a short R1Hz example and the full numerical reproduction.
A C++17 compiler is needed for the large-list solver. The existing simulator
and the quick check do not need a compiler.

## Results

These are ideal search simulations with reversible gate accounting. We trained
separate models on AMPds Release 1 and R1Hz. Each seed repeats the same
model decisions. Two small circuit experiments ran on IBM Fez.

| Pair workload | Decisions per seed | Seeds | CX equivalents saved vs fixed 21 | Additional joint changes vs exact 21 | Changes vs original float per seed |
|---|---:|---:|---:|---:|---:|
| Ten original models | 310,400 | 4 | 36.84% | 0 | 0 |
| Three forward weeks | 151,200 | 2 | 38.22% | 0 | 5 |
| Separate reserved week | 50,400 | 2 | 37.75% | 0 | 0 |
| R1Hz, 52 days of training | 50,400 | 2 | 38.47% | 0 | 2 |
| AMPds, four 52-day fits at matching counts | 201,600 | 2 | 38.79% | 0 | 11 |

These results use a matched budget multiplier of 20 and the sequence
2 → 4 → 8 → 12 → 21 fractional bits. The original plan used 4 → 8 → 12 → 21
with multiplier 16. Both that method and fixed 21 missed some decisions.
The larger budget and 2-bit start were follow-up choices. See the
[protocol](PROTOCOL.md) and [validation notes](VALIDATION.md).

* Holding the bound at 2 bits and verifying at 21 introduced 49 extra
  joint changes across the two forward runs. Holding at 7 was the cheapest
  tested constant bound with zero such changes on these weeks. The adaptive
  controller used 12.49% fewer CX equivalents than that comparison.
* The five changes per forward seed came from the 21-bit encoding. The
  largest disaggregation accuracy drop was 0.0043 percentage points pooled
  and 0.261 points on a single channel. A diagnostic floating-point rescan
  whenever a trajectory reached 21 bits removed all five differences in
  each run but added 403,805 raw edge evaluations across both runs. The
  reserved block had no such changes to correct.
* All 330 sampled eight-reading paths matched the 24-bit exhaustive decoder
  despite four missed predecessor addresses. For separate pooled-terminal
  searches the count fell 32.45% vs fixed 16 with no changed paths among
  44,291 supported windows. Classical interior work remains part of that test.
* Reversible reads and their inverses consumed 98.8% of the adaptive cost
  on the ten original models. Peak width stayed at 106 logical qubits.
  Classical verification reads rose by 3.25%. No speedup over classical
  SparseNILM has been demonstrated.

## Run locally

From the parent quantum directory follow the [NumPy setup](../README.md).
Use Python 3.12 or newer. The core tests also ran on Python 3.15. The scripts
below never submit circuits. Use a single worker on memory-constrained hosts.

```sh
cd stage9
python -m unittest -v
python gates9.py
python trials9.py --jobs 4
python trials9.py --robust --jobs 4
python paths9.py --jobs 3
```

Use one of the following two ways to prepare the remaining inputs. In a
full repository checkout the first option retrains the models from
`datasets/AMPdsR1_1min_A.csv` and checks the recording digest.

```sh
python forward9.py --train --jobs 4
python forward9.py --reserved --train --jobs 3 --out output/reserved
```

In the companion ZIP the alternative below copies frozen inputs from the
evidence directory. It leaves the archived results intact.

```sh
python forward9.py --inputs evidence --jobs 4
python forward9.py --reserved --inputs evidence/reserved --jobs 3 --out output/reserved
```

Then run the preloaded CPU baseline on an idle machine and audit all outputs.

```sh
python classic9.py
python audit9.py
```

The audit writes `output/summary.json`. In an extracted ZIP you can also run
`python audit9.py --out evidence` immediately to rebuild the archived summary.
Execution times vary. The two seed sets, actual rounding sequence and
threshold rules are part of the experiment. Unsupported observations keep
the original zero-state convention and singletons bypass the controller.

## Exact risk for lists with four live entries

A finite set of simulations can miss rare errors. Count every four-entry
list in the original ten workloads and propagate its final rank
probabilities with rational arithmetic. The inputs are the frozen
models in this repository. The second command checks the results by
propagating measurement probabilities forward on individual addresses.

```sh
python exact4.py
python verify_exact4.py
```

The scripts use `output/` by default. To check the supplied CSVs directly
in the companion ZIP, run `python verify_exact4.py --out evidence`.
The two files are `exact4.csv` for totals and `exact4_lists.csv` for
individual lists. There are 349 distinct model and observation pairs,
five policies and two budgets, giving 3,490 checks. One pass contains
22,683 decisions of this size. With the budget multiplier at 20, the
expected numbers of changed destination states relative to the exhaustive
21-bit scan are 0.1163 for fixed 21, 0.2421 for adaptive from 2 and
2.7895 for hold 2. These expectations concern ideal search randomness
on this subset. They do not measure household variability, processor
noise or the risk on larger lists.

## Compare gate costs at the same error ceilings

Run the following after `python exact4.py`, or point `--reference` to
`evidence/exact4.csv` when using the companion archive.

```sh
python matched4.py --reference output/exact4.csv --check-circuits
python verify_matched4.py --out output
```

The first command computes expected address misses, state changes, CX
equivalents, phase calls and full-precision reads. It counts work after
reaching the best address. A measurement can still cause a precision
increase when the incumbent is already optimal. The optional circuit check
rebuilds all 12,564 phase costs, including each incumbent and precision.
The second command works backwards using signed amplitudes at the actual
addresses. It checks all five totals at 80 integer factors for each of
13 policies and tests the sensitivity to allowing odd budgets.

`matched4_curve.csv` contains rational values and their decimal equivalents.
`matched4.csv` gives the smallest qualifying integer factor for each policy.
Both expected error totals must be at most those of fixed 21 at factor 20.
These are ceilings over the 22,683 four-entry searches, not per-list
guarantees. We set one factor per policy for the whole subset. Adaptive
from 2 met both ceilings at factor 22. Its expected CX count was 6.78%
below the next lowest, holding at 2 with a reset at factor 24. Relative
to fixed 21 it used 67.79% fewer CX equivalents but 9.48% more classical
reads. For the crossover analysis a four-entry list is scanned directly.

## What happened on the larger lists?

We froze the set with more live entries than the factor-20 search budget
plus one. Each method then used one integer factor per group to meet
both error limits of fixed 21 at factor 20. The numbers below are
numerical expectations under ideal search randomness for one pass.
The two 52-day fits have the same load counts and different models.

| Fit | Searches | Fixed 21 factor | Adaptive factor | CX saved vs fixed 21 | CX saved vs adaptive from 4 | Extra target reads vs fixed 21 |
|---|---:|---:|---:|---:|---:|---:|
| AMPds | 6,360 | 20 | 21 | 33.37% | 4.83% | 6.42% |
| R1Hz | 3,534 | 20 | 21 | 34.17% | 4.95% | 6.33% |

The two-bit start exceeded both error limits at the common factor of 20.
The adaptive four-bit start was the next cheapest of the thirteen methods.
Trying all 4,317 attainable pairs of budgets narrowed the saving over that
alternative to 2.80% and 3.34%. With the stricter factor-21 size test,
3,412 AMPds and 2,687 R1Hz searches were still eligible. The two methods
met the common error limits on that smaller comparison and the savings
relative to fixed 21 were 33.32% and 34.41%.

For a separate check we let the host add both terms before search. This
removes the need for a reversible adder. With the sum available to every
method the two-bit start again used the fewest estimated CX equivalents
under both limits. At integer factors it saved 26.14% on AMPds and 26.45%
on R1Hz relative to fixed 21 and 4.59% and 4.71% relative to starting at
four bits. We excluded the initial work of adding every pair of terms.
A classical decoder could track the minimum on this same pass. See the
[stored-sum check](LARGE_REPLAY.md#what-if-the-score-has-already-been-calculated)
for the implementation, a numerical sensitivity and its direct check.

The [analysis plan](LARGE_LISTS.md) identifies the original choices.
The [replay notes](LARGE_REPLAY.md) distinguish the additional sensitivities.
These figures compare estimated circuit costs under aggregate error
limits. Estimating a decoding speedup would require different evidence.

## What would give a projected saving of 25%?

The [quarter-saving calculation](QUERY_TARGET.md) solves for the budget
or price needed to save a quarter of the work in the idealized query
model. It recomputes the effect on errors for the newly selected lists
and separates this projection from the gate comparisons above.

## Read the evidence

* The first pass writes pairs, loads, levels, misses and hybrid CSV files.
  The robust prefix denotes a four-seed comparison. In those tables the
  plus prefix denotes factor 20. Other rows retain factor 16. The robust
  hybrid mask always uses factor 20 for all policies.
* The forward CSV files separate integer encoding changes from search
  changes. A state difference can occur for either reason. The per-load
  rows include the floating baseline, with seed zero. An empty disaggregation
  ratio indicates zero observed current. Guard rows charge both the original
  quantum work and extra classical scans. The reserved folder contains the
  77-day fit and subsequent test, separate from the three 84-day fits.
* Paths use a 24-bit target for adaptive methods. The interior experiment
  propagates its own survivors and solves the terminal step classically.
  The terminal experiment uses classical interiors and searches a pooled
  final list only if the capped query count plus one is less than its length.
  See `paths.csv` and `path_loads.csv`.
* CX equivalents count CX and CZ once and CCX six times. The count includes
  inverse reads, arithmetic, incumbent exclusion and diffusion. A check
  consumes one budget unit and may require one classical target read.
  The simulator alone accesses sorted ranks and marked counts. Classical
  list preparation, compiling a threshold, routing and feedback latency are
  outside the logical gate count.

## Replay the fixed IBM comparisons without an account

The [pilot plan](pilot/hardware/plan.md), [counts](pilot/hardware/counts.csv),
routed OpenQASM and logical circuits are frozen. No service client or cloud
credentials are needed. The following optional steps used Python 3.12.

```sh
python -m pip install qiskit==2.5.2 qiskit-aer==0.17.2 qiskit-ibm-runtime==0.49.0
python replay9.py
python gates9.py --qasm
python fez9.py --out output/fez
```

The first script checks every recorded probability, Wilson interval, model
operand, threshold transition and ideal routed distribution. The second
exports general arithmetic circuits and runs noiseless Aer checks. The
third runs local noisy simulations using the FakeFez snapshot dated
2025-02-26. These simulations cannot reproduce physical noise exactly.

On Fez we ran one job of 12 circuits with 2,048 shots each. The three-qubit
specialization amplified a known losing challenger at two bits. At four
bits the predicate excluded it. Counts changed from 1,889 to 495 for
3.9 → 4.2 A and from 1,836 to 578 for 4.3 → 4.1 A. The two thresholds
were both prepared in advance. This first job did not implement feedback. The second experiment below used measurements to control later gates.

## Check measurement-driven feedback on IBM Fez

See the [protocol](pilot/feedback/PLAN.md), [eight-circuit results](pilot/feedback/summary.csv)
and [joint counts](pilot/feedback/joint.json). This experiment began after
the fixed comparisons above. It uses two deliberately selected four-entry
lists, from the original two-load and the held-out 19-load models. On
each list, one candidate improves the incumbent and another passes the
two-bit bound but loses at the 21-bit target.

The first two search powers are zero for the specified random draws.
Four mid-circuit measurements give the two addresses. Their bits
control the third comparison and two flags that record a change of
incumbent and a rise in precision. The 21-bit decisions are compiled
for these known lists. The processor does not load a full HMM. An
earlier 128-block compilation exceeded the control register capacity
and returned no shots. The revised implementation uses 20 conditional
blocks across eight circuits. We kept all 16,384 shots.

| First conflict and no intervening improvement | 2 loads | 19 loads |
|---|---:|---:|
| Correct adaptive promotion flag alone | 375/378 | 405/406 |
| Better third address with adaptation | 325/378 | 357/406 |
| Better third address holding at 2 bits | 89/398 | 102/415 |

For a first-draw improvement, 528/530 and 526/534 shots returned
the correct flags. For an initial conflict followed by an improvement,
117/119 and 124/127 returned both flags. Third addresses are proposals.
These counts are specific to the two circuits and histories tested.

Run the first check with NumPy alone. The second uses the optional
Qiskit environment above. It also checks the QPY file and measurement
ordering for every history. Neither command requires a cloud account.

```sh
python feedback_audit.py --out pilot/feedback
python feedback_audit.py --out pilot/feedback --circuits
```

The matrix for each circuit has 16 history rows and 16 result columns.
The history is the first address plus four times the second address.
The column is the third address plus four times the improvement flag
plus eight times the promotion flag. See [run.json](pilot/feedback/run.json) for circuit order.
A conditional rate uses all shots in its specified history group,
including any incorrect result flags.

## How many transitions compete and how close are their scores?

The following analyses are retrospective. They do not change the controller.
Use the companion archive from the paper for the saved input and fan-in
files. In a full checkout, substitute your Stage 9 output directory for
`evidence` and `../stage6/output/real` for `evidence/fan_in` after running
the earlier studies. The program reads the original forward and reserved
folders, including the 21-bit runs.

```sh
python scaling9.py --evidence evidence --fan-in evidence/fan_in --out output
python ambiguity9.py --evidence evidence --out output --jobs 2
python ambiguity9.py --out output --summarize
```

* `scaling.csv` reports the number of live transitions and projected
  savings relative to scanning them. The hybrid rule charges the full
  search budget and a possible fallback. Both methods can reuse identical
  pairs in the cached comparison. A query is not a unit of elapsed time.
* `ambiguity.csv` gives frequency-weighted predictions for the first
  promotion from each indicated starting precision without a budget
  limit. The rows labelled `all` pool address widths. Divide cumulative
  probabilities by the corresponding call count. Use `--theory-only`
  to skip the finite replay.
* `timing_of_first_promotion.csv` records when the first precision increase
  occurred relative to the first optimal incumbent. The diagnostic uses
  the original seeds and compares phase, check, read, fallback, promotion
  and gate counts with the archived values. The optimum is available only
  to the diagnostic. The controller has no signal that it has been reached.
  For the two-bit start, `outside` counts runs where the second smallest
  target cost exceeds the best by more than `2 * 2**(21-2) - 2`.
  `before_outside` counts first increases in those runs before reaching
  the optimum. They involve two suboptimal addresses. A first increase
  after reaching an optimum with this gap is impossible. The replay
  checks this condition. The `eligible` counts restrict the corresponding
  columns to lists where the full factor-20 budget plus one is less than
  the live list length. The restriction is for analysis only. When pooling
  results, sum counts before taking ratios. Seeds repeat decisions in the
  same household.

## Reproduce the second household

Use the [recorded household protocol](HOUSEHOLD.md). R1Hz supplies one
aggregate and 18 logical targets, including the combined dryer channel.
The 59 elapsed days start on 13 September 2017 at 07:00 UTC. We exclude
four inserted seconds and use every minute. Five models use the first
52 days for training and the next seven for testing. The AMPds duration
controls use the same five counts and a separate 19-load fit. Some
channels represent mixed circuits.

For the companion archive, run these commands in `quantum/stage9` with
NumPy installed. Use an empty output directory.

```sh
for home in r1hz ampds52
do
    python replicate9.py --inputs "evidence/households/$home" --out "output/$home" --jobs 3
    python audit_household9.py --inputs "output/$home" --out "output/$home" --jobs 3
    python summarize_household9.py --inputs "output/$home" --out "output/$home"
done
```

The independent check invokes the repository's original sparse decoder on
every distinct pair in each model. Compare the generated CSVs with the
corresponding archived files. `summary.csv` separates the five matching
channel counts from the original AMPds combination including its residual.
`address_misses.csv` records each departure from the integer winner.
`encoding_changes.csv` isolates differences introduced by rounding the
probability terms. In `omissions.csv`, a 24-hour interval excludes any
pair with either reading in it. Its rows overlap and are not independent
replicates.

To retrain from source, obtain the recovered R1Hz current file described
by [Makonin, Agron and Palmer (2026)](https://doi.org/10.1109/IEEEDATA.2026.3746420).
Use `current.csv` with the checksum in the protocol. The first command
checks the complete file before reading the selected interval. Replace
the example paths with the corresponding local files.

```sh
python r1hz_minutes.py /path/to/current.csv --out output/minutes
python train_household9.py --r1hz output/minutes --out output/fit-r1hz
python train_household9.py --ampds /path/to/AMPdsR1_1min_A.csv --out output/fit-ampds --jobs 3
```

Then use each fitted directory as the input to `replicate9.py` and run
the two checks above. No IBM account is involved.

On the R1Hz week the two-bit adaptive start used 38.47% fewer estimated
CX equivalents than fixed 21 and 12.09% fewer than holding the bound at
seven bits. The two-bit adaptive start and fixed 21 selected the same
integer winner in all 99,112 searches. A 6.3 to 6.1 A pair occurred
twice. The leading floating-point scores tied and integer encoding changed
the selected state. Holding at seven bits also missed a tie by address
once. Treat these as different error sources. This study tests a second
dwelling after local training. It does not measure generalization of
one trained model to another dwelling.
