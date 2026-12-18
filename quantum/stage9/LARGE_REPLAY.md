# Repeating the comparison on large candidate lists

The [analysis plan](LARGE_LISTS.md) was saved before evaluating the large
lists. The measurements, fitted models and four-entry calculation already
existed. The experiment uses those same test periods. Later checks vary the
reference factor, the factor grid, the price of a read and the set of lists
that would still qualify. Keep these checks separate from the main result.

## Start with the saved evidence

Extract Online Resource 1. From the directory containing `SOURCE.txt`, run

```sh
python3 quantum/stage9/paper_checks9.py
```

Use Python 3.12 or 3.15 with its standard library. Leave optimization off.
The program reads the full archive checksums, the values extracted from
the LaTeX file and the corresponding experiment records. A discrepancy
stops the check. This verifies the numerical reporting, the budget choices
and the consistency of the supplied records. To regenerate the records from
the derived inputs, use the commands below. You do not need access to a
Git repository, IBM account, network service or raw one-second file.

## Repeat one comparison

Work in `quantum/stage9` of the extracted archive. The following commands
assume the Python interpreter with NumPy installed is named `python`.
The calculations use a C++17 compiler with a Unix-style driver, such as
`c++` or `clang++`. Set the environment variable `CXX` to the path of
the compiler if needed. Compilation uses the local source in
`large_law.cpp`. The programs do not download or install dependencies.

The R1Hz test needs about 13 MiB for the input panels. Run it first.
The first three commands reproduce the main integer comparison. They
write only under `output/large/` by default.

```sh
python large_inputs9.py --groups r1hz
python large_law9.py --groups r1hz --jobs 4
python large_tables9.py --groups r1hz --skip-dense
```

Read `output/large/report/summary.csv`, grid `integer`, reference 20.
Check that 269 different model and reading pairs give 3,534 decisions.
The fixed and adaptive budget factors should be 20 and 21. Expect a
34.17% reduction in CX equivalents and 6.33% more full-precision reads.
The next cheapest method starts at four bits.

To include both households and the sensitivity analysis, run

```sh
python large_inputs9.py --groups r1hz ampds52
python large_law9.py --groups r1hz ampds52 --jobs 4 --resume
python large_sensitivity9.py --groups r1hz ampds52 --jobs 4
python large_tables9.py --groups r1hz ampds52
python large_robustness9.py --groups r1hz ampds52 --jobs 4
python verify_budget_vectors9.py --groups ampds52 r1hz --jobs 4
```

Use a clean output directory if the source, models, compiler, numerical
settings or inputs have changed. Use `--resume` only for the same calculation.
It skips completed width and policy files. The two analyses share the
same models but use different transform lengths and radii. They write to
`coefficients/` and `dense/` under the output directory.

## Recalculate all five sets of models

Allow several hours for the full computation, depending on the CPU and
memory bandwidth. The temporary input panels alone occupy about 3.2 GiB.
Use a local disk with at least 5 GiB free and enough RAM for the largest
memory-mapped panel and the active search data. Each process handles
one size and policy at a time. Lower `--jobs` on a shared machine.
These offline resources do not enter the quantum circuit estimates.

```sh
python large_inputs9.py
python large_law9.py --jobs 4 --resume
python large_sensitivity9.py --jobs 4 --resume
python large_tables9.py
python large_robustness9.py --jobs 4
python verify_budget_vectors9.py --jobs 4
python verify_large9.py
python verify_large_circuits9.py
python verify_mark_counts9.py
python precomputed9.py --jobs 4
python verify_word9.py --jobs 4
python paper_checks9.py --large output/large/report
```

The last command checks the regenerated large-list tables alongside the
other archived records. `paper_checks9.py` uses the printed rounding for
the tables. Tiny differences in floating-point digits across platforms are
possible. A change in the budget selected, the ordering or the displayed
results needs investigation. The four-entry validation uses
`evidence/matched4_curve.csv`. The separate procedures for reproducing
that rational calculation are in the [Stage 9 guide](README.md).

## What is being calculated?

* A case is a model and an ordered pair of readings. Retain the case if
  the number of live candidates exceeds the factor-20 budget plus one.
  Count it once for every occurrence in a single pass. Do not pool the
  five groups or count simulation seeds as new observations.
* Preserve the original tie order and integer scoring. A missed address
  need not change the destination state. The two limits are the unrounded
  expected numbers of missed addresses and wrong destinations for the
  fixed 21-bit search at factor 20 within that group.
* Compare thirteen methods sharing this 21-bit verifier. Fixed 12 uses a
  different target and cannot serve as a common-target control. Try one
  integer factor per method and group from 1 through 80. Check both limits
  at every factor through the first feasible one. The state error need
  not decrease monotonically. At fixed random draws, work already paid for
  cannot disappear when a larger budget allows the search to continue.
* The cost includes phases, diffusion and classical target reads, including
  work after the optimum. The budget pays for the initial draw and every
  measured check. A check of an invalid address or the incumbent requires
  no live read. A terminal padding incumbent incurs one additional read
  of the first live address in the original order.
* The rank and mark counts in the input panels are for the offline
  calculation only. They are unavailable to the controller. The CX proxy
  excludes preparation of the list, routing, compilation, classical time
  and feedback latency. It cannot establish a speedup over a sparse scan.

## Locate the reported numbers

The following records are in `evidence/large` and are regenerated in
`output/large/report`. The two primary comparisons use `ampds52` and
`r1hz`. The other rows are `original`, `blocks` and `reserved`.

| File | What it contains |
|---|---|
| `summary.csv` | Main and sensitivity results. Use grid `integer`, reference 20 for Tables 8 and 9. Fields ending in `_bn` are expected errors per billion decisions. Costs and reads are totals per pass. |
| `sizes.csv` | Occurrences by live and padded size. Use the strict inequality for eligibility. |
| `policies.csv` | The two limits, the previous factor's errors, selected budget, errors and costs for every method. A failed method has `feasible=0` and records the last factor tried. |
| `calibration.csv` | Integer factors from 1 through the first feasible value or 80, plus factor 20. Errors are totals per pass. These records give the costs behind Fig. 7. |
| `transfer.csv` | Reuse factors from blocks 1–3 on block 4 and on both 52-day groups. Check the two failure flags. |
| `budget_vectors.csv` | Post hoc enumeration of every distinct budget vector at a shared real factor in [1, 80]. The factors squared are given as fractions. The lower endpoint is open except at the initial endpoint. |
| `tradeoff.csv` | Cost of one additional target read at the first change in the cheapest method, in CX equivalents per read. This is a sensitivity calculation. |
| `rescreen.csv` | Both methods evaluated on just the lists in each group satisfying the factor-21 size test. Fixed 21 retains factor 20. |
| `stability.csv` | Agreement of integer choices across two inversions. The margin is relative to the closest binding ceiling. The fixed reference equals its own limits by construction. |
| `vector_stability.csv` | Check the selected budgets and the margins on both sides with two inversion settings. Each two-width comparison has 4,317 attainable budget pairs. For the original models the four widths give 8,632 budget vectors. |
| `rational_audit.csv` | Five quantities at 80 factors for 13 methods on the four-entry subset. |
| `time_audit.csv` | Direct time-domain recurrences for 12 large lists, six methods and eight budgets. |
| `circuits.csv` | 414 reversible phase circuits checked on 806,400 computational basis states. |
| `mark_counts.csv` | An independent carry calculation for 239,051,790 combinations of rank and precision on all 22,162 lists. |
| `one_word.csv` | Both settings of the additional circuit calculation with a single, previously added score. |
| `one_word_circuits.csv` | 270 checks on 211,968 basis inputs for the stored sums. |
| `one_word_time.csv` | Positive time-domain recurrences at seven budget pairs on the 269 large R1Hz lists. |

The supplemental rows using reference factors 12 and 16, or the hundredth
grid, are sensitivities. For a given grid, the fixed method's selected
factor can be slightly below 20 if rounding gives exactly the same
integer budgets. A test using a finer grid changes how much work is
left unused at the two ceilings. The primary rule remains integer factors.

## What if the score has already been calculated?

Run `python precomputed9.py --jobs 4` from this directory to repeat
only the stored-sum experiment. This requires the supplied household data
and the fixed-21 records in `evidence/large/`. No large binary inputs
are needed. The program writes two CSVs under `output/large/report/`.
To compare against regenerated two-word reference tables, pass
`--reference output/large/report` after the main analysis.

The host adds each pair of target words once before search. The circuit
reads that sum and a validity bit using the same unary read-only memory.
There is no adder. At a coarse precision both sides are truncated *after*
addition. At the target precision the original key and address control
ties. Verification still uses the full score. The cost of preparing the
sums is excluded, even though a classical program could retain the minimum
in that pass. This is a retrospective sensitivity on the same two sets
of 52-day lists. It is separate from the original two-operand comparison.

For every live incumbent we cross-check the marks by finding the upper
end of its group of equal truncated sums in sorted order. For each
house and address width we build circuits for the shortest and longest
lists, the best, middle and worst live incumbents and an invalid incumbent
if there is padding. Check all nine widths at every address, including
restoration of the work bits. At full precision all search probabilities
are unchanged. Each numerical setting uses the limits calculated with
that setting. Both the integer and exhaustive budget choices are checked.

For the R1Hz comparison holding at four bits the two numerical inversions
straddle a limit at the budget pair (912, 1290). Both raw answers are
in the CSV. Run `python verify_word9.py --jobs 4` to repeat the independent
positive, time-domain calculation on all 269 R1Hz lists. The program
checks the fixed reference and six consecutive budget pairs around the
threshold. It may take several minutes. The independent state-error ratio to its limit is 1.000000585 at
(912, 1290) and 0.987063 at (913, 1290). We therefore use (913, 1290).
The difference concerns a held comparison. The adaptive start at four bits is a separate policy.

## Numerical checks and interpretation

The rank recursion and coefficient extraction are derived in Appendix A.
The main Fourier inversion uses period twice the ceiling of 160 times
the square root of the padded size. The radius raised to this period is
2 to the power −46. The second inversion uses 96 and −24. The cheaper
second inversion is also used for all attainable budgets. The primary
settings independently reproduce the household choices on that grid.

For the carry check, group the candidates by the complete integer sum
divided by the truncation unit, rounded down. A mark can come from any
bucket up to the incumbent's, except the incumbent itself, or from the
next bucket if the two discarded remainders carry into it. This gives an
independent count for every live rank without sorting the coarse words.
At full precision use the strict key order, including ties.

The independent time-domain calculation uses only nonnegative transitions
and ordinary convolutions. The lists at each width are the first list,
the largest list and the one with the most extra marks against the best
address. The circuit check builds the actual phase and compares its signs,
clean workspace and price against the panel at the best, middle and last
live ranks and a padding incumbent where present. It covers every tested
precision. The test suite also checks the small cases with explicit
address amplitudes, padding, ties and both ways of holding a comparison.

Absolute errors matter for rare events. In the rational audit, error
probabilities differed by less than 3 × 10⁻¹⁵ per decision. Relative errors
can be large on the far tail once a probability is below the numerical
resolution. A theoretically zero cost for the first two budget units can
also acquire a tiny positive transform tail. Keep the rational values for
four entries. Avoid interpreting a vanishing reconstructed tail as proof of
zero risk. The large-list reporting curves retain the points needed for
selection and the shared budget. The checks compare each decision margin
with the change under the second numerical setting.

The controller is evaluated on fixed, observed inputs. This calculation
does not estimate an error probability for an arbitrary new dwelling.

The [25% projection](QUERY_TARGET.md) is a separate, later sensitivity analysis.
It changes the list selection and checks the two limits again.
