# Finite-budget comparison on large lists · 17 December 2026

This diagnostic was specified after seeing the four-entry calculation,
the original trajectories and the two-house experiments. These are reused
data. No model, initial precision or appliance threshold will be learned here.
The choices below precede evaluation of the large-list finite-budget law.

## Population and comparison

Use the live entries, 21-bit keys, original tie order, power-of-two padding
and occurrence counts in the existing two-reading evaluations. Include every
list with n > ceil(20 sqrt(D)) + 1. This is the original unit-price,
zero-setup screen. Freeze this set across methods and budgets. A larger
calibrated budget may no longer beat a scan on some lists. Report that
qualification separately. Do not change the cohort in response to errors.

The two primary cohorts are the 52-day fits for AMPds (four test weeks) and
R1Hz (one test week) with 2, 5, 10, 15 and 18 metered channels. Exclude
the AMPds residual controls. Also evaluate the ten original AMPds models,
the three forward blocks together, and reserved block 4. Treat the five
cohorts separately. Do not pool overlapping weeks or count seeds as homes.

| Cohort | Distinct model and reading pairs | Occurrences per pass |
|---|---:|---:|
| AMPds 52 days | 1,372 | 6,360 |
| R1Hz 52 days | 269 | 3,534 |
| Original ten | 16,318 | 102,981 |
| Forward blocks 1–3 | 2,530 | 13,103 |
| Reserved block 4 | 1,673 | 5,695 |

## Endpoints

* Use all 13 policies with the same 21-bit verifier from matched4.py.
  Report the adaptive two-bit start against fixed 21, held seven and the
  cheapest eligible alternative. Keep all cases where adaptation loses.
* Within each cohort use the two unrounded expected error totals for fixed
  21 with F=20 as simultaneous ceilings. One is a wrong address relative
  to the 21-bit key. The other is a different destination from that key.
  Use a single integer F per method over the cohort. Search F=1 to 80,
  stopping after the first value meeting both criteria when convenient.
  If neither criterion can jointly be met, mark the policy infeasible
  within the grid. Record the previous factor and the F=20 comparison.
  No per-instance tuning. Retain the initial check, possible fallback,
  finite-budget stopping and costs after first reaching the optimum.
* Compare expected CX equivalents and full classical reads per pass.
  Weight by occurrences and take ratios only after addition. Give the
  fraction still satisfying the original query test at the selected
  multiplier and a comparison on a single common budget (F=20).
* As an additional transfer check, apply factors selected on the first
  three forward blocks unchanged to block 4 and both 52-day cohorts.
  Show any exceeded ceiling. The AMPds fits reuse dates. This checks
  sensitivity to the budget choice, not population-level generalization.
* Use deterministic finite-horizon expectations. Label numerical results
  as such and distinguish them from the exact rational four-entry results.
  Check small cases against rational and independent direct-address
  recursions, including padding and ties. Check representative large cases,
  mass conservation, resource accounting and stability of budget choices.
  Resolve a numerically ambiguous selection with a higher precision or
  independent method, or leave it explicitly unresolved.

Only simulated or mathematical analysis is involved. The controller gets
no extra rank or score information. The work of analysing the search is
offline and does not form part of the search algorithm. Gate estimates
exclude list preparation, routing, classical execution and latency.
