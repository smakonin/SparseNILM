# Additional controls for the study

Freeze the following checks before inspecting their outputs. The data remain
one household. Earlier full-record models used these dates for training.
These are fresh forward evaluations, not an independent dataset.

* Three disjoint 91-day blocks starting at AMPds Release 1 row zero. Train
  only on each block's first 84 days, then test its next seven days. Use the
  last training reading as context. Exclude the fourth block due to overlap
  with the previously inspected final week. Evaluate all five load counts.
  Keep unsupported cases with state zero and report them separately.
* Hold the target at 21 fractional bits. Factor 20, initial 2 and 4 bit
  ladders, fixed 21 and fixed 12. Add an ablation that uses the same incumbent
  and exact verification but never increases precision. Charge every
  occurrence. Use the first two new seeds 20261221 and 20261222. Check both
  the original floating-point answer and the integer optimum. No tuning on
  these windows. Compare with direct and cached classical scans.
* Compile a small nontrivial challenger predicate on a 4-entry real list.
  Show ideal and offline device-level behavior separately. Do not attribute
  a hardware result to a simulator.

## Post hoc safeguard

The forward run exposed four distinct pairs with tied or nearly tied
floating-point products. As a diagnostic, rescore an entire list with
the original arithmetic whenever an adaptive trajectory has reached
21 bits, regardless of correctness. Do not consult the answer to decide
whether to rescore. Retain the full adaptive gate charge and count each
rescored candidate as classical work. Evaluation uses the same inspected
inputs and is not a new validation set.

## Additional schedule controls

After the forward evaluation, hold the comparison at 8 or 12 bits with
21-bit verification. Also try a direct jump from 2 to 21 and hold 2 bits
while resetting the search growth on a conflicting measurement. The last
control separates the effect of restarting from the precision change.
Keep the two forward seeds, models, budget, and outcomes unchanged.

## Reserved interval for checking the safeguard

Keep the earlier three blocks unchanged. As a separate test use the next
77 x 1,440 rows for fitting and 7 x 1,440 for evaluation, starting at
273 x 1,440. This ends before the previously inspected final week. Use
both seeds and all load counts, the same rule for reaching 21 and the
same 20 budget multiplier. Test all held precisions from 2 through 8, plus
12, on the original three blocks as a sensitivity and on the additional
block. Count the raw and supported decisions rescored and any remaining
changes. The shorter fit is deliberate. This remains the same household
and the full-record model was already fit on these dates.

## Four-candidate comparison at common error ceilings

This is a post hoc diagnostic prompted by the exact four-candidate
results. Before calculating costs under matched error ceilings, fix the
following analysis. Use all 349 lists with four live entries in the ten
original models and the same 22,683 occurrences per pass. Set two ceilings
equal to the exact expected numbers of wrong addresses and changed
destination states for fixed 21 at factor 20. A policy must meet **both**
ceilings summed over the entire pass. Do not fit a separate budget per list.
Test each integer factor from 1 through 80. Report the first qualifying
factor for each policy, or no match. This compares upper limits on expected
errors, not identical errors, individual guarantees or selected trials.

Use the 21-bit target policies in the forward tests. Include fixed 21,
constant bounds of 2 through 8 and 12 bits, constant 2 with a reset,
the direct jump from 2 to 21, and the two adaptive schedules. Retain
check and phase charges in the budget. Count expected CX equivalents
including diffusion, verification reads separately and all work *after*
the optimum is reached. Use the original stopping rule for an unaffordable
power. Check exact risks at factors 16 and 20 against the earlier
calculation and validate the cost recurrence independently.

These small lists would be scanned under the crossover rule. Neither
the factor choices nor the cost ratios will be applied to larger lists.
The original performance tables and search policies remain unchanged.
