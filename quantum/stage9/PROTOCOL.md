# Stage 9 · Adaptive precision during sparse maximum finding

Test a controller which never receives the true minimum, the runner-up,
a global margin, or an ideal lookup of close pairs. Use the ten frozen models,
the original tie order, positive support, power-of-two padding and Stage 6's
factor-16 budget including direct checks. An initial incumbent and measured
challengers are accessible to the classical controller. Keep the incumbent
score at target precision. At lower precision truncate each input separately
and mark any distinct address whose lower bound could still win. Charge the
reversible incumbent exclusion. Raise precision on a measured false positive.
Keep all rounds within the original budget, including restarts of the growth
schedule. No classical shortlist scan is part of this policy.

* Primary schedule 4 → 8 → 12 → target. Test direct jumps and other starts.
  Compare against fixed precision including the Stage 8 reference settings.
  Use 21 fractional bits for the two-reading target. Check against the actual
  floating reference and submeter readings. Report support and singletons.
* Simulate the ordered recordings with a fresh search per occurrence. Report
  aggregate CX equivalents for every completed phase and diffusion, measured
  checks, precision changes and classical high-precision accesses. Match
  initial and round randomness where possible. Keep simulation lookup tables
  private to the sampler.
* Test propagation through the Stage 7 sample of 330 eight-reading windows.
  Use a 24-bit survivor target and compare with fixed 24 and fixed 16. Keep
  the last transition classical. Distinguish forced circuits from the Stage 6
  switch. Audit the wider Stage 8 path corpus as a separate sensitivity test.
* Verify the reversible predicate on basis states, check simulated costs using
  gate-derived trajectories, and exercise noiseless small Aer circuits.
  Report any sampled miss. Zero misses is not a proof of exact search.

Exploratory simulation on reused data. Model preparation and host work must
remain visible. No physical hardware speedup is being tested.

## Sensitivities

After the first forced pair runs, apply the existing Stage 6 switch on
group size alone to the exact same trajectories. Its small-group branch
scans at the target precision. Keep this comparison separate from forced
searches. Run the same rule on the pooled final edges of every supported
stride-seven eight-reading block, with classical interior layers. Include
every CPU transition scored in this hybrid workload.

## Budget sensitivity after locating the misses

The first two factor-16 seeds included a miss at 1,604 live candidates.
Test factor 20 with four seeds, including those first two and two fresh
random streams. Freeze the higher budget and the two initial ladders before
the new runs. Compare full searches with fixed 21 at factor 16 and adaptive
4 at factor 16. For matched hybrid results give every method the same
eligibility mask based on factor 20. Also record the originally screened
factor-16 comparison separately. Increasing the budget changes the amount
of work. This sensitivity is exploratory, not independent recording data.
