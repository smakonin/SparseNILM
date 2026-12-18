# Stage 7 · Can cheaper model access change the result?

Hold the Stage 6 factor-16 search, 24 fractional bits, original address order,
padded validity and exact tie rule fixed. Use identical operands for every
layout within a comparison. No reader may store a summed score, a marked
set or a winning address. Charge the inverse read on every phase.

* Revisit the observed 60-way paper_15 group and Stage 6 balanced rows at
  60, 120, 256, 365, 512, 513, 1024, 2048 and 4096. Compare packed and
  four-word reads with one-hot row decoding, shared XORs and several bank
  sizes. Report width and depth alongside CX equivalents. Use the same
  1,024 trajectories per row as Stage 6 and check a gate-derived trajectory.
* Test generating each operand from one constant and one signed weight per
  address bit. Require integer identity on every valid address. Measure
  coverage and refreshes on 33 evenly spaced eight-reading windows per
  original model. Ignore one- and two-way fits as trivial. Inspect static
  and changing words separately.
* Supply a positive control with independent binary components and a
  perturbed control with an unstructured prior. Test eight observations.
  Give the CPU the same factorization. Compare with exhaustive updates.
* Check score, support, phases, cleanup, ties and padding. Cross-check small
  circuits with Aer. Assess host refresh separately from repeated gate use.

These are exploratory logical circuits on a simulator. A lower count only
establishes a reduction in the specified resource at the stated width.
