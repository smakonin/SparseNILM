# Feedback design with factored conditions

The first job was rejected by the control system
with error 6057 on 17 December 2026. It returned no counts and consumed
3 QPU seconds. Keep this in the record. This separately authorized job
uses the same inputs, outcomes, shot allocation, order and controls as
the original protocol below. No further job is authorized.

Each adaptive circuit now uses four Boolean conditions instead of
16 separate equality tests. Each other circuit uses two. Let a,b be
the first address bits from low to high and c,d the second. For the
19-load instance complement all four bits first. Then 11 is a better
address and 01 the false positive in each normalized input.

* The incumbent changes if (a AND b) OR (c AND d).
* The precision changes if (a AND NOT b) OR (NOT a AND c AND NOT d).
* The promoted phase runs if a AND NOT b AND NOT (c AND d).
* The original phase runs if NOT (a OR c) for the adaptive circuit.
  Use the complement of the first condition for the held circuit.

After either phase use the same inversion. With no phase, inversion
takes the uniform state to itself up to a global sign. This includes
zero-power histories. For hold 2 there is no promotion bit and no
promoted phase. The controls keep the adaptive flags. This is a
specialization to these two lists. It preserves the joint ideal laws
of the four reported bits on all 128 histories and circuit choices.
An extra prepared diffusion on a uniform state may have a physical
cost. Keep actual branch counts separate from resource predictions.
Only the condition implementation has been changed.

---

# Measurement-driven feedback in SparseNILM

## Fixed design before viewing device measurements

One verified IBM Fez Open Plan job with eight classified SamplerV2
circuits, each with 2,048 shots. Maximum execution time is set to 60
seconds. No paid fallback, resubmission, mitigation, twirling, dynamical
decoupling or postselection. Keep every joint outcome. The circuits sent
to the service use numeric slot names with empty metadata. They contain
gates and measurements only. Do not transmit observations or model files.

Use two deliberately selected four-entry lists from the original frozen
models. The first is the original two-load model with 3.6 A followed by
3.7 A. The second is the 19-load last-week model with 51.6 A followed
by 51.1 A. The starting addresses are 0 and 3. The better addresses
are 3 and 0. The false positives at two bits are 1 and 2, respectively.
These instances permit a genuine improvement and a false positive in
the same list. The winners also agree with the floating scores. They
are mechanism tests, with known answers, selected for diagnostic value.

## What runs

Use the first three rounds conditional on a specified initial address
and specified random numbers for selecting the Grover powers. The first
power equals zero. Choose length variates 0.25 after round one and 0.75
after round two. The second power is always zero, so four independent
Hadamard and measurement operations generate the first two addresses
together. Each address is taken in its original order. A four-bit value
h = first + 4 times second selects one of 16 mutually exclusive branches.
The comparison of each possible measured address with the incumbent
uses the 21-bit key with address tie breaking. This logic is evaluated
in advance and compiled into the decision table.

For each recorded history the selected branch sets the witness bits for
whether the incumbent has improved and whether the precision has advanced
after both updates. It prepares the third candidate on fresh qubits,
using zero iterations after a reset or one iteration otherwise. A nonzero
iterate uses the specialized two- or four-bit comparison at the updated
incumbent and diffusion. No general-purpose score memory is on chip.
Each shot records both mid-circuit addresses, the two witness bits and
the final two-bit candidate. Do not interpret a final candidate as an
accepted solution. The last verification, if reported, is classical.

Run four circuits per list in a fixed pseudorandom order (seed 2026121702).
The adaptive choice advances on conflict. Hold 2 retains the coarse
precision and grows the search parameter after a losing draw. The
uniform and positive controls repeat adaptive witness tags but replace
the third search by an equal superposition and one direct amplification
of the known better address, respectively. A common physical layout
uses a low-error chain for the third register and distinct qubits for
the four draws and two tags. Placement uses calibration data only.

## Outcomes fixed before execution

1. First improvement. On every shot whose first draw is the better
   address, report the fraction with the improved-incumbent flag set
   and the promotion flag clear. The ideal witness is 01. A winning
   incumbent has no coarse challenger here, so the third candidate is
   ideally uniform for the adaptive circuit.
2. First conflict with no intervening improvement. On shots whose first
   draw is the false positive and whose second draw is not the better
   address, report the fraction with promotion only (10 for adaptive,
   00 for hold). Compare the fraction of third draws equal to the better
   address on adaptive and hold circuits. Ideally these are 1 and 1/4.
   Compare each input separately, keeping wrong tags in the denominator.
   Report the joint rate of the correct tag and a winning third draw.
3. Also report all initial conflicts including subsequent improvements,
   the other histories, unconditional agreement with the intended tag,
   the full joint counts, unconditional winner frequency and both controls.
   Cases with improvement after a conflict should set both flags (11).
   Give raw denominators and Wilson 95% intervals as descriptions of shot
   variability. They are not measures of replication across calibrations.

Verify the four-entry inputs against the frozen models, all 16 branches
of every circuit before and after routing, the initial uniform distribution,
the integer predicate and terminal measurement order. Archive a checksum
of the frozen inputs before submitting. Retain the measured counts even
if the result contradicts the predictions. This experiment tests a
finite compiled feedback step. It cannot establish a full adaptive
decoder on hardware, real-time savings or a quantum speedup.
