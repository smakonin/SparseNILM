# One IBM Fez pilot only

The approved experiment is one Open Plan SamplerV2 job with 12 publications
of 2,048 classified shots each. No resubmission and no paid fallback.
Two small four-address instances were chosen after inspecting the frozen
model for a close challenger. The contexts and incumbents are fixed and
the original floating winners are known. The circuit does not learn them.
For each input, execute the specialized lower-bound oracle once at two
bits and once at four bits, with inversion about the mean. Include a
uniform and a direct marked-address positive control at both settings.
Use a common connected triple chosen for low target errors and randomize
the order with seed 20261217. No postselection, twirling or mitigation.

Primary outcome is the raw probability on the one known potential
challenger at two bits minus its raw probability at four bits, separately
for each input. Ideal probabilities are 1 and 1/4. Use Wilson 95% intervals
on each single probability as shot sampling descriptors only. Compare
with simultaneous positive and uniform controls. Report all results
including reversals. This tests one threshold transition, not a full
trajectory or a physical speedup. The two thresholds are submitted together,
without using the first measurement to select the second circuit.
