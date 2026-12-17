# Stage 2 pilot design · 17 December 2026

## Question and scope

Can a budgeted quantum maximum finder recover the two-reading SparseNILM decoder's best score and destination using an ideal phase oracle? This is a simulation study. Circuit synthesis, physical memory access, hardware execution, longer windows and appliance accuracy are outside this stage.

The five load counts are 2, 5, 10, 15 and 19. The paper replay uses the incremental models fitted on all 524,544 rows and the first 52,000 adjacent pairs. The exploratory week uses models fitted to the first 514,464 rows and the final 10,080 transitions, starting with the last training reading. Both samples were inspected in Stage 1. The reference is the unmodified SparseNILM decoder on modern Python, including insertion-order tie breaking. Inputs are AMPds R1 WHE readings in tenths of an ampere.

## Search and scoring

For incoming transitions to destinations emitting the current reading, preserve the original B-column order followed by A-column order. Prepare this index once per model. Include edges even when the previous observation is incompatible. Pad the E entries to the next power of two D. All addresses start equally likely. Invalid entries score zero. Prefer larger positive products, then earlier addresses. There is no valid prediction without a positive observation. Never substitute a confident state zero for an abstention.

Use randomized threshold improvement with the Boyer–Brassard–Høyer–Tapp schedule. Draw j uniformly among integers from zero through ceil(m)−1, grow m from one by 6/5 on a failed improvement, cap it at sqrt(D) and reset on improvement. Charge one check for the initial random address, j phase queries and one measured score check for each completed round. Record the last completed round at each budget. No stopping rule uses the number of marked addresses or the exact winner. The simulator may internally compute probabilities from the marked count. Independent validation uses explicit amplitudes.

## Planned comparisons

Use 128 independent random trajectories for each distinct input pair and model, base seed 20261217. Observe the same trajectories at ceil(c sqrt(D)) for c = 1, 2, 4, 8, 16 and 32. The primary multiplier is 16. These are engineering choices, with no theorem-based guarantee. Primary success requires the exact maximum score and the reference destination on supported inputs. Also report optimum score regardless of ties, state alone, and unsupported inputs separately. Weight by observed frequency and report unique-pair results separately. A trajectory corresponds to one random answer per distinct pair, reused at its observed frequency.

A 99% frequency-weighted success rate at the primary budget on each of the ten cases is the pilot target. It is a descriptive target for the tested inputs. Measure variability over 128 repeated runs with the input stream held fixed. The runner compares with uniform classical sampling without replacement on the unpadded edge list at the same budget and with exact sparse decoding. Precomputed two-reading lookup is an additional deployment control outside this simulator. Report both unweighted query counts and a compute/uncompute proxy of two score evaluations per phase query plus one per measured check. No gate, hardware latency, energy or advantage claim follows from these units.
