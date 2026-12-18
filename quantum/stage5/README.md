# Stage 5 · Multi-observation sparse Viterbi

Does a longer observation sequence give quantum maximum finding enough work to beat classical sparse Viterbi? This experiment compares a complete classical path decoder with simulated searches inside its recurrence, at the final step, and over entire legal paths. It uses the same ten SparseNILM models as [Stages 2–4](../README.md).

## Quick start

Use the [NumPy setup](../README.md) in the parent folder. Start in `quantum`.

```sh
cd stage5
python -m unittest -v
python circuits.py
python circuits.py --case week_19 --length 8 --modes terminal filtered
```

The first example uses two loads. For the 19-load example, the eight observations start at offset zero in the week stream. Use `--start` for a different zero-based offset, `--length` for 2 to 128 readings, `--factor` for the query multiplier, and `--out` for a new results directory when changing parameters. A window with no legal path yields no prediction. The example command reports an error in this case and the census counts it separately.

## Reproduce the study

Run the following commands from `quantum/stage5`. Each writes to `output/`. Run the timing control on an otherwise idle machine. The worker counts can be reduced.

```sh
python census.py --jobs 5
python simulate.py --jobs 4
python paths.py --jobs 4
python hybrid.py --jobs 4
python controls.py
python ties.py --jobs 4
python summarize.py
python circuits.py --case week_02 --length 8
```

For OpenQASM export and independent Qiskit Aer verification, use Python 3.12 with the [Stage 3 optional dependencies](../stage3/requirements-qiskit.txt).

```sh
python -m pip install -r ../stage3/requirements-qiskit.txt
python circuits.py --case week_19 --length 8 --qasm
python circuits.py --case week_19 --length 32 --qasm
python verify_aer.py
```

The full 19-load runs compile and verify thousands of reductions. The exported score and phase programs cover the final reduction for each policy. Phase files compare against local address zero. A wire map lists little-endian registers. Start all non-address wires at zero. The path JSON maps compact terminal addresses back to the original SparseNILM edge order. The Aer check separately exercises a Grover step after filtering at incumbent 3 for length 8 and incumbent 0 for length 32, illustrating one and seven marked addresses. It saves its decomposed phase subcircuits. Everything runs locally.

## Inputs and window design

The two compressed text files contain ordered whole-home current readings in tenths of an ampere. Pair histograms cannot determine longer windows. `streams.py` checks the original CSV hash, extracts the first 52,001 readings and the last 10,081 readings, and saves the hashes of the ordered streams. Regeneration requires the full SparseNILM checkout. The packaged runs already contain those streams. The reader checks the hashes, first occurrence order and frequencies against the [Stage 2 inputs](../inputs/manifest.json). The data source is the [public AMPds R1 CSV](https://github.com/smakonin/SparseNILM/blob/a8c8809fc962bde1ae4985ae78b526e95d2aa0c2/datasets/AMPdsR1_1min_A.csv).

Each paper model was fitted on all 524,544 rows. Each week model was fitted on the first 514,464, with the final training observation as context for the week. Both intervals have been inspected during development. The census starts a fresh path at offsets 0, L−1, 2(L−1), … for length L. Consecutive windows share one endpoint and no transitions. It drops incomplete tails. The same readings recur across model sizes and window lengths. The two-reading runs are controls and are excluded from multi-observation totals.

The stochastic experiment samples offset zero, the midpoint of the possible start range rounded down, and the last possible start for each model and length. These offsets are independent of which windows the census tiles. It skips unsupported samples without substitution. This is an exploratory engineering comparison on fixed inputs. No test measures agreement with labelled appliance activity.

## Decoder and numerical controls

For each state j, start with the negative base-two logarithm of P₀(j) B(j,y₀). At step t add the negative log of A(i,j) B(j,yₜ) to the best prefix ending at i, then minimize over incoming edges separately for each j. Retain the winning predecessor, then trace back from the best final state. Equal costs prefer the original emission-column and transition-column order. Remove edges unreachable from the start or unable to reach the end. These two passes use support alone. Every method receives the same trimmed trellis. Building it is additional classical work.

Round each negative log term once to an integer at 24 fractional bits and add exactly in int64. Stage 5 carries all 24 bits through the recurrence. Stage 3 discarded eight guard bits after scoring one pair. The numerical objectives can therefore resolve ties differently. We compare the multi-step integer path with a binary64 log recurrence and separately check two-reading results against the original product decoder using its recorded digest. `ties.py` reconstructs empirical probabilities from counts and bounded-denominator transition and emission fractions for observed disagreements. These reconstructions are diagnostics. Strict comparisons retain every difference.

Discarding a state early because another state has a better score can destroy a path needed later. The Stage 4 dominance filter is applied only at the final pooled reduction. At that point all destinations compete for the same output. Its guard interval here is one integer unit.

## Quantum and classical accounting

- **All reductions** use the [Stage 2 threshold search](../PROTOCOL.md) for every non-singleton group of incoming edges and one pooled final search. A singleton costs one classical evaluation. The terminal pool can span all destinations because the entire window now ends.
- **Terminal only** computes exact prefix costs and parents classically, then searches the pooled final edges. **Filtered** first removes provably inferior final candidates and uses the packed Stage 4 circuit. The classical control can scan the same survivors.
- **Switched hybrid** is an additional exploratory policy. Use quantum search only when ceil(c √D) + 1 is smaller than the live group size, where D is the next power of two. The extra check covers fallback. At the inherited primary multiplier c = 16, none of the measured interior groups qualified. The independent replay in `hybrid.py` verifies this condition before using the exact prefix.
- **Whole paths** applies the same maximum finder to a hypothetical compact index of legal paths. This experiment grants free indexing to favour quantum search. It explicitly enumerates at most 524,288 paths per sampled window. Larger counts use a separate float64 counting recurrence. A path evaluation accumulates L−1 edge terms after initialization. The square root of a path count is a diagnostic scaling comparison, not a lower bound for every possible quantum decoder.

One unit in the query comparison is a classical edge evaluation, a measured score check or a phase query. An all-padding result triggers one charged classical evaluation of the first live edge. Query units omit host indexing, score-table preparation, control, memory traffic and gates. A CX equivalent counts one CX or CZ, or six per Toffoli. Circuit totals include reversible reads, score arithmetic, comparison, uncomputation and the Stage 3 diffusion estimate. Single-qubit gates, measurements, connectivity, noise and error correction are outside this count. Host timing and circuit counts use different units. No quantum processor was used.

## Verification and outputs

`simulate.py` draws independent search ranks for each reduction and trajectory. Under a uniform initial address, the distribution over ranks depends on the number of valid candidates and the incumbent rank. Tie breaking imposes a total order. Padded addresses are equally invalid. The host applies each sampled rank to that trajectory's current scores, then propagates the chosen cost and parent. A wrong prefix can change later decisions. The tests compare the rank sampler against the Stage 2 analytic oracle and check full traceback. No winning address is given to the search.

The six checkpoints use the same trajectories, 16 per seed per supported window with seeds 20261217 and 20261218. The independently metered hybrid replay uses a separate random stream and 128 trials per seed. It compiles the packed score circuit and a reference phase circuit for each selected window, then charges every simulated threshold using the [Stage 4 meter](../stage4/replay_frontier.py). In `circuits.py` every distinct threshold used within each reduction is checked by executing its reversible gates on all address inputs. The probabilities in the large analytic replays do not require full gate simulation.

| File | Contents |
|---|---|
| `summary.csv`, `budgets.csv` | Census, hybrid cost and accuracy by length, plus query ratios and errors by budget |
| `census.csv`, `*_fan_in.csv` | Window support, legal path counts in log scale, live edges and interior group sizes |
| `pairs.csv`, `ties.csv` | Original two-reading regression and reconstructed discrepancies |
| `simulation.csv`, `hybrid.csv` | Trajectory totals by input, seed and policy. Deterministic CPU-only cases repeat across trials |
| `paths.csv` | Explicit path enumeration and search where feasible. Zero trials denotes an unexpanded case |
| `controls.csv` | Median local microseconds for trellis construction, traceback, terminal scan, filtering and first compilation, timed separately |
| `*_gates.csv`, `*_calls.csv`, `*_path.json` | Full circuit runs, individual non-singleton reductions, recovered and reference state sequences |
| `aer.json` | Independent one-step Grover cross-check for two small final circuits |

The inherited search follows [Dürr and Høyer](https://arxiv.org/abs/quant-ph/9607014) and [Boyer et al.](https://arxiv.org/abs/quant-ph/9605034). The whole-path comparison uses this same search policy. For a different path-based construction in convolutional decoding, see [Grice and Meyer](https://arxiv.org/abs/1405.7479). Please cite the [original SparseNILM paper](https://doi.org/10.1109/TSG.2015.2494592) when using its models.
