# Reversible sparse probability scoring

Stage 3 replaces the ideal phase operation in the [quantum search](../README.md) with a reversible gate list. The circuit looks up two factors, combines them, marks an improvement over a measured incumbent, and removes its temporary values. A second circuit writes the score and support bit to output registers. Both use the original SparseNILM edge order. No lookup table contains complete pair scores, winning addresses or phase masks.

## Run locally

Start in the `quantum` directory with the NumPy environment described in its README. The standard gate simulator runs on the CPU. No account or quantum device is needed.

```sh
cd stage3
python -m unittest -v
python run.py
python run.py --case week_19 --pair 58 60
python run.py --case week_19 --pair 58 60 --mode product
python run.py --case paper_15 --pair 133 147
```

The two readings are in tenths of an ampere. The default run uses two loads. The 19-load example searches 8,192 addresses, including padding. Check the JSON for the chosen state, the exact optimum of the integer encoding and the original floating-point optimum. Each CSV records the measured and retained addresses by round. Outputs go to `output/` under the current directory. Pass a different `--out` directory when comparing seeds or budgets for the same input.

For actual OpenQASM 2 programs and an independent Qiskit Aer check, use the optional dependencies in a compatible Python environment. The tested environment was CPython 3.12.14, NumPy 2.5.3, Qiskit 2.5.2 and Qiskit Aer 0.17.2.

```sh
python -m pip install -r requirements-qiskit.txt
python run.py --case week_19 --pair 58 60 --score-qasm --qasm 2
python aer_check.py
```

Here `--qasm 2` exports the phase comparison against the score at address 2. It is an illustrative threshold. Each export from `run.py` has a wire map. Initialize all non-address wires to zero. Put a basis state or superposition into the address wires, least significant first. A phase alone is invisible to computational-basis measurement. Follow it with interference such as a Grover diffusion step. The programs contain no measurements or hardware submission commands.

## Two forms of the oracle

Given readings x and y and edge i → j, let L = P0[i] B[i,x] and R = A[i,j] B[j,y]. The joint score is L × R. The current reading selects a list of all incoming edges for compatible destinations. An address indexes an edge in this list. The previous reading is checked through a second read indexed by source state. Padded addresses map to the reserved source code zero. An absent previous emission sets support to zero. The readings and incumbent are classical parameters. Coherent superposition over different meter readings is outside this design.

- **Log mode** minimizes negative log₂ of the joint probability. Round each negative log factor to 24 fractional bits, add 128 to the right operand, add the two words reversibly, then ignore the low eight bits. For supported addresses the output divided by 65,536 is the approximate negative log₂ score. Recover an approximate probability with `2 ** (-word / 65536)`. The guard bits limit the effect of rounding each operand separately. Use `--frac` and `--guard` to vary these settings.
- **Product mode** uses an empirical count on the left, round(T × L), where T is the training length, and max(1, round(2^f × R)) on the right. A controlled shift-and-add multiplier writes a full-width integer product. Divide by T × 2^f to recover an approximate probability. The default f is 32. Positive right factors are floored at one quantization unit. The code checks the count assumption on the left.

`compile_oracle(problem)` XORs the supported score word and support flag into separate output registers. An unsupported address writes zero to both. `compile_oracle(problem, incumbent)` changes the relative phase of better supported addresses. Score comparisons prefer a smaller negative log or a larger product, then a lower address. An unsupported incumbent marks every supported address. The comparator uses a reversible constant-borrow chain. Reversing the arithmetic and both reads returns every temporary wire to zero.

The ROMs use a shared tree of address prefixes, clean conjunction flags and conditional XOR writes. The arithmetic uses a [Cuccaro-style ripple-carry adder](https://arxiv.org/abs/quant-ph/0410184). The implementation is specific to these classical inputs and recompiles the model reads for a different observation. Coherent reads are charged as gates. There is no free quantum memory assumption.

## What is simulated

`gates.py` applies X, CX, CCX, Z and CZ using one bit per computational-basis address per wire. This checks the entire input subspace with zeroed workspace. Every gate permutes basis states or changes signs. Unchanged addresses, correct relative signs and restored work wires therefore establish the action on any superposition of those inputs by linearity. This method does not simulate arbitrary quantum circuits or device noise.

`run.py` uses the resulting signs for explicit amplitude amplification in the Stage 2 controller. It caches a verified sign vector for each measured threshold to reduce host runtime. It charges each phase invocation at full circuit cost. The schedule never receives the number of marked addresses. Its measured score checks are classical. `aer_check.py` independently decomposes three small-address phase oracles, prepares a uniform address, performs one Grover step and compares the address probabilities and clean work bits with theory using an ideal matrix-product-state simulator.

## Reproduce the audits

From the same `quantum/stage3` directory, run

```sh
python precision.py --jobs 4
python resource_sweep.py --jobs 3
python replay.py --jobs 4
```

The commands write `precision.csv`, `resources.csv` and `replay.csv` in the current directory. Each accepts an output file via `--out`. All runs are exploratory and reuse the Stage 2 inputs.

- **Precision** checks 21 numerical settings on all ten model and recording combinations. Integer optima are evaluated exhaustively on the CPU. Miss counts are weighted by pair frequency. A lower-scoring edge and a different tied destination are separate outcomes.
- **Resources** tests both scorer and phase circuits at the first supported address for the 5.8 → 6.0 A pair on each model and four extra cases. For an unsupported pair, address zero is the threshold. Size and depth vary by input and threshold. Depth counts logical primitive layers on all-to-all connectivity.
- **Replay** repeats both seeds and all six budgets using the integer scores in the Stage 2 analytic simulator. This tests precision and search behaviour on the full stream without expanding every search into gates. Distinct-pair trial counts and frequency-weighted counts are reported separately.

A CX-equivalent estimate counts one for each CX or CZ and six for a Toffoli. For q ≥ 2 address wires the diffusion estimate uses 2(q−2) Toffolis and one CZ, reusing clean scratch. Single-qubit gates, classical preparation, control, readout, routing, error correction and wall time are outside that estimate. This implementation cost establishes neither a lower bound nor a speedup. The fixed-model classical lookup remains the deployment comparison.

## Checks against the bundled models

For `week_19` with 5.8 → 6.0 A, seed 20261217 and budget multiplier 16, the default log circuit should select address 6420 and state 534895856. The 13 address wires expand to 121 logical qubits with workspace. Comparing to address 2 should mark 267 addresses. The search uses 1,282 phase calls and 109 measured checks. Including diffusion, the estimate is 830,303,305 CX equivalents, of which 828,405,324 come from the two model reads and their inverses.

The full precision audit should show one difference in score or destination among 310,343 supported pair occurrences for the default log encoding. In `paper_15` at 13.3 → 14.7 A, the two best empirical fractions both reconstruct to 1/3,278,400. The reference binary64 scores differ by one representable step. The circuit chooses the earlier address 379 while the floating-point decoder chooses 1750. The unit tests retain this case so that a change in tie handling is visible.
