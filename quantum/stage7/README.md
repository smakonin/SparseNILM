# Stage 7 · Reducing the cost of model access

Can a different memory circuit or an exact formula for the probabilities make quantum maximum finding competitive in sparse Viterbi decoding? The strongest improvement on the original models came from decoding the address once and sharing controls across the two operands. The Stage 6 decision to use classical scans for the observed intermediate groups still holds.

## Reproduce the study

Set up Python and NumPy as described in the [parent README](../README.md). From the quantum directory run

```sh
cd stage7
python -m unittest -v
python windows.py
python refresh.py
python resident.py
python benchmark.py
python check_results.py
```

All five scripts write under `output/` by default. Use the same `--out PATH` on each to change the destination. The largest balanced model materializes a 4,096 by 4,096 array and temporary arrays. For a quick check on a smaller machine, run the tests and the first three experiments. To cross-check the baseline against a previous [Stage 6](../stage6/README.md) run, pass `--stage6 ../stage6/output/cost.csv` to `check_results.py`.

For OpenQASM export and independent Aer checks, use Python 3.12 with the optional packages. Substitute these steps for the last two commands above.

```sh
python -m pip install -r ../stage3/requirements-qiskit.txt
python benchmark.py --qasm
python independent_check.py
python check_results.py
```

The distribution ZIP includes an offline report in `evidence/report.html` alongside the inputs to its tables. To rebuild that fixed report after the full run, use the following commands. In a source-only checkout, replace the reference CSV path with the path to the Stage 6 cost table.

```sh
python check_results.py --stage6 evidence/stage6_cost.csv
python report.py
```

The exported score and phase programs have little-endian addresses and zero-initialized work wires. Each pair is accompanied by two register maps and one file giving the two input vectors. The threshold uses address zero. The eight smaller Aer checks export decomposed phase programs. Aer also applies one diffusion step and checks address probabilities and workspace. No hardware or cloud account is involved.

## Paired results

Each comparison holds the ordered predecessor list, both 24-fractional-bit log costs, tie order, support, padding and search trajectory fixed. A CX or CZ counts as one CX equivalent, and a CCX as six. Depth counts logical gate layers before decomposition, with unrestricted connectivity. The following totals include the inverse read, comparator, arithmetic and diffusion across one simulated search, averaged over 1,024 trials per case.

| Input and predecessor count | Packed mean CX | Lowest mean CX tested | Layout | Logical phase qubits, packed → selected |
|---|---:|---:|---|---:|
| AMPds paper_15, 60 | 424,922 | 354,819 | row | 103 → 167 |
| Balanced, 512 | 10,125,915 | 5,116,727 | bank4 | 109 → 402 |
| Balanced, 4,096 | 243,886,708 | 87,482,876 | bank16 | 115 → 1,211 |
| Independent bits, 512 | 5,776,131 | 1,984,051 | partials | 112 → 112 |
| Independent links with random prior, 512 | 7,114,286 | 3,682,565 | bank4 | 112 → 345 |

The 60-way example uses the first matching interior comparison in the four-reading paper_15 census, start 108, transition 1, destination index 20. A forced search takes 82.67 phases and 43.03 direct checks on average. An exhaustive scan needs 60 scores. Even free lookups would leave the number of queries unchanged. The larger synthetic examples are distinct models, with one fixed destination at transition 4. At 512 balanced predecessors the selected read still accounts for 91.6% of mean search CX. At 4,096 it accounts for 98.4%.

### Original models and refreshes

Each of the ten frozen models contributes 33 evenly spaced eight-reading windows. We count the first six transitions after reachability trimming. The last transition stays outside this study. The windows reuse recordings across models. They are a descriptive sample.

* For each window, select the largest interior group by count before comparing circuits. Break ties in chronological and destination order. The total cost of one phase at incumbent zero over 330 groups falls from 1,029,688 to 922,256 CX equivalents with `row` (10.4%). Peak width rises from 109 to 173. At unchanged width, `tree` uses 1,005,056 (2.4%). These are first-phase totals on selected groups. They do not measure end-to-end path savings.
* Of 196,486 groups, 123,054 have at least four entries. Only 149 prefix vectors and four link vectors fit the exact formula below. None fit both in the original address order. The cutoff excludes lists with too few entries to disprove the formula.
* A cache key contains destination, ordered source identities and exact link words within one model. An unlimited cache keeps the last prefix for each key across all selected windows in start order. Of 419,194 prefix words revisited on 49,448 repeated keys, 412,953 changed (98.5%). This counts changed input words. Circuit regeneration, hardware writes and gate costs are different quantities.

### Memory designs

* `packed` and `block4` are the Stage 4 tree and four-word controlled-swap baselines.
* `tree` chooses an internal value for every data bit on the fixed address tree. At each node, use the intersection of the two children's allowed values when possible, otherwise their union. During descent inherit the parent's bit whenever allowed. Reversible controlled XORs write only changes. This minimizes data changes for that tree, with a separate cost for decoding controls.
* `row` computes one active flag among all high addresses. In groups of six flags it shares XORs across output bits, visiting requested subsets in Gray order when that saves CX gates. `bank2` through `bank16` use the low bits to route a slot with controlled swaps. Constant bits bypass the bank. The inverse restores every flag and slot.
* `resident.py` separately tests a writable register file. Each row holds two 32-bit words. One-hot controls and CCX gates read them into the operands. The same score network sees seven successive updates at destination zero. The host toggles only changed bits between searches. For n rows padded to D, reading and reversing costs 2 × [7(D−1) + 384n + n·1(n < D)] CX equivalents. Initial and incremental X writes are listed separately. With 512 rows this design uses 33,395 phase qubits and 400,370 CX equivalents per read and inverse. Its first phase at the fourth balanced transition has 1,546 logical layers versus 12,401 for bank4. The extra output wires used to audit the sequence are excluded from phase width.

The compiled layouts encode classical data in gates. The register file explicitly stores values in qubits. None assumes unit-cost coherent RAM. The comparison draws on [Babbush et al. on quantum read-only memory](https://arxiv.org/abs/1805.03662), [Low, Kliuchnikov and Schaeffer on space and synthesis cost](https://arxiv.org/abs/1812.00954), and [Patel, Markov and Hayes on reversible linear synthesis](https://arxiv.org/abs/quant-ph/0302002). Counts here come from the specific implementations in this folder.

### Exact probability structure

An operand f fits when f(i) = c + Σ dₖ iₖ for every supported address i, with iₖ its kth binary digit. Compute c from address zero and dₖ from the corresponding power of two. Then verify every word with exact integer arithmetic. Neither reader stores the sum of the two operands. Unsupported codes are never marked. The score circuit returns zero and a false validity bit for padding.

`structured` generates each fitting word by controlled additions and uses the packed reader for residual data. `partials` splits each fitting word into partial sums over at most five address bits per table. It uses a four-slot bank for a single nonfitting operand and the packed baseline when neither fits. The extra computation belongs to the access count. Testing an arbitrary list for structure can itself take linear time.

In the positive control, state i and observation y are bit strings of length q. Prior, transition and emission probabilities are proportional to powers of two with exponents −a·i/8, −t·(i XOR j)/8 and −e·(j XOR y)/8. Each is normalized over its possible outcomes. For bit k starting at zero, the coefficients are 3 + (7k mod 13), 5 + (5k mod 12) and 2 + (3k mod 9), respectively. Observations are 73 times the Stage 6 symbol sequence modulo 2^q. The separate mixed control replaces the prior with normalized exponential weights. Both controls run dense Viterbi updates over eight observations.

The classical comparator exploits the same additive form. For a fixed destination it sets bit k exactly when the sum of the two signed coefficients is negative. Equal costs select zero for the earliest address. A whole update can also propagate two costs per component. The implementation checks every destination, ties, the final score and traceback against dense decoding across 256, 512 and 1,024 states, covering 12,544 reductions. Once coefficients are available the classical minimum for 512 addresses takes nine bit decisions. This explains why the structured circuit saving alone gives no evidence of quantum advantage.

## Reading the evidence

| File | Scope |
|---|---|
| `windows.csv`, `window_totals.csv` | Per-window phases and paired totals from original models |
| `coverage.csv` | All sampled intermediate groups, exact fits and cache changes |
| `layouts.csv`, `lowest_cx.csv` | All paired comparisons and minimum mean CX by case |
| `refresh.csv`, `resident.csv` | Updates, timings, qubits and cost per phase |
| `paths.csv` | Synthetic paths, final costs, tie and component checks |
| `aer.json`, `checks.json` | Optional Aer results and consistency checks |

Each layout executes a trajectory using gate-derived signs. The analytic trials share a random stream within each input and reuse the Stage 6 threshold meter. Only read CX differs between layouts. Add the read difference times the exact number of phases to recover each paired cost. Reported trial counts count each shared trajectory once. Zero observed misses is a finite-sample result. Some sizes share seeds across model families.

Host times in microseconds are illustrative. In `refresh.csv`, scan and fit start from available input arrays. The bit minimum starts from supplied coefficients. Rebuilding includes constructing the problem and the first phase. These local medians exclude file I/O. CX totals exclude single-qubit gates, connectivity, error correction, measurement, classical feedback and input preparation. See the [study protocol](PROTOCOL.md) for the fixed comparisons.
