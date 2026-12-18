# Stage 4 · Model access for quantum SparseNILM

The study compares two ways to reduce the cost of [Stage 3](../stage3/README.md). First, change the reversible read circuit and preserve every edge address. Second, use a classical index to remove edges that cannot win. Only the second approach changes the search space. All eight methods use the Stage 3 negative log score with 16 fractional and eight guard bits. The benchmark reuses the ten frozen SparseNILM models in this folder's parent directory.

## Run locally

Set up Python and NumPy as shown in the [parent README](../README.md), then start in the `quantum` folder.

```sh
cd stage4
python -m unittest -v
python compare.py
python compare.py --case week_19 --pair 58 60
```

The first comparison uses two loads. The second uses readings of 5.8 and 6.0 A and can take a minute. Each search produces a CSV of measurements and a summary under `output/`. Use a distinct `--out` directory for each set of methods, seeds or budgets on the same pair. The host verifies every addressed score, every distinct threshold used by the search and every work wire. Sign vectors are cached in the simulator. Every use incurs the full gate cost.

The following commands run the complete audit. All audit scripts are independent. Reduce the worker count on machines with limited memory.

```sh
python compare.py --sweep --jobs 3
python audit.py --jobs 4
python replay_frontier.py --jobs 4
python classical.py --repetitions 3
```

For OpenQASM 2, use a compatible environment with the optional Stage 3 dependencies. The tests used Python 3.12 with Qiskit and Aer. Run these commands in `quantum/stage4`.

```sh
python -m pip install -r ../stage3/requirements-qiskit.txt
python compare.py --case week_19 --pair 58 60 --methods block4 frontier --qasm --out output/circuits
python verify_aer.py
```

The exported score and phase programs use little-endian address wires and zeroed non-address wires. See the wire maps for assignments and the mapping file for original edge IDs. Phase files use the first supported local address as the incumbent, or zero for an empty support set. Aer separately checks one complete Grover iteration on four small address spaces. It saves the decomposed phase subcircuits. No hardware is accessed.

## What changes

| Method | Model access | Edge domain |
|---|---|---|
| stage3 | Original edge read followed by the source read | Original |
| unary | Share sibling controls and write common 1 bits once per subtree | Original |
| packed | Read both separate factors and the support flag together | Original |
| block4 | Load four packed words at a time and use controlled swaps to choose one | Original |
| support | Drop unsupported edges before building the packed table | All supported |
| source | Preselect near-minimal right words per source, then check support | Filtered by source |
| group | Further remove inferior right words at equal left word | Filtered by left factor |
| frontier | Retain only candidates that survive a conservative dominance test | Filtered across both factors |

The unary circuit uses the indexed-operation idea of [Babbush et al.](https://arxiv.org/abs/1805.03662). The four-word design uses a clean bank and the space trade-off of [Low, Kliuchnikov and Schaeffer](https://arxiv.org/abs/1812.00954). Costs here come from the actual generated X, CX, CCX, Z and CZ circuits. All decoder flags, arithmetic, banks and routes are reversed. The packed layouts require classical work for the particular readings. They never store a joint score, a marked-address mask or a winning address.

## Why the filter preserves ties

Write the score as ⌊(a + b) / 256⌋, with the rounding bias already included in b. Smaller scores win. For two supported edges i and j, if aᵢ ≤ aⱼ and bᵢ ≤ bⱼ − 256 then the integer score for i is at least one unit smaller than that for j. This proves j cannot be a minimum. A one-bit improvement in the unrounded word alone would be insufficient.

The source filter applies this rule with equal left factors. It retains every right word less than 256 above the source minimum. Since the previous emission depends only on the source, this step is reusable for each current reading. The group filter repeats the same test across sources with equal left words. The frontier filter instead compares across all left words after the source step. It preserves every optimal edge, including ties. Sorting the remaining original addresses restores Stage 3's tie order. Padding begins after the last retained edge. No supported transition means abstention.

Two independent implementations are checked. The direct implementation sorts by left word and tracks the minimum right word seen. The reusable index sorts by right word once per current reading. For each edge j it stores the length of the prefix with right words at most bⱼ − 256. At query time it gathers left words and compares each one with the smallest left word in its prefix. Missing emissions have a sentinel larger than any live cost. The online pass still reads the retained source rows. Its cost is linear in those rows, plus sorting the survivors. No input-pair answer cache is needed by this algorithm.

## How to read the evidence

- `*_search.csv` reports one phase circuit at the first supported address as well as the complete stochastic search. Compare `total_cx` and `read_total` for full trajectories. Budgets are ceil(16 √D) where D is the padded domain of that particular method. Local addresses in compact traces can differ. Compare the original edge ID.
- `resources.csv` verifies both circuits for eight methods on 14 fixed inputs, covering all ten models and extra tests for unsupported inputs, ties and small address spaces.
- `audit.csv` and `*_pairs.csv` check all four filters against the complete set of optimal integer edges for each input. The reusable index must also match the direct filter exactly. For every distinct input the audit executes the filtered score circuit and the phase circuit with threshold address zero. Counts ending in `weighted` sum over occurrences. The `ties` field is the number of optimal edges.
- `replay.csv` contains 128 analytic trials per distinct supported pair per seed for 20261217 and 20261218. Coupled 8×, 16× and 32× checkpoints use the same controller on the compact domain. Integer misses concern the original Stage 3 integer winner. Reference differences compare both floating score and destination with the original decoder. The cost meter charges every phase at its actual incumbent using the generated read count and exact adder and borrow-chain formulas. The unit test checks those formulas against compiled circuits. The full replay uses analytic probabilities.
- `classical.csv` times the local NumPy implementations. Each value in microseconds is the median time per distinct input over repeated passes, excluding model loading. Index and cache setup have separate millisecond columns. The fast index covers the current readings present in that recording. Memory counts additional array payloads only. The indexed filter emits candidates. The indexed scan computes a complete integer answer on the same source index. The first compilation columns include preparation and one phase circuit for multiple candidates, excluding execution and later thresholds. Cached floating answers require population beforehand.

CX equivalents count one CX or CZ and six per CCX. The full search includes Stage 3's clean-ancilla diffusion estimate. Aer may synthesize a different diffusion. This accounting excludes single-qubit operations, host processing, feedback, measurements, routing and error correction. The budgets, address widths and classical preprocessing differ across reduced domains. Gate ratios are specific to this implementation and do not establish a runtime advantage. Both AMPds intervals were inspected in earlier stages. The study evaluates decoder agreement, without measuring appliance-level accuracy.
