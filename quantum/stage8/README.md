# Stage 8 · Approximate probability compression

How many fractional bits can we remove from the two negative log probabilities before appliance predictions change? We tested ten frozen SparseNILM models at every integer precision from 0 through 24. The compressed score reader never stores a winning address, joint score or threshold mask.

**For exact agreement on the tested outputs, use 21 fractional bits for the original two-reading predictions and 16 for Stage 7's eight-reading paths.** A single choice of 21 matched both targets. These are empirical settings on reused AMPds data. They provide no guarantee for unseen recordings or finite-budget quantum searches.

## Results

| Fractional bits | Pair changes vs original | Pair CX saved | Peak pair qubits | Path changes vs Stage 7 | Sampled row CX saved |
|---:|---:|---:|---:|---:|---:|
| 8 | 58 | 31.6% | 67 | 28 | 39.8% |
| 12 | 1 | 23.5% | 79 | 3 | 29.4% |
| 16 | 2 | 15.9% | 91 | 0 | 19.4% |
| 18 | 8 | 12.0% | 97 | 1 | 14.5% |
| 21 | 0 | 5.4% | 106 | 0 | 7.2% |
| 24 | 8 | Baseline | 115 | 0 | Baseline |

Each saving uses the **24-fractional-bit circuit with the same layout** as its baseline. Counts are CX equivalents for the phase at incumbent address zero, including the inverse. The pair column sums all 310,163 nontrivial pair occurrences. The row column sums one maximum-fan-in interior comparison per window in the 330-window Stage 7 sample. The path accuracy test covers all 44,291 supported stride-seven blocks. Its population is larger than the gate sample.

For a concrete full search, the 19-load week model at 5.8 → 6.0 A has 2,434 supported candidates. At 24 fractional bits the mean cost was 144,009,764 CX equivalents. At 12 bits it was 110,465,958. Both returned the same destination in every one of 1,024 trials. This simulated example includes diffusion. Neither this example nor a phase count establishes an elapsed-time advantage.

## Run the study

Follow the NumPy setup in the [parent README](../README.md). The two compressed CSVs contain evaluation endpoints derived from the repository's AMPds Release 1 data. Ground truth is used only for scoring. No submeter data enters a reader. From the quantum folder run

```sh
cd stage8
python -m unittest -v
python pairs8.py --jobs 3
python paths8.py --jobs 3
python blocks8.py --jobs 4
python searches8.py --jobs 2
python audit8.py
python report8.py
```

Open `output/report.html` offline. For lower memory use, reduce the worker counts to one. Each command accepts `--out PATH` except the tests. Use the same folder throughout. The compressed dataset preparation step is optional. Running `python truth.py` in a full repository checkout rebuilds the two derived slices and their hashes. It requires the original CSV under the parent repository's datasets directory.

### Additional verification

The distribution ZIP includes a completed report under `quantum/stage8/evidence/`, the Stage 7 comparison table, and two original reference modules at its root. In a full checkout use the Stage 7 output path instead of the evidence path below. To reproduce the extra checks and export circuits, use Python 3.12 with the optional Qiskit packages after the NumPy experiments.

```sh
python -m pip install -r ../stage3/requirements-qiskit.txt
python searches8.py --jobs 2 --qasm
python aer8.py
python original8.py
python audit8.py --stage7 evidence/stage7_windows.csv
python report8.py
```

`original8.py` imports the parent repository's original SSHMM and Accuracy classes. The original floating reference checks 112 model and load summaries. It compares absolute current errors and totals exactly. The metric cross-check allows 0.00016 for the original library's intermediate rounding. All 660 matched Stage 7 circuit comparisons reproduce the same groups, gate counts and qubits.

## Experimental design

### Two readings

Each paper model uses 52,000 overlapping pairs from the beginning of the training recording. Each week model was trained without the final 10,080 rows. Its 10,080 scored endpoints have one preceding context reading. Together the five load counts in each group give 310,400 model decisions and 3,166,080 individual load predictions. The groups reuse a recording and are not independent replications.

The original binary64 comparison uses the exact operation order of SparseNILM, L × A × B, where L is the prior times the earlier emission. The stored reference digests are checked against the independent Stage 2 decoder. Keep all positive candidates in original order. Ties select the first address. The 57 unsupported pairs return state zero just as the original decoder does. These and 180 singletons need no simulated search.

The 24-bit reference rounds −log₂(L) and −log₂(A × B) independently at scale 2²⁴. For a target of f fractional bits, set u = 2^(24−f) and replace each integer z by floor((z + floor(u/2))/u). This explicitly rounds the stored word. The original 24-bit conversion uses nearest-even rounding, and compression rounds halves upward. The integer part, support and edge ordering remain unchanged. All arithmetic uses enough bits to prevent overflow.

The [initial grid](PROTOCOL.md) yielded 24 as the lowest precision matching all paper decisions of the fixed-point reference. We filled the six gaps after observing nonmonotonic rounding. At 18 bits all 310,400 decisions matched the 24-bit reference. At 21 bits all matched the original floating reference. Both choices from the extended paper sweep produced zero corresponding changes on the week models. This is an exploratory analysis of already inspected data.

At 12 bits, only the 15-load paper pair 13.3 → 14.7 A changed relative to the original product. Its leaders differ by one binary64 step and tie in the 24-bit representation. In the 19-load paper model, exact floating ties split by a single 24-bit integer unit on seven occurrences. This explains why the original and fixed-point targets differ. Higher precision can move a close result in either direction. The two reference columns in the data files must remain distinct.

### Eight readings

Quantize the initial and link costs before running the complete recurrence. Propagate the chosen survivors at their compressed precision through all seven transitions. Use the same reachability trimming, stable comparisons and traceback as Stage 5. Each block shares only its context reading with the previous block. Score the seven new states. Of 44,340 complete blocks, 49 lack a valid path. Four trailing pair endpoints per paper model do not form a complete block.

The sampled and wider tests serve different purposes. Stage 7's 330 windows showed no path changes at eight bits. The wider study found 28. At 16 bits every supported path matched the 24-bit reference, even though four intermediate decisions in the sample changed. At 18 bits one path changed but the final state was unchanged. A separate floating log-sum control differs from the 24-bit baseline on one path. The original two-reading product is not an eight-reading decoder.

### Accuracy and refinement

Use the original mixed-radix state labels, bin assignments and bin peaks. Currents are stored in tenths of an ampere. UNE is the residual after subtracting the other 18 loads from the aggregate. Disaggregation accuracy is 1 − Σ|estimated − true| / (2 Σ true). Binary F1 uses the on/off status. Finite-state F1 subtracts the absolute state-index error divided by the load's state count from each true positive's credit. We also report exact state accuracy and mean absolute current error in amperes. The ratios use unrounded totals and pooled counts within each model. Inspect individual loads as well as pooled results.

The optional host screen keeps candidates within one coarse unit of the minimum. The rounding error for one operand lies in (−0.5, 0.5] coarse units. The relative error between two sums is strictly less than two units, so a candidate at least two units above the minimum cannot tie or beat it in 24-bit arithmetic. An exhaustive second pass over the shortlist recovers the original 24-bit tie order. For floating products we tested a wider two-unit band empirically. At 12 bits 214 ambiguous occurrences required rescoring 437 candidates. The screen touched 198,303,296 supported candidates and recovered all floating destinations on these inputs. It is a classical control that already scans the entire list.

### Resource accounting

The packed unary count in `packed_cost.py` processes all precisions together. Each bit common to both children moves to their parent. The XOR of the children's common-bit masks identifies the remaining writes. Every active internal node below the root uses two CCX gates and two additional CX gates when both branches need the control. The reverse read pays the same cost. The ripple adder and inverse cost 32 CX equivalents per working bit. We include the actual threshold borrow length. Each CX or CZ counts once and each CCX counts six times. Root X gates have zero CX cost.

The pair sweep validates 180 phase counts against materialized circuits. The sampled windows execute both score and phase programs for packed and one-hot row readers at each precision. The complete search controls use the Stage 6 factor-16 budget, charge actual threshold costs and diffusion, and separate the compressed optimum from a stochastic search error. The 12 inputs comprise 5.8 → 6.0 A on ten models and two selected close cases. Six precisions give 72 gate-derived trajectories and 73,728 analytic trials. Random streams are shared across settings. No sampled search missed its own compressed optimum. This is not a zero-error guarantee. Eight small independent Aer checks exercise a decomposed phase and diffusion. No hardware jobs are submitted.

Coherent memory access is implemented with gates. Classical support preparation, scanning, compilation, measurement, single-qubit gates, routing, noise and error correction are excluded from the CX estimate. The same compressed inputs are available to a classical solver.

## Evidence files

| Files | Interpretation |
|---|---|
| `summary.csv`, `verified.json` | All precisions, cross-checks and test counts |
| `pairs.csv`, `appliances.csv`, `differences.csv` | Two-reading results, load metrics and changed inputs |
| `paths.csv`, `path_accuracy.csv` | Sampled windows and matching circuits |
| `blocks.csv`, `block_accuracy.csv` | Wider path and appliance results |
| `searches.csv`, `spot_checks.csv` | Full searches and phase-counter checks |
| `original_metrics.csv`, `aer.json` | Optional independent controls |

In the result tables `f` denotes the fractional precision, and `changed` counts individual appliance states differing from the fixed-point reference. `vs_float` compares joint destinations with the original decoder. The OpenQASM programs use little-endian addresses, zeroed workspace and the wire maps supplied alongside them.
