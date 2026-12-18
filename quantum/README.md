# Quantum sparse Viterbi for SparseNILM

Given two consecutive whole-home current readings, which appliance-state transition has the highest joint probability? This folder simulates a quantum search for that transition and compares it with the classical SparseNILM decoder.

The example runs independently using NumPy, ten compressed SparseNILM models and pair frequencies derived from AMPds Release 1. No cloud account, QPU or separate data download is required for the example or the recorded feedback check.

## Reproduce the adaptive-precision results

The method in *An adaptive-precision quantum sparse Viterbi algorithm for load disaggregation* is in [Stage 9](stage9/README.md). AP-QSVA starts with a coarse comparison. If a marked transition fails verification at the target precision, the next comparison uses more bits.

| Goal | Where to start |
| --- | --- |
| Run the original ideal search | [One search](#run-one-search) |
| Test the adaptive controller and replay the measured feedback | [Offline commands](#test-the-adaptive-controller) |
| Compare gate counts under common error limits | [Large candidate lists](stage9/README.md#what-happened-on-the-larger-lists) |
| Check all 15 tables and reproduce Table 15 separately | [Online Resource 1](stage9/README.md#check-the-paper-from-online-resource-1) |

With 52 days of training and the same limits on expected address and state errors, the two-bit start saved 33.37% on AMPds and 34.17% on R1Hz in estimated controlled-NOT equivalents relative to fixed 21-bit quantum search. Full-precision reads increased by 6.42% and 6.33%. These estimates do not demonstrate a speedup over classical decoding.

## Experiments by stage

For the [Stage 3 reversible scoring circuits](stage3/README.md), use the same models and environment. Stage 3 implements the phase operation with gates and counts the cost of reading the model. Qiskit is optional for circuit export and independent checks. The examples below describe the Stage 2 ideal search.

[Stage 4](stage4/README.md) compares reversible model reads and an optional classical filter. It checks which transitions can be safely removed while preserving all optimal log scores and the original tie order.

[Stage 5](stage5/README.md) extends the study to observation windows of length 2 through 128. It includes ordered readings, a sparse decoder with traceback, query simulations and reversible circuit comparisons.

[Stage 6](stage6/README.md) locates the crossover between a classical scan and simulated maximum finding. It compares the original model graphs with controlled synthetic models and accounts for reversible lookup costs.

[Stage 7](stage7/README.md) tests alternative memory circuits, writable score registers and exact formulas for the two probability terms. It measures how often the original models can reuse previous scores.

[Stage 8](stage8/README.md) varies the precision of the probability terms. It compares gate savings with changes in appliance currents, classifications and complete Viterbi paths.

[Stage 9](stage9/README.md) increases precision when a measured challenger loses verification. It includes forward tests on AMPds and a [second home using R1Hz](stage9/HOUSEHOLD.md), exact four-entry costs, a [large-list comparison under two error limits](stage9/LARGE_REPLAY.md), a full path comparison and offline replays of two IBM Fez studies.

## Run one search

Start in this directory. Use Python 3.12 or newer. On macOS or Linux, run

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python demo.py
python -m unittest -v
```

On Windows, use PowerShell

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe demo.py
.\.venv\Scripts\python.exe -m unittest -v
```

The default example uses the 19-load model and meter readings of 5.8 A and 6.0 A. There are 6,786 incoming transitions, 2,434 with positive scores. With the default seed the simulator returns destination 534895856. The exhaustive check at the end reports whether both the score and the destination agree.

Enter readings as integer tenths of an ampere. The default backend evolves a state vector explicitly. The analytic backend samples the same ideal measurement distribution using the symmetry of Grover search. The two backends consume different random draws.

```sh
# Record each measurement and best transition so far
python demo.py --case week_19 --pair 58 60 --trace trace.csv

# Try two tied destinations, then a pair with no supported transition
python demo.py --case week_19 --pair 132 135
python demo.py --case week_19 --pair 519 152

# Reduce the query budget and change the random seed
python demo.py --case paper_10 --pair 607 607 --backend analytic --factor 4 --seed 42

# Supply a compatible one-fold SparseNILM model instead of a bundled model
python demo.py --model BigO_L02.json --pair 58 60
```

For a custom model, use the integer units used in its training file. The demo's ampere labels assume the same scaling as the bundled models. A zero-score result is an abstention. A finite search can miss every positive transition, so only the independent exhaustive check can confirm an unsupported pair.

## Test the adaptive controller

After the NumPy setup above, run the following from `quantum/`.

```sh
cd stage9
python -m unittest -v
python feedback_audit.py
cd ..
```

The feedback audit checks 128 histories across eight circuits using recorded IBM Fez measurements. It submits no jobs. The tests that require Qiskit or a C++17 compiler are skipped when their prerequisites are absent. See [Stage 9](stage9/README.md) for optional circuit replay, training and complete study checks. Use the full SparseNILM checkout to retrain the AMPds models. The separate R1Hz recording is needed only to refit those models.

## Reproduce the experiment

Start with one case, then run both seeds. The simulation uses the analytic backend. The `--jobs` option runs independent cases concurrently. Its default is one.

```sh
python experiment.py --cases week_02 --trials 16 --out rerun/small
python experiment.py --jobs 4 --out rerun/first
python experiment.py --jobs 4 --seed 20261218 --out rerun/repeat
```

| File in each output directory | Contents |
| --- | --- |
| `primary.csv` | The primary budget for every model and recording |
| `summary.csv` | All six budgets, including the classical sampling control |
| `*_pairs.csv` | Counts of successful trials for each distinct observation pair |
| `*_runs.csv` | Frequency-weighted successes for each full-stream replicate |
| `*_timing.json` | Local simulation times, including host-side score preparation |
| `run.json` | Versions, random seed, parameters and checksums |

The experiments use 2, 5, 10, 15 and 19 loads. The `paper` models fit all 524,544 observations. Their 52,000 evaluation pairs reproduce the computational workload of [Table II](https://doi.org/10.1109/TSG.2015.2494592). The `week` models fit the first 514,464 observations. The remaining 10,080 pairs start with the last training reading. Both intervals have been examined during development.

In the summaries, `strict` requires the exact maximum score and the reference destination. `score` accepts any maximum and `state` checks only the destination. These rates use supported inputs and weight each pair by its recorded frequency. `strict_unique` gives each distinct supported pair equal weight. Rows with no viable transition are counted separately. The original decoder's modern Python insertion order resolves exact ties.

## What is being simulated?

For a previous reading `x` and current reading `y`, each candidate edge from state `i` to state `j` receives the score

```text
(P0[i] × B[i,x]) × A[i,j] × B[j,y]
```

The model index lists incoming edges for destinations that emit `y`. The previous reading is checked inside the score function. Padding extends the list to a power of two. Invalid entries score zero.

The search adapts [Dürr and Høyer's minimum-finding algorithm](https://arxiv.org/abs/quant-ph/9607014) to find a maximum. It uses the randomized iteration schedule of [Boyer et al.](https://arxiv.org/abs/quant-ph/9605034) when the number of improving addresses is unknown. The stopping rule uses a fixed budget. It never asks whether it has reached the true maximum.

**Interpretation matters.** Agreement measures how often a stochastic search recovers the classical decoder's answer. It does not measure accuracy against appliance ground truth. Both simulator backends materialize scores on the CPU. The analytic backend also sorts scores to sample efficiently. Its order statistics stay inside the simulator. An ideal phase call abstracts away reversible arithmetic and coherent data access. Index qubits exclude work registers. These experiments establish no hardware speedup.

The matched-budget random control samples unpadded edges without replacement. For deployment, also compare with exact sparse scanning, caching and precomputed two-reading lookup. See the [experiment protocol](PROTOCOL.md) for the decision rule and cost definitions.

## Provenance and verification

The model files in `inputs/` are gzip-compressed one-fold JSON models. All ten can be regenerated from the [public AMPds R1 file](https://github.com/smakonin/SparseNILM/blob/a8c8809fc962bde1ae4985ae78b526e95d2aa0c2/datasets/AMPdsR1_1min_A.csv) with the [SparseNILM trainer](https://github.com/smakonin/SparseNILM/blob/a8c8809fc962bde1ae4985ae78b526e95d2aa0c2/train_SSHMM.py). Use the training rows and ordered load labels in [the manifest](inputs/manifest.json), measured WHE, precision 10, a 200 A bound, at most four states per load and one fold. For the week models, truncate the training recording before fitting the state bins. The two frequency files retain pairs in order of first occurrence.

The manifest records hashes of uncompressed models and input CSV files. The benchmark recomputes the classical answers and checks their digest against the [original implementation](https://github.com/smakonin/SparseNILM/tree/3ecc35e0d711f62d1c6a8e9782833cec2f5fa26c) and its sparse-work audit. The model files contain probabilities and state bins. No table of winning answers is required.

The source code is distributed under the [SparseNILM repository licence](https://github.com/smakonin/SparseNILM/blob/a8c8809fc962bde1ae4985ae78b526e95d2aa0c2/LICENSE). Please cite [Makonin et al., IEEE Transactions on Smart Grid (2016)](https://doi.org/10.1109/TSG.2015.2494592) when using the SparseNILM models.
