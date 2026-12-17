# Quantum sparse maximum finding for SparseNILM

Given two consecutive whole-home current readings, which appliance-state transition has the highest joint probability? This folder simulates a quantum search for that transition and compares it with the classical SparseNILM decoder.

The folder runs independently. It includes the Python code, ten compressed SparseNILM models and pair frequencies derived from AMPds Release 1. NumPy is the only runtime dependency. No cloud account, QPU or separate data download is required.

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
