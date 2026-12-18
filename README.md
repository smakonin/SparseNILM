# SparseNILM

SparseNILM estimates the operating states of individual appliances from two consecutive whole-home meter readings. It uses a super-state hidden Markov model and a sparse Viterbi decoder. The repository includes the one-minute AMPds Release 1 current data used for Table II of the [IEEE Transactions on Smart Grid paper](https://doi.org/10.1109/TSG.2015.2494592). You can run the example on a laptop without a smart meter or an additional data download.

## Quantum sparse Viterbi

The [quantum folder](quantum/README.md) contains the ideal search simulator,
reversible circuits and the adaptive-precision quantum sparse Viterbi algorithm
(AP-QSVA). Start with the two-reading example, or go directly to the
[adaptive comparison and offline IBM Fez replay](quantum/stage9/README.md).
The classical quick start below is unchanged.

To run the quantum example from the repository root in a Python 3.12 or newer
virtual environment, use

```sh
python -m pip install -r quantum/requirements.txt
python quantum/demo.py
python quantum/stage9/feedback_audit.py
```

Both commands run locally without IBM credentials. The second checks the
16,384 recorded feedback shots. For the paper's 15-table audit, use the
[Online Resource 1 instructions](quantum/stage9/README.md#check-the-paper-from-online-resource-1).
The Git tag `quantum-v1.0.0` identifies the first AP-QSVA release.

## Quick start

Download and unpack the source ZIP or clone the repository with Git. Open a terminal in the directory containing this README. Use Python 3.12 or newer. The two-load test has been run on macOS with CPython 3.12.14, 3.14.4 and 3.15.3. Use a fresh virtual environment to keep the dependencies separate from your other projects.

On macOS or Linux, run

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python smoke_test.py
```

On Windows, run these commands in PowerShell

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe smoke_test.py
```

The test uses temporary files. It checks that the incremental and batch trainers produce identical two-load model files, compares the dense and sparse state scores for 100 pairs of readings, and checks the calculation counts for both decoders. Expect five tests ending in **OK**. On Windows, replace `python` in the examples below with `.\.venv\Scripts\python.exe` if the environment is inactive.

## Reproduce Table II

To save a model and inspect the two-load results, run

```sh
python table_ii.py 2 --basic
```

This uses BME and CDE. You should see 16 possible super-states, 3.577 initialization steps and 12.788 recursion steps per reading on average. The paper rounds the two means to 4 and 13. Timing depends on your computer and Python version.

| Output | What to look for |
| --- | --- |
| `models/BigO_L02.json` | The trained model, including the appliance labels, state bins and probabilities |
| `logs/BigO_L02.log` | Training settings, state counts and storage |
| `logs/sVa_BigO_L02.log` | Sparse calculations, timing and accuracy report for 52,000 reading pairs |
| `logs/bVa_BigO_L02.log` | Basic Viterbi report for eight pairs when using `--basic` |

Choose one or more load counts from 1 to 19. Each run replaces the model and logs for the selected rows. Save any previous outputs you want to keep. The runner trains one model at a time.

```sh
# Run three selected sparse rows
python table_ii.py 1 3 5

# Run all 19 sparse rows with faster model construction
python table_ii.py --all --batch-build

# Match the July 2015 sparse decoder’s choice on tied scores
python table_ii.py 19 --batch-build --legacy-ties

# Run only the largest model
python table_ii.py 19 --batch-build
```

With `--batch-build`, the trainer accumulates event counts in memory and constructs each hash table once. This uses extra temporary storage. Omit the flag to run the historical incremental builder, which rebuilds hash tables as new states appear and can take hours on the largest models. Both paths use the same sparse decoder. For 19 loads, expect 8,153,726,976 possible super-states and about 1,133 recursion steps per reading.

**Allow substantial time for dense runs.** Dense decoding checks every pair of states. With seven loads that is 84,934,656 checks per reading. The optional `--basic` flag adds dense runs only through seven loads. Start with two loads before launching a full run.

### How to interpret the results

- The input is `datasets/AMPdsR1_1min_A.csv`. The loader multiplies currents by 10 to work in tenths of an ampere. Training uses the measured whole-home current, a 200 A upper bound and up to four states per load. The nineteenth channel, UNE, is the residual unmetered load.
- Table II measures computational work. The one-fold setting trains on all 524,544 rows and reuses the same recording for testing. Do not use the resulting accuracy scores as evidence of performance on unseen data.
- The original model reported the size of each hash table as its nonzero count. **Slots** reproduces that storage convention, including empty positions. **Non-Zero** now counts populated nonzero entries. For two loads the transition matrix has 92 entries in 95 slots. Empty slots are skipped during decoding. The training log also gives a shallow byte count for the Python containers. This excludes the objects held inside those containers. Earlier versions added the logical row count to a byte total, which greatly overstated memory use.
- A score of zero means no supported transition was found. The historical decoder returns state ID zero in that case and the evaluation reports an unexpected event. Check the score before interpreting zero as a confident all-off prediction.
- When several super-states have the same maximum score, the decoder returns the first one it encounters. Modern Python dictionaries retain insertion order. Add `--legacy-ties` to reproduce the integer-key traversal used by 64-bit CPython 3.4. On the 19-load run, this changes the chosen state for 64 of 52,000 pairs. Scores and calculation counts stay the same. The flag applies only to sparse decoding.
- The initialization and recursion counts come from the sparse decoder. They exclude hash lookups and other overhead. The 15-load mean in a replay of the bundled data was 1,046.83, which rounds to 1,047. The printed table lists 1,046. The July 2015 logs and the replay both give 54,435,058 recursion steps over 52,000 pairs for each of 15 and 16 loads. EQE, the added channel, takes its off state only once, when the first 15 channels already identify a unique state.
- For the consumption estimation measure attributed to Kolter and Johnson in the paper, use the CSV column `Kolter`. It sums the absolute errors for each appliance at each reading. The separate `Est Acc` column measures error in the total consumption, where overestimates and underestimates can cancel. The Table II runner does not reproduce the ten-fold experiments in Tables III and IV.
- This version also corrects the sign in the Matthews correlation coefficient and counts each reading once in the overall mean absolute percentage error (MAPE). MAPE is a fraction. It includes missed activations, excludes samples whose true value is zero and returns NaN if there are no eligible samples. These reporting changes leave the Viterbi score unchanged.

## Train and test separately

For the same two-load example, the individual commands are

```sh
python train_SSHMM.py BigO_L02 AMPdsR1_1min_A 10 200 noisy 4 1 BME,CDE
python test_Algorithm.py sVa_BigO_L02 BigO_L02 AMPdsR1_1min_A 10 A noisy 52000 SparseViterbi
```

The training arguments are the model name, dataset name, precision multiplier, maximum observation, noise setting, maximum states per load, number of folds and comma-separated load labels. The test arguments are the run name, model name, dataset name, precision multiplier, unit, noise setting, number of pairs (or `all`) and decoder (`SparseViterbi` or `Viterbi`). Omit filename extensions. Run either script without arguments for its usage message. You can append `--batch-build` to the training command.

### Other inputs and troubleshooting

The bundled hourly AMPds R1 energy file contains negative measurements. Earlier versions could use a negative number as a Python list index, assigning it to a bin at the high end of the range. The AMPds R1 loader now reports the column and timestamp and stops. Review the input before choosing how to handle it. If zero is appropriate for your experiment, append `--clip-negative` to **both** training and testing. It clips selected negative readings in memory after scaling and before computing the residual. The CSV stays unchanged. This choice changes the experiment and should be reported. Table II requires no clipping.

In the historical AMPds loader, a negative unmetered residual sets the whole row to zero. This separate rule remains in place for reproducibility. For custom data, check the time spacing and measurement range before interpreting the results. The maximum observation must exceed the largest individual load reading.

If the model cannot be found, run training first and check the name under `models/`. If a dataset cannot be loaded, check the filename and the loader in `libDataLoaders.py`. Keep the release identifier `AMPdsR1` in the dataset name. The RAE examples require separate data. The [historical Raspberry Pi instructions](piNILM.md) describe an optional Rainforest EMU2 setup that requires pyserial and hardware. The offline tests do not exercise that device.

## Citation and provenance

Stephen Makonin, Fred Popowich, Ivan V. Bajić, Bob Gill and Lyn Bartram, “Exploiting HMM Sparsity to Perform Online Real-Time Nonintrusive Load Monitoring (NILM),” *IEEE Transactions on Smart Grid*, vol. 7, no. 6, pp. 2575–2585, 2016. [DOI](https://doi.org/10.1109/TSG.2015.2494592) · [Author PDF](https://makonin.com/Publications/papers/makonin2015exploiting.pdf)

This code extends the implementation from Stephen Makonin’s PhD thesis. The [historical source](https://github.com/smakonin/SparseNILM/tree/3ecc35e0d711f62d1c6a8e9782833cec2f5fa26c) preserves the original reporting conventions.

Copyright © 2015 Stephen Makonin. See [LICENSE](LICENSE).
