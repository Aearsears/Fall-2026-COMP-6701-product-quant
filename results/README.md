# SIFT1M CPU experiments

See [Experiment 2](batch1/) and [Experiment 3](batch8/) for matched batches of one and eight.

The original CSV contains five exact baselines and twenty PQ runs. For each database
prefix we used the same first 100 test queries and recomputed exact top-ten
neighbors. Each code length uses 256 centroids per block trained once on the
last 5,000 database vectors (seed 0), disjoint from every prefix.

![Recall, search time, storage and build time](comparison.png)

## Reproduce

Follow the root README to set up Python and prepare SIFT1M. Run from the
repository root with the environment activated. Choose a fresh CSV path
for each repeat. The plotting command without arguments reads sift.csv.

```sh
python run_experiments.py --out results/repeat.csv
python check_experiments.py
python plot_experiments.py results/repeat.csv --out results/repeat
```

The saved results used the ADC tie-breaking change in PR #10.
Run the matched experiments from a checkout that includes PR #10.
Earlier versions can return different IDs at equal distances and have
different selection costs. The original run used an Apple M5 Max CPU,
macOS 27.2, Python 3.14.11, NumPy 2.4.6 and Matplotlib 3.11.2.

## Interpretation

Recall is mean top-ten ID overlap divided by ten. Direct subtraction
verified all 500 reference distance lists. Ties at ranks ten and eleven
occurred for five queries at 500k and one at 900k. Exact ID selection
can affect recall in those cases.

Query times use the median of three passes after warm-up. Exact search
batches eight queries and ADC processes one at a time. Build time includes
training plus encoding each prefix. Training is reused across sizes.
Storage counts float32 vectors for exact search, or byte codes plus
131,072 bytes of codebooks for PQ. Both use implicit row IDs. Neither
counts temporary buffers or data kept only for evaluation.
