# Fall-2026-COMP-6701-product-quant

CPU benchmarks for exact vector search and product quantization (PQ) with asymmetric distance computation (ADC) on SIFT1M.

## Setup

For k-means, product quantization, and synthetic tests, install NumPy and run
`python -m unittest discover -v`. For SIFT1M data preparation, use the full
environment below.

Use Python 3.14. The `requirements.txt` file is a full pip freeze from Python 3.14.

Run these commands from the repository root.

Windows (Git Bash):

```bash
python -m venv .venv
source .venv/Scripts/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Check the environment:

```bash
python -c "import numpy, tensorflow_datasets; print('ok')"
```

Prepare the SIFT1M arrays if you do not already have them:

```bash
python dataset_sift1m.py
python convert_sift1m_to_np.py
```

The experiment runner reads `data/sift1m_database.npy` and
`data/sift1m_queries.npy`. Conversion sorts the vectors by source ID
and also saves the full-database ground truth. The runner recomputes
exact neighbors for each searched prefix. See the [SIFT1M dataset
description](https://www.tensorflow.org/datasets/catalog/sift1m).

## Benchmarks on main

The [main benchmark checkout](https://github.com/Aearsears/Fall-2026-COMP-6701-product-quant/tree/ce8cba82232e2e8069654736f6c01f9ae6e11863)
compares exact search and PQ with matched batch sizes of one and eight.
It covers five database sizes from 10,000 to 900,000 vectors, using the
last 5,000 database rows for training, seed 0, and the first 100 queries.
The saved results include the ADC tie-breaking fix from PR #10.

Run these commands from that checkout with the dataset prepared and the
environment active. Use fresh output paths.

```bash
python -m unittest discover -v
bash run_batch1.sh results/repeat1
bash run_batch8.sh results/repeat8.csv
```

See the [main results and reproduction notes](https://github.com/Aearsears/Fall-2026-COMP-6701-product-quant/blob/ce8cba82232e2e8069654736f6c01f9ae6e11863/results/README.md).

## Test and reproduce the supplementary experiments

Use `feat/data_tests` from the repository root with the environment active.
The results cited in the report are recorded at revision `be3fbc8`. The
[experiment guide](experiments/README.md) explains the runner and its
measurements. The [supplementary results](results/supplementary.md) include
the size sweep, multi-seed and held-out tests, and the preliminary
centroid-count and code-length comparisons.

### Quick workflow check

```bash
python experiments/run_experiment.py --experiment held_out \
  --database-size 100 --train-size 32 --query-start 100 --queries 3 \
  --m 8 --kstar 16 --seed 0
```

This exercises training, encoding, exact search, ADC, and the query offset
on a small input. It writes a new run folder and records `100:103` in
`manifest.json`. For the unit suite, run `python -m unittest discover -v`.
At the recorded supplementary revision, the ADC cutoff tie test
`test_tie_break_is_deterministic` fails. The fix is in the main checkout.

### Database-size comparison

Keep the training rows `[100000:104096]`, query rows `[0:100]`, training
seed, and PQ settings fixed. The searched prefixes grow from 10,000 to
100,000 vectors. The runner learns the codebook in each invocation.

```bash
for n in 10000 25000 50000 100000; do
  python experiments/run_experiment.py --experiment scalability \
    --database-size "$n" --train-start 100000 --train-size 4096 \
    --query-start 0 --queries 100 --m 8 --kstar 256 --seed 0 || break
done
```

### Seed and held-out query comparisons

At 10,000 and 100,000 vectors, compare seeds 0, 21, and 42 on both query
blocks. The seed-0 runs on the original block come from the size sweep.
The held-out block uses zero-based rows `[100:200]` from the separate query
file. Keep the database, training rows, and PQ settings fixed for each
size and seed pair.

```bash
for seed in 21 42; do
  for n in 10000 100000; do
    python experiments/run_experiment.py --experiment scalability \
      --database-size "$n" --train-start 100000 --train-size 4096 \
      --query-start 0 --queries 100 --m 8 --kstar 256 --seed "$seed" || break 2
  done
done
```

```bash
for seed in 0 21 42; do
  for n in 10000 100000; do
    python experiments/run_experiment.py --experiment held_out \
      --database-size "$n" --train-start 100000 --train-size 4096 \
      --query-start 100 --queries 100 --m 8 --kstar 256 --seed "$seed" || break 2
  done
done
```

### Check the output

Pass the run folder printed by the runner to the summarizer. For example,
this command reads one of the saved runs:

```bash
python experiments/summarize_results.py \
  results/held_out_n100000_train4096_seed0_20261214T215516Z_1797285340098778000
```

Use `manifest.json` to verify the query and training slices and
`summary.csv` for Recall@10, timing, and stored bytes. Each query time
is the median of five timed passes per method. Compute speedup as the
exact median divided by the ADC median from the same run. Compare recall
across training seeds at each size. Query times vary between reruns.

| Database vectors | Original mean Recall@10 | Held-out mean Recall@10 | Held-out ADC speedup |
|---:|---:|---:|---:|
| 10,000 | 54.5% | 50.0% | 0.85–0.90× |
| 100,000 | 41.7% | 37.7% | 1.43–1.50× |

## Project guidelines from moodle

Objective: Understand how a vector database trades retrieval accuracy for speed and memory.

Implementation: Implement exact nearest-neighbor search, k-means, product quantization, and approximate distance computation using lookup tables.

Data: A fixed subset of SIFT vectors, or document vectors derived from the public SciFact retrieval dataset. For text, use supplied embeddings or implement TF–IDF followed by truncated SVD.

Experiments: Vary compression level and database size. Measure recall@10 against exact neighbors, indexing time, query time, and total stored bytes. Include codebooks and any retained original vectors in memory accounting.

Required output: A working index and accuracy–speed–memory comparisons.

Optional extension: Add a coarse clustering index or rerank a small candidate set using original vectors.

Compute: CPU.

Reference: Jégou, Douze, and Schmid, Product Quantization for Nearest Neighbor Search, IEEE TPAMI, 2011.

## Requirements

All implementations must use Python, its standard library, NumPy, SciPy, Matplotlib, and/or JAX. JAX automatic differentiation is allowed except when implementing the autodifferentiation engine in Project 6.

Use Git for version control. The final report must clearly describe each participant’s contributions.

The k-means and product quantization changes were developed with AI assistance.

Use public datasets or release the complete synthetic-data generator and evaluation seeds.

Include a working baseline, a correctness check, and controlled experiments addressing a clearly stated question.

For paper reproductions, identify the specific figures, experiments, or claims being reproduced. Document changes in architecture, dataset size, training budget, and evaluation.

Pretrained models and compatible loading utilities may be supplied for projects that focus on analysis rather than model construction.

Submit the code, reproducibility instructions, a four-page report written in LaTeX and compiled to PDF, and a short recorded presentation.

Well-explained negative results are acceptable. Extensions should begin only after the required implementation and experiments work.
