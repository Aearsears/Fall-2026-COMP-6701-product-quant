# Fall-2026-COMP-6701-product-quant

Implementing vector search and product quantization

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

Run the tests:

```bash
python -m unittest discover -v
```

Download the SIFT1m dataset using the dataset_sift1m script then run convert_sift1m_to_np.py.
It should create a folder "data" with the right file. You'll should have a sift1m folder containing 8 tfrecord for the complete dataset and 1 tfrecord for the test set. More info on the tensorflow dataset, we'll be using: https://www.tensorflow.org/datasets/catalog/sift1m

In addition, you should have 4 .npy file. Those contains the numpy arrays for the dataset: sift1m_database.npy for complete dataset and the 3 other are for the test set. In the notebook, it is explain how the tests arrays are splited.

## Run the benchmarks

`run_adc_benchmark.py` trains a PQ codebook, encodes the database, runs ADC,
and appends one row to a CSV file. The script takes the training vectors from
the end of the database. The searched set does not contain the training rows.
The script computes the ground truth again with an exact search.

Run a quick smoke test with a small codebook:

```bash
python run_adc_benchmark.py --train-size 2000 --kstar 16 --queries 5 --repeat 1 --out results/smoke.csv
```

Run the SIFT1M setting from the paper (`m=8`, `kstar=256`, 100k training vectors):

```bash
python run_adc_benchmark.py --m 8 --kstar 256 --queries 100 --train-size 100000 --repeat 3 --out results/adc_sift1m.csv
```

A full run trains 8 k-means models on 100k vectors. It takes several minutes on a CPU.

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
