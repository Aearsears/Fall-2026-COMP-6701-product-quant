# split work

# Exact Search & Baseline

Technical owner: Felix

- Implement exact L2 nearest-neighbor search.
- Implement query batching and top-10 selection.
- Validate exact search against brute force.
- Establish baseline query time and memory.
- Implement recall@10 evaluation.
- Write tests for exact search and metrics.

Files: exact_search.py, metrics.py, test_exact_search.py

# K-means & Product Quantization

Technical owner: Han and Felix

- Implement k-means and initialization.
- Implement PQ codebook training.
- Implement vector encoding and reconstruction.
- Validate code shapes and reproducibility.
- Write tests for k-means and PQ.

Files: kmeans.py, product_quantization.py, test_kmeans.py, test_pq.py

# ADC & Evaluation Infrastructure

Technical owner: Charlie

- Implement ADC lookup-table construction.
- Implement approximate top-10 search.
- Validate ADC distances against reconstructed vectors.
- Implement query/indexing timers.
- Implement total stored-memory accounting.
- Write ADC and pipeline tests.

Files: adc.py, benchmark.py, test_adc.py, test_pipeline.py

# Experiments & Visualization

Technical owner: John

- Prepare and validate SIFT1M data splits.
- Implement Experiment 1: compression sweep.
- Implement Experiment 2: database-size scalability.
- Implement Experiment 3: trade-off analysis.
- Generate plots and aggregate CSV results.
- Coordinate reproducibility and experiment documentation.

Files: experiments/, visualization/, data preparation scripts

# Progress report

Technical owner: John
