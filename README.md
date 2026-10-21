# Fall-2026-COMP-6701-product-quant

Implementing vector search and product quantization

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

Use public datasets or release the complete synthetic-data generator and evaluation seeds.

Include a working baseline, a correctness check, and controlled experiments addressing a clearly stated question.

For paper reproductions, identify the specific figures, experiments, or claims being reproduced. Document changes in architecture, dataset size, training budget, and evaluation.

Pretrained models and compatible loading utilities may be supplied for projects that focus on analysis rather than model construction.

Submit the code, reproducibility instructions, a four-page report written in LaTeX and compiled to PDF, and a short recorded presentation.

Well-explained negative results are acceptable. Extensions should begin only after the required implementation and experiments work.
