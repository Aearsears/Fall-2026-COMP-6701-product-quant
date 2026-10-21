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
