# K-means and product quantization

This module learns PQ codebooks and encodes vectors for the group's existing ADC search. The implementation uses only NumPy and the Python standard library. It replaces the sampled codebooks and temporary encoder previously used in `tests/test_pipeline.py`.

## Run and verify

Activate your own Python virtual environment and install NumPy as described in the [README setup](../README.md#setup). From the repository root, run:

```sh
python -m unittest tests.test_kmeans tests.test_pq -v
python -m unittest discover -v
python -m examples.pq_demo
```

The k-means and PQ tests were verified with Python 3.13.1 and NumPy 2.5.5. The SIFT1M preparation scripts have separate dependencies listed in the README. The demo uses independently sampled synthetic training, database, and query rows.

## Files and responsibilities

| File | Responsibility |
|---|---|
| `src/kmeans.py` | k-means++ / random initialization, blocked assignment, Lloyd center updates, convergence and diagnostics |
| `src/product_quantization.py` | Per-subspace training, database encoding and reconstruction |
| `tests/test_kmeans.py` | Independent distance/mean oracles, convergence, repeatability, duplicate data and validation |
| `tests/test_pq.py` | Encoding/reconstruction, uint8 boundary, ADC and benchmark compatibility |
| `tests/test_pipeline.py` | Group pipeline now uses the trained PQ class rather than temporary sample centers |
| `examples/pq_demo.py` | Complete small training-to-search example with measured timing |

## API and shapes

```python
from src.kmeans import KMeans, fit_kmeans
from src.product_quantization import ProductQuantizer
from src.adc import adc_search_batch

# Standalone clustering on a 2-D numeric array.
km = KMeans(n_clusters=16, seed=42, max_iter=30, batch_size=1024).fit(X_train)
centers = km.centroids           # (16, D), float32
labels = km.predict(X_database)  # (N,), integer
# Alternative if only centers are needed:
centers = fit_kmeans(X_train, K=16, seed=42, max_iter=30)

# For D=128, m=8 gives 16-dimensional subspaces.
pq = ProductQuantizer(m=8, k=256, seed=42, max_iter=30, batch_size=1024)
pq.fit(X_train)
codes = pq.encode(X_database)
reconstructed = pq.reconstruct(codes)
ids, distances = adc_search_batch(codes, pq.centroids, X_query, k=10)
```

| Object | Shape | Storage |
|---|---|---|
| Training input | `(N_train, D)` | Converted to float32; must be finite |
| Database input | `(N, D)` | Same feature dimension as training |
| `pq.centroids` | `(m, k, D/m)` | float32 |
| `pq.codebooks` | Same array as `pq.centroids` | Alias, not a second copy |
| `codes` | `(N, m)` | uint8 |
| Reconstructed database | `(N, D)` | float32; create only when needed for validation |
| ADC results | `(Q, top_k)` | Database row IDs and approximate squared distances |

`ProductQuantizer.k` means centers per subspace, while `adc_search_batch(..., k=10)` means returned neighbors. The existing ADC code calls the former `kstar`.

`encode()` returns codes; it does not add them to an index or retain the original vectors. To search later, retain both codes and centroids. They can be persisted with `np.savez('index.npz', codes=codes, centroids=pq.centroids)` and loaded with `np.load(..., allow_pickle=False)` for direct use with `adc_search_batch`. Preserve external row-ID mappings if the database is reordered.

## Algorithm decisions

- **Initialization:** default k-means++ selects the first training row uniformly, then samples with probability proportional to distance squared to the nearest selected center. `init='random'` selects distinct rows uniformly instead. If all remaining distances are zero, select an unused row; repeated center values are valid for duplicate data.
- **Assignment:** each row goes to its nearest center. Equal computed distances choose the lowest center index. Assignment processes at most `batch_size` rows at a time and reduces the block size when its difference buffer would exceed 32 MiB.
- **Numerics:** the model classes store float32 centroids to match ADC and memory accounting. They use direct float64 differences and float64 mean accumulation. The standalone `kmeans` and `assign_clusters` functions also keep float64 input precision. Results are reproducible with fixed seeds in the same environment.
- **Empty clusters:** retain the previous center. This is deterministic and avoids undefined means; it can leave fewer than k occupied clusters, especially for duplicate-heavy data. Reinitializing empty clusters is a possible later experiment.
- **Stopping:** stop when the largest center's L2 displacement is `<= tol` (absolute units), or after `max_iter` center updates. This does not guarantee a globally optimal clustering.
- **Final assignment:** labels and inertia are recomputed after each update, so returned labels correspond to returned centers even when the iteration budget expires.
- **PQ:** split contiguous feature groups and train independent k-means models. `D % m` must be zero. `SeedSequence(seed)` creates reproducible subspace seeds; they are exposed as `subspace_seeds_`.
- **Code range:** support `1 <= k <= 256`, using uint8 even when k is smaller than 256. There is no bit-packing. This matches the current benchmark's one-byte-per-subspace memory formula.
- **Inputs:** reject empty training sets, nonfinite values, inconsistent dimensions, `k > N_train`, invalid settings and invalid reconstruction codes. Empty encode/reconstruct batches are supported with the correct dimensional shape.

## Diagnostics and training time

Standalone `KMeans` exposes `labels_`, `n_iter_`, `inertia_` and `inertia_history_`. Inertia is the sum of squared distances to assigned centers, not its square root or per-vector average. History includes initial assignment SSE, followed by one SSE per update.

`ProductQuantizer` exposes `n_iter_` and `inertia_history_` as lists per subspace; `inertia_` is their final SSE sum. It does not retain the per-subspace KMeans objects or training labels after fitting. Codebook storage is exactly `pq.centroids.nbytes`. Small diagnostics are Python metadata; the existing benchmark counts numerical index payload, not total process RSS or Python-object overhead.

Measure `fit` and `encode` independently with the existing `Timer`; pass their sum to `benchmark_adc(index_time_s=...)`. Start with the demo before increasing to 50k training rows and the full sweep. K-means++ and repeated Lloyd assignments can be expensive on CPU; benchmark a representative configuration first.

## Integration and remaining group work

The pipeline's synthetic test uses separate training and database draws. Its optional SIFT smoke test trains on 1024 database-source rows disjoint from the 2000 searched rows and recomputes exact neighbors for that subset. It deliberately uses a small k=16, five-iteration setup; formal experiments should use the agreed official split, fixed subset indices and full parameter configuration.

Existing ADC top-k selection uses `argpartition`; sorting its selected candidates stably does not specify which IDs win a boundary tie. These new modules do not change the ADC owner's code. The group should agree on a tie policy before final recall comparisons. The existing benchmark reports the median of timing repetitions and a numeric payload estimate; experiment documentation must match that, or the evaluation owner should extend reporting.

No real SIFT data are present in this checkout, so SIFT-dependent tests remain skipped. Passing synthetic tests is not a claim about SIFT recall or final experiment runtime. Full experimental sweeps and the final report remain group tasks.

This implementation was developed with AI assistance. Review and understand the code, record actual participant work, and follow the course's disclosure requirements.
