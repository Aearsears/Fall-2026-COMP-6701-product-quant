# Supplementary scaling and held-out queries

The supplementary study extends the [preliminary 10,000-vector comparisons](#preliminary-10000-vector-results)
with a size sweep at 10,000, 25,000, 50,000 and 100,000 database vectors.
At the two endpoints, it tests seeds 0, 21 and 42 on the original 100
queries and 100 held-out queries. It uses an 8-byte code with 256
centroids per block and 4,096 fixed training rows outside every searched
prefix.

| Database vectors | Original mean Recall@10 | Held-out mean Recall@10 | Held-out ADC speedup |
|---:|---:|---:|---:|
| 10,000 | 54.5% | 50.0% | 0.85–0.90× |
| 100,000 | 41.7% | 37.7% | 1.43–1.50× |

ADC was slower at 10,000 vectors and faster at 100,000 on both query
sets for all three seeds. Separate query blocks produced different
absolute recall. Each speedup pairs exact and ADC timings from the
same run.

[Reproduction commands](../README.md#test-and-reproduce-the-supplementary-experiments)
cover the full sweep, the seed repeats and the held-out tests. Saved
runs are in the `scalability_*` and `held_out_*` directories here,
with one manifest and the raw timing repeats per run. These measurements
were recorded on [revision `be3fbc8`](https://github.com/Aearsears/Fall-2026-COMP-6701-product-quant/tree/be3fbc83eb8ce7f9b1d355d759962568c5652d88)
before the merge of the ADC tie-breaking fix. Use that revision to
reproduce the recorded ADC behavior.

# Preliminary 10,000-vector results

PQ stores compact approximations of vectors. These experiments measure how its settings affect **neighbour recovery, search time, construction time, and stored bytes**. Exact search supplies the correct neighbours and a runtime baseline.

## Setup

| Setting | Value |
|---|---|
| Database | 10,000 SIFT vectors, each containing 128 numbers |
| Database rows | `[0:10000]` |
| Training | 4,096 separate vectors, rows `[10000:14096]` |
| Queries | First 100 vectors from the separate query file |
| Returned neighbours | 10 per query |
| Training seed | 0 |
| Search timing | Median of five full-batch measurements after a warmup |
| Construction timing | One measured training-plus-encoding build after a warmup |

`m` is the number of parts per vector. `K` is the number of representative choices per part, named `kstar` in commands. Both comparisons use the same data selections and seed.

## Centroid-count comparison

[centroid_count_10k](centroid_count_10k/) keeps **m=8** and compares **K=16 versus 256**.

| Method | Recall@10 | Median ms/query | Speedup | Stored bytes | Indexing seconds |
|---|---:|---:|---:|---:|---:|
| exact | 100.0% | 0.191136 | 1.000x | 5,120,000 | n/a |
| ADC_m8_K16 | 26.3% | 0.197018 | 0.970x | 88,192 | 0.605 |
| ADC_m8_K256 | 51.1% | 0.204838 | 0.933x | 211,072 | 4.847 |

Increasing K improves recall from **26.3% to 51.1%**, a gain of **24.8 percentage points**. It also increases codebook size and indexing time. Both ADC settings have slightly higher median query times than their exact baseline in this run.

Code storage stays at 80,000 bytes because the implementation uses one byte per part ID for both K values. More centroid choices increase the shared codebook, not the number of ID bytes per vector.

## Compression comparison

[compression_10k](compression_10k/) keeps **K=256** and compares **m=4,8,16,32**.

| Method | Recall@10 | Median ms/query | Speedup | Stored bytes | Indexing seconds |
|---|---:|---:|---:|---:|---:|
| exact | 100.0% | 0.184594 | 1.000x | 5,120,000 | n/a |
| ADC_m4_K256 | 35.1% | 0.175204 | 1.054x | 171,072 | 2.692 |
| ADC_m8_K256 | 51.1% | 0.205132 | 0.900x | 211,072 | 4.833 |
| ADC_m16_K256 | 68.7% | 0.309915 | 0.596x | 291,072 | 6.438 |
| ADC_m32_K256 | 82.4% | 0.556624 | 0.332x | 451,072 | 15.605 |

Increasing m from 4 to 32 improves recall from **35.1% to 82.4%**, a gain of **47.3 percentage points**. Stored bytes increase from **171,072 to 451,072**, and median query time increases from **0.175 to 0.557 ms/query**.

More parts allow a more detailed approximation but require more stored IDs and lookup-table additions. Only m=4 has a lower median search time than exact search in this comparison. Its advantage is small: about **5.1% less query time**. That is an observed difference, not evidence that it will always be faster.

## How the numbers are calculated

### Recall@10: how many correct neighbours were recovered?

For each query, compare the ten returned IDs with the ten true nearest-neighbour IDs. Count their overlap, divide by ten, then average across queries.

With 100 queries and ten neighbours each, the denominator is 1,000 neighbour positions. A database ID can count for different queries; these are not necessarily 1,000 distinct vectors.

```text
Recall@10 (%) = recovered true neighbours / (queries × 10) × 100

m=8, K=256:
511 / (100 × 10) × 100 = 51.1%

m=32, K=256:
824 / 1,000 × 100 = 82.4%
```

51.1% means recovering **5.11 of the true ten neighbours per query on average**. Exact search scores 100% against its own correct-answer reference.

A change from 35.1% to 82.4% is:

```text
82.4 - 35.1 = 47.3 percentage points
```

Use “percentage points” for subtracting percentages; this is different from a relative percentage increase.

### Query time and speedup: is ADC faster?

```text
ms/query = batch time in seconds × 1,000 / number of queries
```

For example, a batch taking 0.020 seconds for 100 queries gives `0.020 × 1,000 / 100 = 0.200 ms/query`. The runner calculates this for five batches and takes the median.

```text
speedup = exact ms/query / ADC ms/query

Compression comparison, m=4:
0.184594 / 0.175204 ≈ 1.054x
```

A speedup above 1 means faster; below 1 means slower. For m=32, `0.184594 / 0.556624 ≈ 0.332x`, so ADC takes about three times as long as exact search.

To express a reduction in time as a percentage:

```text
time saved (%) = (exact time - ADC time) / exact time × 100

m=4:
(0.184594 - 0.175204) / 0.184594 × 100 ≈ 5.1%
```

Always use the exact baseline from the same table. The two experiments are timed separately, so their exact times differ. Raw repeats also matter: the centroid-count K=16 observations range from approximately 0.171 to 0.308 ms/query.

### Stored bytes: what is counted?

The original database stores 128 float32 values per vector; each takes four bytes:

```text
exact database bytes = vectors × dimensions × bytes per number
                     = 10,000 × 128 × 4
                     = 5,120,000 bytes
```

For these PQ settings, one byte stores each part's centroid ID:

```text
code bytes = vectors × parts

m=8:
10,000 × 8 = 80,000 bytes
```

The codebook contains m sets of K centroids, each centroid holding 128/m float32 numbers. The m factors cancel:

```text
codebook bytes = m × K × (128 / m) × 4
               = K × 128 × 4

K=256: 256 × 128 × 4 = 131,072 bytes
K=16:   16 × 128 × 4 =   8,192 bytes
```

Add codes and codebook to get the reported representation size:

```text
m=8, K=256: 80,000 + 131,072 = 211,072 bytes
m=8, K=16:  80,000 +   8,192 =  88,192 bytes
m=4, K=256: 40,000 + 131,072 = 171,072 bytes
```

The runner uses the arrays' actual byte counts. These formulas explain those counts for this representation; K=16 IDs are not packed into half-bytes.

### Memory reduction: how much was saved?

```text
reduction factor = exact bytes / PQ bytes

m=8, K=256:
5,120,000 / 211,072 ≈ 24.3x

bytes saved (%) = (1 - PQ bytes / exact bytes) × 100
                = (1 - 211,072 / 5,120,000) × 100
                ≈ 95.9%
```

Thus m=8 uses about **24.3 times less representation storage**, or **95.9% fewer bytes**, than the original database. This includes the codebook. It does not measure peak RAM: temporary benchmark arrays, extra IDs, metadata, and Python overhead are excluded. ADC does not retain the original database for searching. Any retained vectors or additional index structures must be counted separately.

### Indexing time: what does building the representation cost?

```text
indexing time = training time + encoding time

Compression comparison, m=8, K=256:
4.408351 + 0.424471 ≈ 4.832822 seconds
```

Training learns the codebook; encoding assigns centroid IDs to the database vectors. The table rounds the total to 4.833 seconds. This is one measured build, not a median of five builds. Search repeats measure something different.

## What can we conclude?

- **More centroid choices improved neighbour recovery.** At m=8, increasing K from 16 to 256 raised recall by 24.8 percentage points and increased construction cost and storage.
- **More parts improved neighbour recovery.** At K=256, increasing m from 4 to 32 raised recall by 47.3 percentage points while increasing query time and storage.
- **Compression saves substantial storage even when search is slower.** For example, m=8, K=256 saves about 95.9% of representation bytes, but its median query time is higher than exact search.
- **The choice depends on the requirement.** Among the measured PQ configurations, m=16 is the smallest meeting a 60% recall target. An 80% target requires m=32 among these settings, with a larger search-time cost.

These conclusions describe one seed and 100 fixed queries on a 10,000-vector database. They do not establish variation across training seeds, statistical significance, or behaviour at larger database sizes.

## Validation

Both comparisons complete and their outputs are readable by the summarizer. Exact distances are checked against a direct calculation; ADC distances are checked against distances to reconstructed vectors. Query outputs have the expected shape and repeat consistently. The records retain 15 individual timings for centroid count and 25 for compression.

These checks do not establish that every unit test passes. Selection between equally distant neighbours has a known limitation; the manifests retain diagnostic recall separately from the reported search-function recall. Do not mix those two measures.

## Read or reproduce the comparisons

Each folder contains `summary.csv` (the measurements), `query_repeats.csv` (individual timings), and `manifest.json` (settings, data selections, code identifiers, environment, and checks).

```bash
python experiments/summarize_results.py results/centroid_count_10k
python experiments/summarize_results.py results/compression_10k
```

To run the same settings:

```bash
python experiments/run_experiment.py --experiment paired_pilot --database-size 10000 --train-size 4096 --queries 100 --m 8 --kstar 16 256 --seed 0
python experiments/run_experiment.py --experiment compression --database-size 10000 --train-size 4096 --queries 100 --m 4 8 16 32 --kstar 256 --seed 0
```

Each invocation prints its own output folder under `results/`. Pass that folder to the same summarizer. Measurements may differ in timing between runs.

See the [scaling and held-out comparison above](#supplementary-scaling-and-held-out-queries) for the follow-up results.
