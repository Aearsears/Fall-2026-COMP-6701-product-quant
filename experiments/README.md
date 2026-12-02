# Run and understand the experiments

**How much memory can PQ save, and what does that cost in accuracy and search time?**

A SIFT vector is a list of 128 numbers describing an image feature. A query is another vector. We want the ten database vectors closest to it.

- **Exact search** uses every original database vector to find the correct neighbours.
- **K-means** learns representative vectors, called centroids, from training examples.
- **PQ** splits each vector into `m` parts. Each part is replaced by the ID of its closest representative, chosen from `K` centroids. The codebook stores the shared representatives.
- **ADC** keeps the query uncompressed. It calculates distances from query parts to centroids, stores these in lookup tables, and adds the entries selected by each database code. It scans all database codes.

For example, `m=8` divides a 128-number vector into eight parts of 16 numbers each. With `K=256`, each part has 256 possible representative IDs. One byte stores each ID, so a vector uses eight code bytes instead of 512 original float32 bytes, plus its share of the common codebook.

`K` is called `--kstar` in commands. It is different from the ten neighbours returned per query.

## Read the code in six steps

Start at `main()` near the bottom of `run_experiment.py`.

| Step | Function | Output |
|---|---|---|
| 1. Load vectors | `load_vectors` | Database, separate training examples, queries |
| 2. Find correct answers | `find_true_neighbors` | True ten nearest neighbours and their direct distances |
| 3. Train PQ | `train_and_encode` calls `train_pq` | Codebook of representative vector parts |
| 4. Encode database | `train_and_encode` calls `encode_pq` | Centroid IDs for each database vector |
| 5. Search | `time_searches` | Neighbour IDs and five timings per method |
| 6. Compare | `compare_results` | Recall, query time, construction time, and bytes |

`prepare_searches` sets up the exact method and PQ configurations. `check_searches` independently verifies distances. `save_results` writes the measurements and settings.

Exact squared distance means subtracting corresponding numbers, squaring each difference, and adding them:

```text
q = [1, 2], x = [4, 6]
squared distance = (1 - 4)^2 + (2 - 6)^2 = 9 + 16 = 25
```

The same calculation extends to 128 dimensions. Taking a square root is unnecessary for ranking because it preserves the order.

ADC adds distances for the representative selected in each part. For eight parts, an illustrative lookup might give:

```text
approximate squared distance = 2 + 5 + 1 + 3 + 2 + 4 + 1 + 2 = 20
```

These illustrative distances explain the calculation; they are not experiment measurements.

## Check the workflow

```bash
python -m unittest discover -v
python experiments/run_experiment.py --database-size 100 --train-size 32 --queries 3 --m 8 --kstar 16 --seed 0
```

## Run the comparisons

| Study | Change | Keep fixed | Status |
|---|---|---|---|
| Centroid count | K=16,256 | N=10,000; training=4,096; queries=100; m=8; seed=0 | Measured |
| Compression | m=4,8,16,32 | N=10,000; training=4,096; queries=100; K=256; seed=0 | Measured |
| Database size | N=10k,25k,50k,100k | Training rows, queries, m=8, K=256, seed | Planned |
| Training sensitivity | Seed or training-set size | Other settings and evaluation data | Planned |

The measured comparisons use database rows `[0:10000]`, training rows `[10000:14096]`, and the first 100 queries from the separate query file. Seed 0 controls training initialization. Exact answers are calculated for this database subset; the full million-vector ground truth would answer a different search problem.

Centroid-count comparison:

```bash
python experiments/run_experiment.py --experiment paired_pilot --database-size 10000 --train-size 4096 --queries 100 --m 8 --kstar 16 256 --seed 0
```

Compression comparison:

```bash
python experiments/run_experiment.py --experiment compression --database-size 10000 --train-size 4096 --queries 100 --m 4 8 16 32 --kstar 256 --seed 0
```

### Planned database-size comparison

Use `--train-start 100000` to keep training rows `[100000:104096]` outside every searched prefix, including the largest database. Keep the queries and seed fixed too. These training rows differ from the two measured comparisons above, so run all sizes in this study rather than mixing their results.

```bash
for n in 10000 25000 50000 100000; do
  python experiments/run_experiment.py --experiment scalability --database-size "$n" --train-start 100000 --train-size 4096 --queries 100 --m 8 --kstar 256 --seed 0 || break
done
```

The runner trains for each invocation. With identical training rows and seed, it repeats the same training procedure; it does not cache a codebook. Report training and encoding separately when interpreting construction costs. To study initialization later, repeat the complete comparison with another fixed seed, such as 21 or 42.

## Understand the measurements

**Recall@10** measures how many of the true ten neighbours ADC recovers, averaged across queries. It is retrieval accuracy, not classification accuracy.

**Query time** measures a full batch of queries, divided by the number of queries. Each method has a warmup and five timed batches, with method order rotated. The summary reports the middle timing after sorting the five values: the median. Loading, training, encoding, correct-answer generation, checking, and file writing are outside query timing.

**Indexing time** is training time plus encoding time. Each configuration has one construction warmup and one measured build. Five query repeats do not mean five independently trained models.

**Stored bytes** count the original database for exact search, or codes plus codebooks for ADC. They exclude temporary benchmark arrays, process RAM, extra IDs, and metadata. ADC does not retain the original database for searching. Include any retained vectors or added index structures if using extensions.

## Read and share an output

Each run prints its folder directly under `results/`. It contains:

| File | Purpose |
|---|---|
| `summary.csv` | Settings and summary measurements for each method |
| `query_repeats.csv` | Five individual timings per method |
| `manifest.json` | Data selections, code identifiers, environment, and validation details |

Read the measured comparisons:

```bash
python experiments/summarize_results.py results/centroid_count_10k
python experiments/summarize_results.py results/compression_10k
```

For a run you execute yourself, pass the folder printed by the runner instead. The summarizer reads saved measurements; it does not train a model or run searches.

## Draw a conclusion

1. State what changed and what stayed fixed.
2. Give the measured recall, query time, indexing time, and bytes.
3. Explain what improved and what became more costly.
4. Choose against a requirement, such as minimum recall or a memory budget.
5. State the limits: one seed, a fixed query subset, and the measured database size.

The parameters are our experimental choices.