# Matched batch size 8 on SIFT1M

Prepare SIFT1M and activate the project environment. Run from the repository
root with the deterministic ADC tie-breaking fix (PR #10) in your source
tree. The runners use local Python sources and require no Git history.
Choose a fresh output directory to preserve the saved results.

Run `bash run_batch8.sh results/repeat8/sift.csv`.

The supplied sift.csv uses the original grid, disjoint 5,000-row training
slice and first 100 queries. Both methods use twelve groups of eight and
a final four. We report the median of three 100-query passes after warm-up,
divided by 100. These are amortized times, not individual request latency.

Exact search uses the existing eight-query matrix multiplication. ADC
constructs a separate table per query, stacks the tables along their query
axis, then looks up all eight contributions for each code in a shared scan.
It processes blocks of up to 65,536 rows, then selects top ten IDs per query.
For each PQ configuration the runner checks IDs at positions 0, 7, 96 and
99 against the original single-query ADC outside the timed region.

Run `python compare_batch8.py` to regenerate comparison.csv. The original
baseline used batches of eight for exact and one for ADC. batch1 and
batch8 use matched sizes. Ratios greater than one indicate faster batch-8
performance relative to the named baseline. Changes include the effect
of the new lookup implementation and memory layout. Index storage excludes
temporary search buffers, which increase with batch size.
