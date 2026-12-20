# SIFT1M comparison with one query per scan

Prepare SIFT1M and activate the project environment. Run from the repository
root with the deterministic ADC tie-breaking fix (PR #10) in your source
tree. The runners use local Python sources and require no Git history.
Choose a fresh output directory to preserve the saved results.

```sh
bash run_batch1.sh results/repeat1
python compare_batch1.py results/repeat1
```

- sift.csv contains the 25 new rows. Exact search and ADC each score one
  query at a time. The ten reference IDs come from the original exact method.
- exact8.csv contains five fresh exact controls, each measured before the
  batch-1 run for the same database size.
- comparison.csv pairs the old and new results by method and size. Positive
  change_pct means longer query time. Speedup is exact time divided by method
  time within that experiment. Values above 1 favor PQ.
- comparison.png compares the original and new medians.

For each of five prefixes, we used the same first 100 queries, one warm-up
query and the median of three timed passes. Exact search computes database
norms once per 100-query pass in both cases. These are amortized search
times, not end-to-end latency for separate requests. ADC still builds one
lookup table per query. Its timing differences reflect run variability.
Training used the last 5,000 vectors, seed 0 and 256 centroids per block.
Build time includes training plus encoding. Neither index stores explicit
IDs, and PQ retains no original vectors for search. See ../README.md for
the original protocol and tie handling.
