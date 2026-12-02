"""Print a comparison from a published result folder or one fresh runner output."""
import argparse
import csv
from pathlib import Path
import statistics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    with (args.folder / 'summary.csv').open(newline='') as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        parser.error('summary.csv is empty')
    groups = {}
    baselines = {}
    for row in rows:
        run = row.get('run_id', 'single-run')
        if row['method'] == 'exact':
            baselines[run] = float(row['median_ms_per_query'])
        groups.setdefault(row['method'], []).append(row)
    print('Recall is the current search function output; inspect manifest.json for tie diagnostics.')
    print('Time = mean of per-run medians. SD = sample SD across training seeds (n/a for one).')
    print('| Method | Runs | Recall mean +/- SD | Recall range | ms/query | Paired speedup | Bytes | Build s |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    for method, records in groups.items():
        seeds = [r['seed'] for r in records]
        if len(set(seeds)) != len(seeds):
            parser.error(f'{method}: duplicate seeds; select one run per seed before aggregating')
        settings = {(r['n_database'], r['n_train'], r['n_queries'], r['dim'],
                     r['m'], r['kstar'], r['top_k'], r['query_repeats']) for r in records}
        if len(settings) != 1:
            parser.error(f'{method}: mixed settings; compare separate experiment folders')
        recalls = [float(r['recall_at_10']) for r in records]
        times = [float(r['median_ms_per_query']) for r in records]
        sizes = {int(r['total_representation_bytes']) for r in records}
        if len(sizes) != 1:
            parser.error(f'{method}: representation bytes differ between runs')
        speedups = [baselines[r.get('run_id', 'single-run')] / t for r,t in zip(records,times)]
        builds = [float(r['index_time_s']) for r in records if r['index_time_s']]
        sd = f'{100*statistics.stdev(recalls):.2f}%' if len(recalls) > 1 else 'n/a'
        build = f'{statistics.mean(builds):.3f}' if builds else 'n/a'
        print(f'| {method} | {len(records)} | {100*statistics.mean(recalls):.2f}% +/- {sd} | '
              f'{100*min(recalls):.1f}-{100*max(recalls):.1f}% | {statistics.mean(times):.6f} | '
              f'{statistics.mean(speedups):.3f}x | {sizes.pop()} | {build} |')


if __name__ == '__main__':
    main()
