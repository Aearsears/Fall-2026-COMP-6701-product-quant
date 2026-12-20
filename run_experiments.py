"""CPU SIFT1M comparison. Run from the repository root after data preparation."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from src.benchmark import _exact_knn, benchmark_adc, benchmark_exact, write_row
from src.product_quantization import encode_pq, train_pq

SIZES = (10_000, 50_000, 100_000, 500_000, 900_000)
WIDTHS = (4, 8, 16, 32)
TRAIN, QUERIES, KSTAR, SEED = 5000, 100, 256, 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('results/sift.csv'))
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Choose a fresh --out path to preserve earlier results.')
    x = np.load('data/sift1m_database.npy', mmap_mode='r')
    q = np.load('data/sift1m_queries.npy', mmap_mode='r')[:QUERIES]
    assert len(x) >= max(SIZES) + TRAIN and len(q) == QUERIES
    assert x.dtype == np.float32 and x.shape[1] == 128
    settings = dict(k=10, repeat=3, dataset='sift1m', seed=SEED)
    truth = {}
    for n in SIZES:
        truth[n] = _exact_knn(x[:n], q, 10)
        row = benchmark_exact(x[:n], q, truth[n], **settings)
        assert row['recall_at_k'] == 1
        write_row(args.out, row)
        print('Exact', n, row['ms_per_query'], flush=True)
    for m in WIDTHS:
        start = perf_counter()
        centers = train_pq(x[-TRAIN:], m, KSTAR, random_state=SEED)
        training = perf_counter() - start
        print('Trained', m, training, flush=True)
        for n in SIZES:
            start = perf_counter()
            codes = encode_pq(x[:n], centers)
            encoding = perf_counter() - start
            row = benchmark_adc(codes, centers, q, truth[n], n_train=TRAIN,
                                train_time_s=training, encode_time_s=encoding,
                                id_bytes=0, keep_original=False, **settings)
            assert row['total_bytes'] == n*m + KSTAR*128*4
            write_row(args.out, row)
            print(m, n, row['recall_at_k'], row['ms_per_query'], flush=True)


if __name__ == '__main__':
    main()
