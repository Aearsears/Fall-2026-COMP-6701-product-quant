"""Matched batch-8 SIFT1M search."""
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from run_experiments import SIZES, WIDTHS, TRAIN, QUERIES, KSTAR, SEED, check_tie_breaking
from src.adc import _select, _check_codes, build_adc_lut, adc_search
from src.benchmark import benchmark_exact, _exact_knn, memory_report, write_row
from src.metrics import recall_at_k
from src.product_quantization import train_pq, encode_pq


def scan(codes, tables, k):
    """One code lookup reads a vector of distances across the query batch."""
    m, centers, batch = tables.shape
    _check_codes(codes, m, centers)
    scores = np.empty((len(codes), batch), dtype=tables.dtype)
    for start in range(0, len(codes), 65536):
        part = codes[start:start+65536]
        block = scores[start:start+len(part)]
        block.fill(0)
        for j in range(m):
            block += np.take(tables[j], part[:, j], axis=0, mode='clip')
    return np.stack([_select(col, k) for col in scores.T])


def batch_search(codes, centers, queries, k=10):
    begin = perf_counter()
    # Keep the original floating point operations when building each table.
    tables = np.stack([build_adc_lut(q, centers) for q in queries], axis=-1)
    split = perf_counter()
    ids = scan(codes, tables, k)
    return ids, split-begin, perf_counter()-split


def main():
    out = Path(sys.argv[1] if len(sys.argv)>1 else 'results/batch8/sift.csv')
    if out.exists():
        raise SystemExit('Choose a fresh output file')
    check_tie_breaking()
    x = np.load('data/sift1m_database.npy', mmap_mode='r')
    q = np.load('data/sift1m_queries.npy', mmap_mode='r')[:QUERIES]
    assert len(x) >= TRAIN+max(SIZES) and len(q)==QUERIES
    truth = {}
    for n in SIZES:
        truth[n] = _exact_knn(x[:n], q, 10, query_chunk=8)
        row = benchmark_exact(x[:n], q, truth[n], k=10, repeat=3, dataset='sift1m')
        assert row['recall_at_k']==1
        write_row(out, row)
        print('Exact', n, row['ms_per_query'], flush=True)
    for m in WIDTHS:
        start = perf_counter()
        centers = train_pq(x[-TRAIN:], m, KSTAR, random_state=SEED)
        training = perf_counter()-start
        for n in SIZES:
            start = perf_counter()
            codes = encode_pq(x[:n], centers)
            encoding = perf_counter()-start
            batch_search(codes, centers, q[:1])
            passes = []
            for _ in range(3):
                lut = search = 0.
                ids = np.empty_like(truth[n])
                for i in range(0,len(q),8):
                    ids[i:i+8], a, b = batch_search(codes, centers, q[i:i+8])
                    lut += a
                    search += b
                passes.append((lut+search,lut,search))
            total,lut,search = sorted(passes)[1]
            # Verify both full and partial batches against the original ADC.
            for i in (0,7,96,99):
                ref = adc_search(codes, build_adc_lut(q[i],centers),10)[0]
                np.testing.assert_array_equal(ids[i],ref)
            row = dict(method='ADC',dataset='sift1m',n_database=n,n_train=TRAIN,
                       dim=x.shape[1],m=m,kstar=KSTAR,k=10,n_queries=len(q),
                       recall_at_k=recall_at_k(ids,truth[n],10),train_time_s=training,
                       encode_time_s=encoding,index_time_s=training+encoding,
                       query_time_s=total,ms_per_query=1000*total/len(q),
                       lut_time_s=lut,scan_time_s=search,seed=SEED,**memory_report(codes,centers))
            write_row(out,row)
            print(m,n,row['ms_per_query'],row['recall_at_k'],flush=True)


if __name__ == '__main__':
    main()
