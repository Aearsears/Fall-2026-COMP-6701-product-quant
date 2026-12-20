"""Verify exact neighbors independently by direct subtraction on all query sets."""
import numpy as np
from run_experiments import SIZES, QUERIES
from src.benchmark import _exact_knn

def main():
    x = np.load('data/sift1m_database.npy', mmap_mode='r')
    q = np.load('data/sift1m_queries.npy', mmap_mode='r')[:QUERIES]
    predictions = {n: _exact_knn(x[:n], q, 10) for n in SIZES}
    ties = dict.fromkeys(SIZES, 0)
    for i, query in enumerate(q):
        d = np.empty(max(SIZES), dtype=np.float64)
        for start in range(0, len(d), 8192):
            end = min(start+8192, len(d))
            delta = np.subtract(x[start:end], query, dtype=np.float64)
            d[start:end] = np.einsum('ij,ij->i', delta, delta)
        for n in SIZES:
            best = np.sort(np.partition(d[:n], 10)[:11])
            ids = predictions[n][i]
            assert len(set(ids)) == 10 and ids.min() >= 0 and ids.max() < n
            np.testing.assert_array_equal(d[ids], best[:10])
            ties[n] += int(best[9] == best[10])
    print('Verified', len(SIZES)*len(q), 'top-10 distance lists. Cutoff ties:', ties)

if __name__ == '__main__':
    main()
