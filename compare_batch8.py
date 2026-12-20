"""Compare timed runs, checking recall and stored sizes before reporting speed."""
import csv
from pathlib import Path
from run_experiments import SIZES, WIDTHS

def read(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    by_key = {(int(r['n_database']), int(r['m'])):r for r in rows}
    assert len(rows) == len(by_key) == 25
    return by_key

original, single, batched = map(read, ('results/sift.csv','results/batch1/sift.csv','results/batch8/sift.csv'))
rows = []
for n in SIZES:
    for m in (0,*WIDTHS):
        a,b,c = (d[n,m] for d in (original,single,batched))
        for key in ('n_train','n_queries','kstar','k','seed','total_bytes','dim','method'):
            assert a[key]==b[key]==c[key]
        assert float(a['recall_at_k'])==float(b['recall_at_k'])==float(c['recall_at_k'])
        t0,t1,t8 = [float(r['ms_per_query']) for r in (a,b,c)]
        ratio = float(batched[n,0]['ms_per_query'])/t8
        rows.append(dict(n=n,method='Exact' if not m else f'PQ-{m}',original_ms=t0,
                         batch1_ms=t1,batch8_ms=t8,batch1_over_batch8=t1/t8,
                         batch8_exact_over_method=ratio,recall=float(c['recall_at_k']),
                         total_bytes=c['total_bytes']))
        print(n,m,round(t8,3),round(t1/t8,2),round(ratio,2))
with Path('results/batch8/comparison.csv').open('w') as f:
    writer = csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
