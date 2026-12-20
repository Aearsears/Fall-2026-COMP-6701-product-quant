"""Compare historical SIFT1M runs with matched single-query scans."""
import csv
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

out = Path(sys.argv[1] if len(sys.argv) > 1 else 'results/batch1')
sizes = [10000, 50000, 100000, 500000, 900000]
widths = [0, 4, 8, 16, 32]


def read(path, methods):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    data = {(int(r['n_database']), int(r['m'])): r for r in rows}
    assert len(data) == len(rows)
    assert set(data) == {(n, m) for n in sizes for m in methods}
    return data


def ms(row):
    return float(row['ms_per_query'])


old = read(Path('results/sift.csv'), widths)
new = read(out/'sift.csv', widths)
control = read(out/'exact8.csv', [0])
rows = []
for n in sizes:
    for m in widths:
        a, b = old[n, m], new[n, m]
        for k in ('method', 'seed', 'k', 'n_train', 'n_queries', 'kstar', 'total_bytes', 'dim'):
            assert a[k] == b[k], (n, m, k)
        assert float(control[n, 0]['recall_at_k']) == 1
        rows.append(dict(vectors=n, method=f'PQ-{m}' if m else 'Exact',
                         original_batch=1 if m else 8, new_batch=1,
                         original_ms=ms(a), new_ms=ms(b), change_pct=100*(ms(b)/ms(a)-1),
                         control_exact8_ms=ms(control[n, 0]),
                         original_speedup=ms(old[n, 0])/ms(a),
                         new_speedup=ms(new[n, 0])/ms(b),
                         original_recall=float(a['recall_at_k']), new_recall=float(b['recall_at_k']),
                         stored_bytes=int(b['total_bytes']), original_build_s=a['index_time_s'],
                         new_build_s=b['index_time_s']))
with (out/'comparison.csv').open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
print('Recall changes:', sum(r['original_recall'] != r['new_recall'] for r in rows))
print('ADC runtime change range (%)',np.percentile([r['change_pct'] for r in rows if r['original_batch']==1],[0,50,100]))
for n in sizes:
    print(n, 'exact 8 old/current, 1 current, ADC 1 current:',
          *[round(ms(r),3) for r in [old[n,0],control[n,0],*[new[n,m] for m in widths]]])

navy, teal = '#17364B', '#007970'
fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), gridspec_kw={'width_ratios':[1,1.15]})
fig.subplots_adjust(left=.09, right=.95, top=.76, bottom=.21, wspace=.39)
fig.text(.035,.91,'SIFT1M search time per query',fontsize=20,weight='bold',color=navy)
fig.text(.035,.84,'Median of three 100-query passes on CPU. ADC processes one query at a time in both runs.',fontsize=11,color=navy)
for ax, key, labels, title in [(axes[0],'Exact',[f'{n//1000}k' for n in sizes],'Exact search by database size'),
                               (axes[1],'All',['Exact','PQ 4 B','PQ 8 B','PQ 16 B','PQ 32 B'],'All methods at 900k vectors')]:
    subset=[r for r in rows if (r['method']=='Exact' if key=='Exact' else r['vectors']==900000)]
    y=np.arange(len(labels))
    for offset,field,col in [(-.18,'original_ms',navy),(.18,'new_ms',teal)]:
        bars=ax.barh(y+offset,[r[field] for r in subset],height=.31,color=col)
        ax.bar_label(bars,fmt='%.2f',padding=4,fontsize=9,color=col)
    ax.set_yticks(y,labels)
    ax.invert_yaxis()
    ax.set_title(title,loc='left',weight='bold',color=navy,pad=12)
    ax.set_xlabel('Milliseconds per query (lower is faster)')
    ax.margins(x=.23)
    ax.set_axisbelow(True)
    ax.grid(axis='x',color='#e3eaed')
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=5)
fig.legend(axes[0].containers,['Original (exact batch 8)','Rerun (exact batch 1)'],ncol=2,loc='lower center',frameon=False)
fig.savefig(out/'comparison.png',dpi=170)
