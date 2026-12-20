"""Generate a comparison chart from a complete benchmark CSV."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from run_experiments import SIZES, WIDTHS, TRAIN, QUERIES, KSTAR, SEED


def load(path):
    rows = {}
    with path.open(newline="") as handle:
        for r in csv.DictReader(handle):
            m, n = int(r["m"]), int(r["n_database"])
            assert (m, n) not in rows and int(r["k"]) == 10
            assert int(r["n_queries"]) == QUERIES and int(r["seed"]) == SEED
            assert r["method"] == ("ADC" if m else "exact")
            assert int(r["total_bytes"]) == (n*m + KSTAR*512 if m else n*512)
            if m:
                assert int(r["n_train"]) == TRAIN and int(r["kstar"]) == KSTAR
                assert np.isclose(float(r["index_time_s"]),
                                  float(r["train_time_s"]) + float(r["encode_time_s"]))
            else:
                assert float(r["recall_at_k"]) == 1
            assert 0 <= float(r["recall_at_k"]) <= 1
            rows[m, n] = r
    assert set(rows) == {(m, n) for m in (0, *WIDTHS) for n in SIZES}
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=Path("results/sift.csv"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    rows = load(args.csv)
    args.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42, "text.color": "#193449",
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, grid = plt.subplots(2, 2, figsize=(8.6, 4.85))
    metrics = [("recall_at_k", "Recall@10 (%)", 100),
               ("ms_per_query", "Search time (ms/query)", 1),
               ("total_bytes", "Stored index (MB)", 1e-6),
               ("index_time_s", "Training + encoding (s)", 1)]
    styles = ["#263647", "#087d77", "#2266c4", "#c45711", "#864697"]
    for m, color, marker in zip((0, *WIDTHS), styles, "os^Dv"):
        label = f"PQ {m} B" if m else "Exact"
        for ax, (key, title, scale) in zip(grid.flat, metrics):
            if key == "index_time_s" and not m:
                continue
            values = [float(rows[m, n][key])*scale for n in SIZES]
            ax.plot(SIZES, values, label=label, marker=marker, markersize=4,
                    color=color, ls="-" if m else "--", lw=1.55)
    for ax, (key, title, _) in zip(grid.flat, metrics):
        ax.set_title(title, loc="left", fontsize=11, weight="bold")
        ax.set_xscale("log")
        ax.set_xticks(SIZES, [f"{n//1000}k" for n in SIZES])
        if key == "recall_at_k":
            ax.set_ylim(0, 106)
        else:
            ax.set_yscale("log")
        ax.grid(axis="y", color="#dee5ea")
        ax.set_axisbelow(True)
        ax.minorticks_off()
        ax.tick_params(length=0, pad=5, labelsize=9)
        for edge in ax.spines.values():
            edge.set_color("#c8d3da")
    fig.legend(*grid[0, 0].get_legend_handles_labels(), loc="upper center",
               ncol=5, frameon=False, columnspacing=1.5)
    fig.subplots_adjust(left=.065, right=.98, top=.85, bottom=.125, wspace=.21, hspace=.55)
    fig.text(.52, .016, "Database size (vectors)", ha="center")
    fig.savefig(args.out / "comparison.png", dpi=180, bbox_inches="tight")


if __name__ == "__main__":
    main()
