#!/bin/bash
set -eu
out=${1:-results/batch1}
exec python run_experiments.py --single-query --out "$out/sift.csv"
