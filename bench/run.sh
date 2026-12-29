#!/usr/bin/env bash
# Measures every CPU version and writes bench/results.csv, one row per run.
# Usage: bench/run.sh [repetitions]
set -euo pipefail
cd "$(dirname "$0")/.."
reps=${1:-7}
out=bench/results.csv
max=$(nproc)

absent="3000000 0.25 0.25 0.25 300 100 10 0 0 0 0 0 M 1"
present="3000000 0.25 0.25 0.25 0 0 0 300 100 10 1500000 500000 M 1"

seconds() { sed -n 's/^Time: //p'; }

echo "scenario,version,workers,seconds" > "$out"
# Repetitions outside, so that a slow moment does not fall on one version only
for _ in $(seq "$reps"); do
  for scenario in absent present; do
    args=${!scenario}
    # shellcheck disable=SC2086
    {
      echo "$scenario,sequential,1,$(build/align_seq $args | seconds)" >> "$out"
      for ((n = 1; n <= max; n++)); do
        echo "$scenario,openmp,$n,$(OMP_NUM_THREADS=$n build/align_omp $args | seconds)" >> "$out"
        echo "$scenario,mpi,$n,$(mpirun -np "$n" build/align_mpi $args | seconds)" >> "$out"
      done
    }
  done
done
echo "Written: $out"
