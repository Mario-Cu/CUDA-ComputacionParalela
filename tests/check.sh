#!/usr/bin/env bash
# Runs every version on the same inputs and compares it with the sequential one.
# MPI and CUDA do not compute the fourth number (longest pattern per position).
set -uo pipefail
cd "$(dirname "$0")/.."

cases=(
  # The example of the assignment
  "70 0.1 0.3 0.35 100 5 5 30 15 50 15 80 M 123123"
  # Patterns longer than the piece of one process
  "20000 0.3 0.2 0.2 200 12 3 200 500 100 10000 5000 M 42"
  "60 0.25 0.25 0.25 10 4 1 40 45 10 10 10 A 9"
  # Repetitive sequences: one pattern matches several times across a boundary
  "20 0.9 0.05 0.025 5 3 3 56 4 3 10 6 B 15268"
  "50 0.6 0.2 0.1 8 4 3 23 10 3 25 16 A 175606"
  "97 0.9 0.05 0.025 11 6 3 42 32 3 48 32 B 476790"
  # Nothing to find
  "100000 0.25 0.25 0.25 100 60 5 0 0 0 0 0 M 3"
  # Larger, length not a multiple of the CUDA block
  "300001 0.25 0.25 0.25 100 9 2 100 200 20 150000 80000 M 11"
)
workers=(1 2 3 4)
failed=0 checks=0

result() { sed -n 's/^Result: //p'; }

check() { # name, expected, obtained
  checks=$((checks + 1))
  if [ "$2" != "$3" ]; then
    failed=$((failed + 1))
    echo "  FAIL $1: expected '$2', got '$3'"
  fi
}

[ -x build/align_cuda ] && cuda=yes || cuda=no

for args in "${cases[@]}"; do
  echo "$args"
  # shellcheck disable=SC2086
  {
    expected=$(build/align_seq $args | result)
    short=${expected%,*}
    [ -n "$expected" ] || { echo "  FAIL sequential: no result"; failed=$((failed + 1)); }
    for n in "${workers[@]}"; do
      check "OpenMP, $n threads" "$expected" "$(OMP_NUM_THREADS=$n build/align_omp $args | result)"
      check "MPI, $n processes" "$short" "$(mpirun --oversubscribe -np "$n" build/align_mpi $args | result)"
    done
    [ $cuda = yes ] && check "CUDA" "$short" "$(build/align_cuda $args | result)"
  }
done

[ $cuda = no ] && echo "CUDA skipped: build/align_cuda not found (make cuda)"
echo "$((checks - failed)) of $checks checks passed"
[ $failed -eq 0 ]
