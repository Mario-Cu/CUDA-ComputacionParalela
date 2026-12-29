# One search, three kinds of parallelism

Finds where hundreds of short DNA patterns appear in a sequence of millions of letters, by brute force, and solves it three times: with **OpenMP** threads, **MPI** processes and a **CUDA** GPU.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/split-dark.svg">
  <img src="docs/split-light.svg" alt="OpenMP gives each thread some patterns and lets it scan the whole sequence. MPI gives each process a piece of the sequence and passes matches cut by a border to the neighbour. CUDA starts one GPU thread per position and keeps the lowest full match.">
</picture>

## The problem

For each pattern, try every starting position and compare letter by letter until one differs. The first full match counts. The program then reports:

- how many patterns were found, and where;
- how many patterns cover each position;
- the longest pattern over each position (sequential and OpenMP only).

It prints these as checksums, so two versions can be compared at a glance.

## How each version divides the work

| | What is divided | What needs care |
|---|---|---|
| [**OpenMP**](openmp/align_omp.c) | The patterns | Two threads may add to the same position, so that update is a critical section |
| [**MPI**](mpi/align_mpi.c) | The sequence. Each process generates only its own piece | A match can start in one piece and end in another. The process sends the pattern, how much of it matched and where it started; the next one continues. At the end, `MPI_Reduce` keeps the lowest position |
| [**CUDA**](cuda/align_cuda.cu) | The starting positions, one GPU thread each | Threads finish in any order, so `atomicMin` keeps the first match. The sums are tree reductions in shared memory |

## What you gain

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/speedup-dark.svg">
  <img src="docs/speedup-light.svg" alt="Speed-up with 1 to 4 workers. With 4 workers and patterns that are not there, OpenMP reaches 3.9 and MPI 2.4. With patterns that are there, OpenMP reaches 3.0 and MPI 2.0.">
</picture>

Two inputs, because they behave very differently:

- **Patterns that are not there.** Everybody has to look at everything, so the work splits evenly. OpenMP gets very close to the ideal: 3.9× with 4 threads. MPI stalls between 3 and 4 processes on this machine, although its best run with 4 reached 3.0×.
- **Patterns that are there.** The search can stop at the first match, but only for whoever finds it. In MPI the other processes keep scanning their own piece, so two processes are only 1.2× faster than one. In OpenMP each thread gets the same number of patterns, but not the same amount of scanning.

| Seconds, median of 7 runs | Patterns not there | Patterns there |
|---|---:|---:|
| Sequential | 3.46 | 2.21 |
| OpenMP, 1 thread | 3.33 | 2.01 |
| OpenMP, 4 threads | **0.85** | **0.67** |
| MPI, 1 process | 3.07 | 1.59 |
| MPI, 4 processes | **1.27** | **0.81** |

<sub>3,000,000 letters and 300 patterns of about 100 letters. Virtual machine with 4 cores of an Intel Xeon at 2.30 GHz, GCC 13.3 with `-O3`, Open MPI 4.1.6. It is a shared machine, so times vary between runs: every run is in <a href="bench/results.csv">bench/results.csv</a>. MPI starts from a lower time because it does not compute the longest pattern per position, so compare it with itself and not with OpenMP.</sub>

**CUDA has no times here.** That machine has no GPU: the code builds with CUDA 12.0, but it has not been run or measured there.

## Try it

You need GCC and Open MPI (`sudo apt install build-essential openmpi-bin libopenmpi-dev`), and the CUDA toolkit for the GPU version.

```bash
make all     # sequential, OpenMP and MPI
make cuda    # GPU version
make test    # every version against the sequential one
make bench   # measure your own machine
```

To run one by hand:

```bash
args="3000000 0.25 0.25 0.25 300 100 10 0 0 0 0 0 M 1"
build/align_seq $args
OMP_NUM_THREADS=4 build/align_omp $args
mpirun -np 4 build/align_mpi $args
```

<details>
<summary>What the 14 arguments mean</summary>

| | Argument |
|---|---|
| 1 | Length of the sequence |
| 2–4 | Probability of G, C and A (T is the rest) |
| 5–7 | Random patterns: how many, mean length, deviation |
| 8–10 | Patterns copied from the sequence: how many, mean length, deviation |
| 11–12 | Where those are copied from: mean position, deviation |
| 13 | Order: `B` copied ones first, `A` copied ones last, `M` mixed |
| 14 | Random seed |

</details>

`make test` runs 8 inputs with 1 to 4 threads and processes, including patterns longer than the piece of one process and repetitive sequences with several matches across a border. It also checks CUDA if you have built it.

## Credits

Coursework for Parallel Computing, Computer Engineering degree, University of Valladolid, 2023/2024.

The assignment, the sequential version, the random generator and the frame of each program are by Arturo Gonzalez-Escribano (Grupo Trasgo, University of Valladolid), and their notices are kept in the files. The parallel versions are by Mario Cobreros.
