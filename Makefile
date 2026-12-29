# Exact sequence alignment: sequential, OpenMP, MPI and CUDA

CC     ?= gcc
MPICC  ?= mpicc
NVCC   ?= nvcc
CFLAGS ?= -O3 -Wall
CPPFLAGS += -Icommon
B := build

.PHONY: help all cuda test bench clean

help:
	@echo "make all    build the sequential, OpenMP and MPI versions in $(B)/"
	@echo "make cuda   build the CUDA version (needs nvcc)"
	@echo "make test   compare every version with the sequential one"
	@echo "make bench  measure this machine and write bench/results.csv"
	@echo "make clean  remove $(B)/"

all: $(B)/align_seq $(B)/align_omp $(B)/align_mpi

cuda: $(B)/align_cuda

$(B)/align_seq: sequential/align.c common/rng.c | $(B)
	$(CC) $(CFLAGS) $(CPPFLAGS) $< -lm -o $@

$(B)/align_omp: openmp/align_omp.c common/rng.c | $(B)
	$(CC) $(CFLAGS) $(CPPFLAGS) -fopenmp $< -lm -o $@

$(B)/align_mpi: mpi/align_mpi.c common/rng.c | $(B)
	$(MPICC) $(CFLAGS) $(CPPFLAGS) $< -lm -o $@

$(B)/align_cuda: cuda/align_cuda.cu common/rng.c | $(B)
	$(NVCC) -O3 -std=c++11 $(CPPFLAGS) $< -lm -o $@

$(B):
	mkdir -p $@

test: all
	tests/check.sh

bench: all
	bench/run.sh

clean:
	rm -rf $(B)
