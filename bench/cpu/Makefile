CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra
OMPFLAGS ?= -fopenmp
# Both packers round the FP32 product before adding 0.5, including tails.
QUANTFLAGS = -ffp-contract=off

.PHONY: all clean check bench selftest subset-check

all: cpu_bench binary_engine

cpu_bench: bench.o kernel.o kernel_scalar.o
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) $^ -o $@

binary_engine: infer_main.o engine.o kernel.o kernel_scalar.o
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) $^ -o $@

bench.o: bench.cpp kernel.h
	$(CXX) $(CXXFLAGS) -c $< -o $@

infer_main.o: infer_main.cpp engine.h kernel.h
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) -c $< -o $@

engine.o: engine.cpp engine.h kernel.h
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) -c $< -o $@

kernel.o: kernel.cpp kernel.h
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) $(QUANTFLAGS) -mavx512f -mavx512vpopcntdq -c $< -o $@

kernel_scalar.o: kernel_scalar.cpp kernel.h
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) $(QUANTFLAGS) -c $< -o $@

check: cpu_bench
	./cpu_bench --check

bench: cpu_bench
	./cpu_bench --bench

selftest: binary_engine
	./binary_engine --self-test

clean:
	rm -f cpu_bench binary_engine check_subset bench.o infer_main.o engine.o kernel.o kernel_scalar.o

check_subset: check_subset.cpp engine.h kernel.h engine.o kernel.o kernel_scalar.o
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) $< engine.o kernel.o kernel_scalar.o -o $@

subset-check: check_subset
	OMP_WAIT_POLICY=PASSIVE python3 check_subset.py
