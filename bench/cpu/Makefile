CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra
OMPFLAGS ?= -fopenmp
# Both packers round the FP32 product before adding 0.5, including tails.
QUANTFLAGS = -ffp-contract=off
# Keep the baseline objects loadable on CPUs without any optional x86 ISA.
AVX512 ?= $(if $(findstring x86_64,$(shell $(CXX) -dumpmachine)),1,0)
ifeq ($(AVX512),1)
VECTORFLAGS = -mavx512f -mavx512vpopcntdq
else
VECTORFLAGS = -DHM_SCALAR_ONLY
endif

.PHONY: all clean check bench selftest check-device

all: cpu_bench binary_engine

cpu_bench: bench.o kernel.o kernel_scalar.o
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) $^ -o $@

binary_engine: infer_main.o engine.o device_plan.o kernel.o kernel_scalar.o
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) $^ -o $@

bench.o: bench.cpp kernel.h
	$(CXX) $(CXXFLAGS) -c $< -o $@

infer_main.o: infer_main.cpp engine.h device_plan.h kernel.h
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) -c $< -o $@

engine.o: engine.cpp engine.h device_plan.h kernel.h
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) -c $< -o $@

device_plan.o: device_plan.cpp device_plan.h kernel.h
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) -c $< -o $@

kernel.o: kernel.cpp kernel.h
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) $(QUANTFLAGS) $(VECTORFLAGS) -c $< -o $@

kernel_scalar.o: kernel_scalar.cpp kernel.h
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) $(QUANTFLAGS) -c $< -o $@

check: cpu_bench
	./cpu_bench --check

bench: cpu_bench
	./cpu_bench --bench

selftest: binary_engine
	./binary_engine --self-test

test_device_plan: test_device_plan.cpp engine.o device_plan.o kernel.o kernel_scalar.o
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) $^ -o $@

check-device: test_device_plan binary_engine
	./test_device_plan
	python3 -m pytest -q test_device_plan.py

clean:
	rm -f test_device_plan cpu_bench binary_engine bench.o infer_main.o engine.o device_plan.o kernel.o kernel_scalar.o
