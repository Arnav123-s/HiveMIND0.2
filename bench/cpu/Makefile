CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra
.PHONY: all clean check bench
all: cpu_bench
cpu_bench: bench.o kernel.o
	$(CXX) $(CXXFLAGS) $^ -o $@
bench.o: bench.cpp kernel.h
	$(CXX) $(CXXFLAGS) -c $< -o $@
kernel.o: kernel.cpp kernel.h
	$(CXX) $(CXXFLAGS) -mavx512f -mavx512vpopcntdq -c $< -o $@
check: cpu_bench
	./cpu_bench --check
bench: cpu_bench
	./cpu_bench --bench
clean:
	rm -f cpu_bench bench.o kernel.o
