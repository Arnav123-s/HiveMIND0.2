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
	rm -f cpu_bench bench.o kernel.o libhm_cpu.so check_hm_cpu

libhm_cpu.so: hm_cpu.cpp hm_cpu.h kernel.h
	$(CXX) $(CXXFLAGS) -Wno-maybe-uninitialized -fPIC -shared -fopenmp hm_cpu.cpp -o $@

.PHONY: check-engine
check-engine: check_hm_cpu
	./check_hm_cpu
check_hm_cpu: check_hm_cpu.cpp hm_cpu.h libhm_cpu.so
	$(CXX) $(CXXFLAGS) check_hm_cpu.cpp -L. -lhm_cpu -Wl,-rpath,'$$ORIGIN' -o $@
