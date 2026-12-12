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
	rm -f cpu_bench bench.o kernel.o $(ENGINE_OBJECTS) libhm_cpu.so check_hm_cpu

# Keep dispatch and scalar code on the baseline ISA, even on wide hosts.
# The standalone PR36 cpu_bench above is an AVX-512-only experiment.
MACHINE := $(shell $(CXX) -dumpmachine)
ifneq (,$(filter x86_64%,$(MACHINE)))
BASE_ISA := -march=x86-64 -mno-avx -mno-popcnt
else ifneq (,$(filter aarch64% arm64%,$(MACHINE)))
BASE_ISA := -march=armv8-a+nosimd
SIMD_ISA := -march=armv8-a+simd
else ifneq (,$(filter arm%,$(MACHINE)))
BASE_ISA := -mfpu=vfp
SIMD_ISA := -mfpu=neon
endif
ENGINE_FLAGS = $(CXXFLAGS) $(BASE_ISA) -fno-fast-math -ffp-contract=off -fPIC -fopenmp
ENGINE_OBJECTS = hm_cpu.o hm_dispatch.o hm_simd.o hm_update.o
$(ENGINE_OBJECTS): %.o: %.cpp hm_cpu.h
	$(CXX) $(ENGINE_FLAGS) $(EXTRA_FLAGS) -c $< -o $@
hm_cpu.o hm_simd.o: kernel.h
hm_cpu.o hm_simd.o hm_update.o: hm_simd.h
hm_update.o: hm_update.h
hm_cpu.o hm_update.o: EXTRA_FLAGS += -Wno-maybe-uninitialized
hm_simd.o: EXTRA_FLAGS += $(SIMD_ISA)
libhm_cpu.so: $(ENGINE_OBJECTS)
	$(CXX) $(ENGINE_FLAGS) -shared $^ -o $@

.PHONY: check-engine
check-engine: check_hm_cpu
	./check_hm_cpu
	HM_CPU_DISABLE=avx512 ./check_hm_cpu
	HM_CPU_DISABLE=avx512,avx2,neon ./check_hm_cpu
check_hm_cpu: check_hm_cpu.cpp hm_cpu.h hm_update.h libhm_cpu.so
	$(CXX) $(ENGINE_FLAGS) check_hm_cpu.cpp -L. -lhm_cpu -Wl,-rpath,'$$ORIGIN' -o $@
