CXX ?= g++
.DEFAULT_GOAL := all
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra
# Use the compiler target, including when cross-compiling from x86.
TARGET := $(shell $(CXX) $(CXXFLAGS) -dumpmachine)
ARCH := $(firstword $(subst -, ,$(TARGET)))
ifneq (,$(findstring apple,$(TARGET)))
OMPFLAGS ?= -Wno-unknown-pragmas
else
OMPFLAGS ?= -fopenmp
endif

KERNELS = dispatch.o kernel_scalar.o prefill.o
# AVX512=0 retains W11's portable, vector-free test build.
ifeq ($(AVX512),0)
dispatch.o: ISA = -DHM_SCALAR_ONLY
else
ifneq (,$(filter x86_64 i386 i486 i586 i686,$(ARCH)))
KERNELS += kernel.o kernel_avx2.o pack_avx2.o xnor16_avx2.o prefill_avx2.o prefill_avx512.o
prefill_avx2.o prefill_avx512.o: prefill_simd.inc
prefill_avx2.o: ISA = -mavx2
prefill_avx512.o: ISA = -mavx512f -mavx512bw
kernel.o: ISA = -mavx512f -mavx512vpopcntdq
kernel_avx2.o pack_avx2.o xnor16_avx2.o: ISA = -mavx2
else ifneq (,$(filter aarch64 arm%,$(ARCH)))
KERNELS += kernel_neon.o
ifeq (,$(filter aarch64 arm64,$(ARCH)))
kernel_neon.o: ISA = -mfpu=neon
endif
endif

endif

.PHONY: standalone check-device
standalone: binary_engine libengine_b.so libhm_cpu.so
ENGINE_B = engine.o device_plan.o $(KERNELS)
libengine_b.so: engine_abi.o $(ENGINE_B)
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) -shared $^ -o $@

.PHONY: all clean check bench selftest subset-check

all: cpu_bench binary_engine

cpu_bench: bench.o $(KERNELS)
binary_engine: infer_main.o $(ENGINE_B)
cpu_bench binary_engine:
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) $^ -o $@

infer_main.o engine.o engine_abi.o device_plan.o: engine.h device_plan.h native_workspace.h
kernel_avx2.o kernel_neon.o: xnor_tiles.inc
# Preserve the FP32 rounding point before adding 0.5, including on ARM.
%.o: %.cpp kernel.h
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) -fPIC -ffp-contract=off $(ISA) -c $< -o $@

check: cpu_bench
	./cpu_bench --check

bench: cpu_bench
	./cpu_bench --bench

selftest: binary_engine
	./binary_engine --self-test

test_device_plan: test_device_plan.cpp $(ENGINE_B)
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) $^ -o $@

check-device: test_device_plan binary_engine
	./test_device_plan
	python3 -m pytest -q test_device_plan.py

clean:
	rm -f replay_prefill engine_checked.o check_prefill check_subset engine_abi.o $(KERNELS) libengine_b.so test_device_plan cpu_bench binary_engine bench.o infer_main.o engine.o device_plan.o kernel.o kernel_scalar.o $(ENGINE_OBJECTS) libhm_cpu.so check_hm_cpu

# S-W10 updater with runtime ISA dispatch.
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

check_subset: check_subset.cpp $(ENGINE_B)
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) $^ -o $@

subset-check check-subset: check_subset
	OMP_WAIT_POLICY=PASSIVE python3 check_subset.py


.PHONY: prefill-check
check_prefill: check_prefill.cpp $(KERNELS)
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) -ffp-contract=off $^ -o $@

prefill-check: check_prefill
	./check_prefill

engine_checked.o: engine.cpp engine.h device_plan.h native_workspace.h kernel.h
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) -ffp-contract=off -DHM_CHECK_PREFILL -c $< -o $@

replay_prefill: replay_prefill.cpp engine_checked.o device_plan.o $(KERNELS)
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) -ffp-contract=off $^ -o $@
