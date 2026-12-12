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

.PHONY: standalone
standalone: binary_engine libengine_b.so libhm_cpu.so

# Build position-independent copies for embedding. Leave W11's CLI untouched.
B_PIC = engine_abi.pic.o engine.pic.o device_plan.pic.o kernel.pic.o kernel_scalar.pic.o
$(B_PIC): %.pic.o: %.cpp engine.h device_plan.h kernel.h
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) -fPIC $(KERNEL_FLAGS) -c $< -o $@
engine_abi.pic.o: engine_abi.h
engine.pic.o: KERNEL_FLAGS = $(QUANTFLAGS)
kernel.pic.o: KERNEL_FLAGS = $(QUANTFLAGS) $(VECTORFLAGS)
kernel_scalar.pic.o: KERNEL_FLAGS = $(QUANTFLAGS)
libengine_b.so: $(B_PIC)
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) -shared $^ -o $@


cpu_bench: bench.o kernel.o kernel_scalar.o
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) $^ -o $@

binary_engine: infer_main.o engine.o device_plan.o kernel.o kernel_scalar.o
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) $^ -o $@

bench.o: bench.cpp kernel.h
	$(CXX) $(CXXFLAGS) -c $< -o $@

infer_main.o: infer_main.cpp engine.h device_plan.h kernel.h
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) -c $< -o $@

engine.o: engine.cpp engine.h device_plan.h kernel.h
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) $(QUANTFLAGS) -c $< -o $@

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
	rm -f $(B_PIC) libengine_b.so test_device_plan cpu_bench binary_engine bench.o infer_main.o engine.o device_plan.o kernel.o kernel_scalar.o $(ENGINE_OBJECTS) libhm_cpu.so check_hm_cpu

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
