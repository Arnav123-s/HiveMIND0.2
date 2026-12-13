CXX ?= g++
.DEFAULT_GOAL := all
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra
# Use the compiler target, including when cross-compiling from x86.
TARGET := $(shell $(CXX) $(CXXFLAGS) -dumpmachine)
ARCH := $(firstword $(subst -, ,$(TARGET)))
# CMake is the portable installer. Keep equivalent GNU Make targets for
# existing scripts, including MinGW cross builds and Apple Clang.
LIBEXT := so
SHARED := -shared
CHECK_LIB := -L. -lhm_cpu -Wl,-rpath,'$$ORIGIN'
ifneq (,$(findstring mingw,$(TARGET)))
LIBEXT := dll
EXE := .exe
SHARED := -shared -static
binary_engine.exe: ENTRY_FLAGS := -municode
PLATFORM_LIBS := -lpsapi
EXE_FLAGS := -static
CHECK_LIB := libhm_cpu.dll -static
else ifneq (,$(findstring apple,$(TARGET)))
LIBEXT := dylib
SHARED = -dynamiclib -install_name @rpath/$(@F)
CHECK_LIB := -L. -lhm_cpu -Wl,-rpath,@loader_path
endif
ifneq (,$(findstring apple,$(TARGET)))
OMPFLAGS ?= -Wno-unknown-pragmas
else
OMPFLAGS ?= -fopenmp
endif

KERNELS = dispatch.o kernel_scalar.o
# AVX512=0 retains W11's portable, vector-free test build.
ifeq ($(AVX512),0)
dispatch.o: ISA = -DHM_SCALAR_ONLY
else
ifneq (,$(filter x86_64 i386 i486 i586 i686,$(ARCH)))
KERNELS += kernel.o kernel_avx2.o pack_avx2.o xnor16_avx2.o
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
standalone: binary_engine libengine_b.$(LIBEXT) libhm_cpu.$(LIBEXT)
ifneq ($(LIBEXT),so)
# Legacy test and notebook targets. Produce the platform's true file names.
libengine_b.so: libengine_b.$(LIBEXT)
libhm_cpu.so: libhm_cpu.$(LIBEXT)
endif
ifneq ($(EXE),)
binary_engine: binary_engine$(EXE)
endif
ENGINE_B = engine.o device_plan.o laptop_plan.o $(KERNELS)
libengine_b.$(LIBEXT): engine_abi.o $(ENGINE_B)
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) $(SHARED) $^ $(PLATFORM_LIBS) -o $@

.PHONY: all clean check bench selftest subset-check

all: cpu_bench binary_engine

cpu_bench: bench.o $(KERNELS)
# Private release builds authenticate the source export at build time. A
# kernel-only source tree can still build for explicit, file-based inputs.
P3B ?= $(if $(wildcard ../../p3b/p3b_hashes.txt),../../p3b)
PYTHON ?= python3
ifneq ($(and $(strip $(P3B)),$(wildcard embed_p3b.py)),)
.PHONY: verify-export
.p3b-build/embedded.cpp: verify-export embed_p3b.py checkpoint_inputs.py p3b_gate.py
	$(PYTHON) embed_p3b.py "$(P3B)" $@
.p3b-build/embedded.o: .p3b-build/embedded.cpp engine.h device_plan.h
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) -I. -c $< -o $@
infer_embedded.o: infer_main.cpp engine.h device_plan.h native_workspace.h native_platform.h kernel.h
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) -fPIC -ffp-contract=off -DHM_EMBED_P3B -c $< -o $@
binary_engine$(EXE): infer_embedded.o .p3b-build/embedded.o $(ENGINE_B)
else
binary_engine$(EXE): infer_main.o $(ENGINE_B)
endif
cpu_bench binary_engine$(EXE):
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) $(ENTRY_FLAGS) $(EXE_FLAGS) $^ $(PLATFORM_LIBS) -o $@

infer_main.o engine.o engine_abi.o device_plan.o laptop_plan.o: engine.h device_plan.h native_workspace.h native_platform.h
engine_abi.o: engine_abi.h
engine.o: engine_math.h
dispatch.o kernel_scalar.o hm_dispatch.o: msvc_cpu.h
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
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) $(EXE_FLAGS) $^ $(PLATFORM_LIBS) -o $@

check-device: test_device_plan binary_engine
	./test_device_plan
	python3 -m pytest -q test_device_plan.py

clean:
	rm -f $(addsuffix $(EXE),check_subset test_device_plan cpu_bench binary_engine check_hm_cpu)
	rm -f .p3b-build/embedded.cpp .p3b-build/embedded.o infer_embedded.o
	rm -f engine_abi.o $(KERNELS) bench.o infer_main.o engine.o device_plan.o laptop_plan.o kernel.o kernel_scalar.o $(ENGINE_OBJECTS)
	rm -f libengine_b.$(LIBEXT) libhm_cpu.$(LIBEXT)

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
ENGINE_FLAGS = $(CXXFLAGS) $(BASE_ISA) -fno-fast-math -ffp-contract=off -fPIC $(OMPFLAGS)
ENGINE_OBJECTS = hm_cpu.o hm_dispatch.o hm_simd.o hm_update.o
$(ENGINE_OBJECTS): %.o: %.cpp hm_cpu.h hm_api.h
	$(CXX) $(ENGINE_FLAGS) -DHM_CPU_BUILD $(EXTRA_FLAGS) -c $< -o $@
hm_cpu.o hm_simd.o: kernel.h
hm_cpu.o hm_simd.o hm_update.o: hm_simd.h
hm_update.o: hm_update.h
hm_cpu.o hm_update.o: EXTRA_FLAGS += -Wno-maybe-uninitialized
hm_simd.o: EXTRA_FLAGS += $(SIMD_ISA)
libhm_cpu.$(LIBEXT): $(ENGINE_OBJECTS)
	$(CXX) $(ENGINE_FLAGS) $(SHARED) $^ -o $@

.PHONY: check-engine
check-engine: check_hm_cpu
	./check_hm_cpu
	HM_CPU_DISABLE=avx512 ./check_hm_cpu
	HM_CPU_DISABLE=avx512,avx2,neon ./check_hm_cpu
check_hm_cpu: check_hm_cpu.cpp hm_cpu.h hm_update.h libhm_cpu.$(LIBEXT)
	$(CXX) $(ENGINE_FLAGS) check_hm_cpu.cpp $(CHECK_LIB) -o $@

check_subset: check_subset.cpp $(ENGINE_B)
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) $(EXE_FLAGS) $^ $(PLATFORM_LIBS) -o $@

subset-check check-subset: check_subset
	OMP_WAIT_POLICY=PASSIVE python3 check_subset.py
