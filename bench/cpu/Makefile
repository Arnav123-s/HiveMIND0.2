CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra
# Use the compiler target, including when cross-compiling from x86.
TARGET := $(shell $(CXX) $(CXXFLAGS) -dumpmachine)
ARCH := $(firstword $(subst -, ,$(TARGET)))
ifneq (,$(findstring apple,$(TARGET)))
OMPFLAGS ?= -Wno-unknown-pragmas
else
OMPFLAGS ?= -fopenmp
endif

KERNELS = dispatch.o kernel_scalar.o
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

.PHONY: all clean check bench selftest
all: cpu_bench binary_engine

cpu_bench: bench.o $(KERNELS)
binary_engine: infer_main.o engine.o $(KERNELS)
cpu_bench binary_engine:
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) $^ -o $@

infer_main.o engine.o: engine.h
kernel_avx2.o kernel_neon.o: xnor_tiles.inc
# Preserve the FP32 rounding point before adding 0.5, including on ARM.
%.o: %.cpp kernel.h
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) -ffp-contract=off $(ISA) -c $< -o $@

check: cpu_bench
	./cpu_bench --check

bench: cpu_bench
	./cpu_bench --bench

selftest: binary_engine
	./binary_engine --self-test

clean:
	rm -f cpu_bench binary_engine bench.o infer_main.o engine.o dispatch.o kernel_scalar.o \
		kernel.o kernel_avx2.o pack_avx2.o xnor16_avx2.o kernel_neon.o
