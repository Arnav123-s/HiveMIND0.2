NVCC ?= nvcc
NVCCFLAGS ?= -O3 -arch=sm_75 -std=c++17
.PHONY: all clean
all: bmma_bench
bmma_bench: main.cu bmma1bit.cu bmma1bit.cuh
	$(NVCC) $(NVCCFLAGS) main.cu bmma1bit.cu -o $@
clean:
	rm -f bmma_bench
