NATIVE := ../../SJARACNe
CUDA_SOURCE_DIR := $(NATIVE)/src/cuda
CUDA_HEADERS := $(wildcard $(CUDA_SOURCE_DIR)/*.h $(CUDA_SOURCE_DIR)/*.cuh)
BUILD ?= build
NVCC ?= nvcc
CUDA_ARCH ?= 86
CXXFLAGS ?= -O3 -g -std=c++17 -Wall -Wextra
NVCCFLAGS ?= -O3 -std=c++17 --fmad=false
CUDA_CODE := -gencode arch=compute_$(CUDA_ARCH),code=sm_$(CUDA_ARCH)
CAPTURE_NAME := apmi_rank_capture.exe
CAPTURE_TARGET := $(abspath $(BUILD)/$(CAPTURE_NAME))

.PHONY: all capture check
all: $(BUILD)/apmi_cuda_bench $(BUILD)/apmi_cuda_selftest $(BUILD)/apmi_precision_compare

$(BUILD):
	mkdir -p $@

$(BUILD)/apmi_cuda.o: $(CUDA_SOURCE_DIR)/apmi_cuda.cu $(CUDA_HEADERS) Makefile | $(BUILD)
	$(NVCC) $(NVCCFLAGS) $(CUDA_CODE) -c $< -o $@

$(BUILD)/benchmark.o: benchmark.cpp $(CUDA_SOURCE_DIR)/apmi_cuda.h capture.h $(NATIVE)/src/apmi.h Makefile | $(BUILD)
	$(CXX) $(CXXFLAGS) -I$(NATIVE)/src -I$(CUDA_SOURCE_DIR) -c $< -o $@

$(BUILD)/precision_compare.o: precision_compare.cpp $(CUDA_SOURCE_DIR)/apmi_cuda.h capture.h Makefile | $(BUILD)
	$(CXX) $(CXXFLAGS) -I$(CUDA_SOURCE_DIR) -c $< -o $@

$(BUILD)/selftest.o: selftest.cpp $(CUDA_SOURCE_DIR)/apmi_cuda.h $(CUDA_SOURCE_DIR)/apmi_trace.h $(NATIVE)/src/apmi.h Makefile | $(BUILD)
	$(CXX) $(CXXFLAGS) -I$(NATIVE)/src -I$(CUDA_SOURCE_DIR) -c $< -o $@

$(BUILD)/apmi_reference.o: $(NATIVE)/src/apmi.cpp $(NATIVE)/src/apmi.h Makefile | $(BUILD)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD)/apmi_traced.o: $(NATIVE)/src/apmi.cpp $(NATIVE)/src/apmi.h $(CUDA_SOURCE_DIR)/apmi_trace.h Makefile | $(BUILD)
	$(CXX) $(CXXFLAGS) -DSJARACNE_APMI_BENCH_TRACE -c $< -o $@

$(BUILD)/apmi_cuda_bench: $(BUILD)/benchmark.o $(BUILD)/apmi_reference.o $(BUILD)/apmi_cuda.o
	$(NVCC) $(CUDA_CODE) $^ -o $@

$(BUILD)/apmi_precision_compare: $(BUILD)/precision_compare.o $(BUILD)/apmi_cuda.o
	$(NVCC) $(CUDA_CODE) $^ -o $@

$(BUILD)/apmi_cuda_selftest: $(BUILD)/selftest.o $(BUILD)/apmi_traced.o $(BUILD)/apmi_cuda.o
	$(NVCC) $(CUDA_CODE) $^ -o $@

check: $(BUILD)/apmi_cuda_selftest
	$<

# Build the capture executable separately from the normal CPU binary. The
# capture macro is excluded from normal package and workflow builds.
capture:
	$(MAKE) -C $(NATIVE) BUILDDIR=$(abspath $(BUILD)/capture-native) \
		TARGETDIR=$(abspath $(BUILD)) EXECUTABLE=$(CAPTURE_NAME) \
		CFLAGS='-c -pipe -g -Wall -W -fPIC -O3 -DSJARACNE_APMI_BENCH_CAPTURE' \
		$(CAPTURE_TARGET)
