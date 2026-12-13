#############################################################################
# Makefile for building: sjaracne
# Template: app
#############################################################################

UNAME_S := $(shell uname -s)

# CC
ifeq ($(UNAME_S), Darwin)
	CC := clang++ -arch x86_64
else
	CC := g++
endif

# Folders
SRCDIR := src
BUILDDIR := build
TARGETDIR := bin
TOOLDIR := ../tools

# Targets
EXECUTABLE := sjaracne.exe
TARGET := $(TARGETDIR)/$(EXECUTABLE)
NULL_EXECUTABLE := apmi_null_generator.exe
NULL_TARGET := $(TARGETDIR)/$(NULL_EXECUTABLE)
NULL_OBJECT := $(BUILDDIR)/tools/apmi_null_generator.o

# Final Paths
INSTALLBINDIR := /usr/local/bin

# Code Listss
SRCEXT := cpp
HEADEXT := h
SOURCES := $(shell find $(SRCDIR) -type f -name *.$(SRCEXT))
HEADERS := $(shell find $(SRCDIR) -type f -name '*.$(HEADEXT)')
OBJECTS := $(patsubst $(SRCDIR)/%, $(BUILDDIR)/%, $(SOURCES:.$(SRCEXT)=.o))

# Optional CUDA build. Keep CUDA host objects and architecture variants apart
# from CPU-only objects so a standard package build never needs the toolkit.
NVCC ?= nvcc
CUDA_ARCH ?= 86
NVCCFLAGS ?= -O3 -std=c++17 --fmad=false
CUDA_CODE := -gencode arch=compute_$(CUDA_ARCH),code=sm_$(CUDA_ARCH)
CUDA_SOURCE_DIR := $(SRCDIR)/cuda
CUDA_BUILDDIR := $(BUILDDIR)/cuda/sm_$(CUDA_ARCH)
CUDA_OBJECTS := $(patsubst $(SRCDIR)/%, $(CUDA_BUILDDIR)/%, $(SOURCES:.$(SRCEXT)=.o))
CUDA_HEADERS := $(wildcard $(CUDA_SOURCE_DIR)/*.h $(CUDA_SOURCE_DIR)/*.cuh)
CUDA_TARGET := $(TARGETDIR)/sjaracne-cuda.exe
CUDA_BUILD_TARGET := $(CUDA_BUILDDIR)/sjaracne-cuda.exe

# Folder Lists
INCDIRS := $(shell find src/* -name '*.h' -exec dirname {} \; | sort | uniq)
INCLIST := $(patsubst src/%, -I src/%, $(INCDIRS))
BUILDLIST := $(patsubst src/%, $(BUILDDIR)/%, $(INCDIRS))

# Shared Compiler Flags
CFLAGS := -c -pipe -g -Wall -W -fPIC
INC := -I src $(INCLIST) -I /usr/local/include
LIB := -L /usr/local/lib
THREAD_FLAGS := -pthread

ifeq ($(UNAME_S), Linux)
	CFLAGS += -O3
else
	CFLAGS += -std=c++11 -stdlib=libc++ -O3
endif

.PHONY: all cuda clean install distclean

all: $(TARGET) $(NULL_TARGET)

ifeq ($(UNAME_S), Linux)
cuda: $(CUDA_BUILD_TARGET)
	@mkdir -p $(TARGETDIR)
	@if ! cmp -s "$<" "$(CUDA_TARGET)"; then \
		tmp=$$(mktemp "$(CUDA_TARGET).XXXXXX") || exit; \
		trap '$(RM) "$$tmp"' EXIT; \
		cp -p "$<" "$$tmp" && mv -f "$$tmp" "$(CUDA_TARGET)"; \
	fi

$(CUDA_BUILD_TARGET): $(CUDA_OBJECTS) $(CUDA_BUILDDIR)/apmi_cuda.o
	$(NVCC) $(CUDA_CODE) -Xcompiler=$(THREAD_FLAGS) $^ -o $@ $(LIB)

$(CUDA_BUILDDIR)/%.o: $(SRCDIR)/%.$(SRCEXT) $(HEADERS) $(CUDA_HEADERS) Makefile
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(THREAD_FLAGS) -std=c++17 -DSJARACNE_ENABLE_CUDA $(INC) -o $@ $<

$(CUDA_BUILDDIR)/apmi_cuda.o: $(CUDA_SOURCE_DIR)/apmi_cuda.cu $(CUDA_HEADERS) Makefile
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCCFLAGS) $(CUDA_CODE) -c $< -o $@
else
cuda:
	@echo "The CUDA build requires Linux or WSL."
	@exit 2
endif

$(TARGET): $(OBJECTS)
	@mkdir -p $(TARGETDIR)
	@echo "Linking..."
	@echo "		Linking $(TARGET)"; $(CC) $(THREAD_FLAGS) $^ -o $(TARGET) $(LIB)

$(NULL_TARGET): $(NULL_OBJECT) $(BUILDDIR)/apmi.o
	@mkdir -p $(TARGETDIR)
	@echo "Linking..."
	@echo "		Linking $(NULL_TARGET)"; $(CC) $^ -o $(NULL_TARGET) $(LIB)

$(BUILDDIR)/%.o: $(SRCDIR)/%.$(SRCEXT)
	@mkdir -p $(BUILDLIST) $(BUILDDIR)
	@echo "Compiling $<..."; $(CC) $(CFLAGS) $(THREAD_FLAGS) $(INC) -c -o $@ $<

$(NULL_OBJECT): $(TOOLDIR)/apmi_null_generator.cpp $(SRCDIR)/apmi.h
	@mkdir -p $(BUILDDIR)/tools
	@echo "Compiling $<..."; $(CC) $(CFLAGS) $(INC) -c -o $@ $<

# A cached Python package rebuild must not reuse stale native objects after a
# header-only edit or a change to compiler flags in this Makefile. Keep this
# after the tool's source prerequisite so its recipe's $< remains the .cpp.
$(OBJECTS) $(NULL_OBJECT): $(HEADERS) Makefile

$(BUILDDIR)/apmi_null_model.o: $(SRCDIR)/apmi_null_model.h $(SRCDIR)/apmi_pchip_data.h

clean:
	@echo "Cleaning native build outputs..."; $(RM) -r $(BUILDDIR)/* $(TARGET) $(NULL_TARGET) $(CUDA_TARGET)

install: $(TARGET) $(NULL_TARGET)
	@echo "Installing $(EXECUTABLE) and $(NULL_EXECUTABLE)..."; cp $(TARGET) $(NULL_TARGET) $(INSTALLBINDIR)

distclean:
	@echo "Removing $(EXECUTABLE) and $(NULL_EXECUTABLE)"; rm $(INSTALLBINDIR)/$(EXECUTABLE) $(INSTALLBINDIR)/$(NULL_EXECUTABLE)
