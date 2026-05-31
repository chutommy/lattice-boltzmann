CXX  := g++
NVCC := nvcc
LD   := $(NVCC)

GPU_ARCH := sm_70

HDF5_INC := $(if $(strip $(HDF5_ROOT)),-I$(HDF5_ROOT)/include)
HDF5_LIB := $(if $(strip $(HDF5_ROOT)),-L$(HDF5_ROOT)/lib)

CXXFLAGS += -O3 -Wall -Wextra -Werror -pedantic -std=c++11 $(HDF5_INC)
CXXFLAGS += -march=native
NVCCFLAGS += -O3 -std=c++11 -arch=$(GPU_ARCH) --use_fast_math -lineinfo \
             -Xptxas=-v \
             -Xcompiler -O3,-march=native,-Wall,-Wextra
LDFLAGS   += $(HDF5_LIB) -lhdf5 -lm

BUILD := build
OBJS  := $(BUILD)/main.o $(BUILD)/lbm.o $(BUILD)/output.o

all: lbm

lbm: $(OBJS)
	$(LD) $(NVCCFLAGS) -o $(BUILD)/lbm $(OBJS) $(LDFLAGS)

$(BUILD)/%.o: %.cc | $(BUILD)
	$(CXX) $(CXXFLAGS) -c -o $@ $<

$(BUILD)/%.o: %.cu | $(BUILD)
	$(NVCC) $(NVCCFLAGS) -c -o $@ $<

$(BUILD):
	mkdir -p $@

clean:
	rm -rf $(BUILD)/

.PHONY: all clean
