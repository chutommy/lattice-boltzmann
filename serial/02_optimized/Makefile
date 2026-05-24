CXX      ?= g++
LD       := $(CXX)
HDF5_INC := $(if $(strip $(HDF5_ROOT)),-I$(HDF5_ROOT)/include)
HDF5_LIB := $(if $(strip $(HDF5_ROOT)),-L$(HDF5_ROOT)/lib)
CXXFLAGS += -O3 -Wall -Wextra -Werror -pedantic -std=c++11 $(HDF5_INC)
CXXFLAGS += -march=native -flto
LDFLAGS  += $(CXXFLAGS) $(HDF5_LIB) -lhdf5 -lm

BUILD      := build
PERF_BUILD := $(BUILD)/perf

OBJS      :=      $(BUILD)/main.o      $(BUILD)/lbm.o      $(BUILD)/output.o
PERF_OBJS := $(PERF_BUILD)/main.o $(PERF_BUILD)/lbm.o $(PERF_BUILD)/output.o

# profiling build (perf)
PERFFLAGS := -g -fno-omit-frame-pointer -fno-lto

all: lbm lbm-perf

lbm: $(OBJS)
	$(LD) -o $(BUILD)/lbm $(OBJS) $(LDFLAGS)

lbm-perf: $(PERF_OBJS)
	$(LD) -o $(BUILD)/lbm-perf $(PERF_OBJS) $(LDFLAGS)

$(BUILD)/%.o: %.cc | $(BUILD)
	$(CXX) $(CXXFLAGS) -c -o $@ $<

$(PERF_BUILD)/%.o: %.cc | $(PERF_BUILD)
	$(CXX) $(CXXFLAGS) $(PERFFLAGS) -c -o $@ $<

$(BUILD) $(PERF_BUILD):
	mkdir -p $@

clean:
	rm -rf $(BUILD)/

.PHONY: all clean
