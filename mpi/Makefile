CXX := mpicxx
LD  := $(CXX)

HDF5_INC := $(if $(strip $(HDF5_ROOT)),-I$(HDF5_ROOT)/include)
HDF5_LIB := $(if $(strip $(HDF5_ROOT)),-L$(HDF5_ROOT)/lib)
CXXFLAGS += -O3 -Wall -Wextra -Werror -pedantic -std=c++11 $(HDF5_INC)
CXXFLAGS += -march=native -flto
LDFLAGS  += $(CXXFLAGS) $(HDF5_LIB) -lhdf5 -lm

BUILD := build
OBJS  := $(BUILD)/main.o $(BUILD)/lbm.o $(BUILD)/output.o

all: lbm

lbm: $(OBJS)
	$(LD) -o $(BUILD)/lbm $(OBJS) $(LDFLAGS)

$(BUILD)/%.o: %.cc | $(BUILD)
	$(CXX) $(CXXFLAGS) -c -o $@ $<

$(BUILD):
	mkdir -p $@

clean:
	rm -rf $(BUILD)/

.PHONY: all clean
