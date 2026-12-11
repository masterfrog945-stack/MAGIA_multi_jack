# Jack-style MAC unit for RedMulE (INT8, INT4, FP8 E4M3, FP8 E5M2):
# model checks, test vectors, lint and Verilator test.
#
#   make check    - integer model checks + FP8 model against the exact reference
#   make vectors  - regenerate vectors/jack_vectors.txt from the model
#   make lint     - Verilator lint of the RTL with all warnings
#   make sim      - build the Verilator testbench and replay all vectors
#   make study    - accuracy of narrower FP8 alignment windows

PYTHON    ?= python3
VERILATOR ?= verilator
VEC       := vectors/jack_vectors.txt
BUILD     := build/jack_unit

.PHONY: all check vectors lint sim study clean

all: check lint sim

check:
	cd model && $(PYTHON) check_and_vectors.py check
	cd model && $(PYTHON) check_fp8.py

$(VEC): model/jack_int_model.py model/jack_fp8_model.py model/check_and_vectors.py
	mkdir -p $(dir $(VEC))
	cd model && $(PYTHON) check_and_vectors.py vectors ../$(VEC)

vectors: $(VEC)

lint:
	$(VERILATOR) --lint-only -Wall rtl/jack_unit.sv --top-module jack_unit

$(BUILD)/Vjack_unit: rtl/jack_unit.sv tb/tb_jack_unit.cpp
	mkdir -p $(BUILD)
	$(VERILATOR) --cc --exe --build -O2 -Wall -j 0 \
	  --top-module jack_unit -Mdir $(BUILD) \
	  rtl/jack_unit.sv tb/tb_jack_unit.cpp

sim: $(BUILD)/Vjack_unit $(VEC)
	./$(BUILD)/Vjack_unit $(VEC)

study:
	cd model && $(PYTHON) fp8_window_study.py

clean:
	rm -rf build
