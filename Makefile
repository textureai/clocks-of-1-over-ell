CC = cc
CFLAGS = -O3 -Wall -Wextra -pthread
LDFLAGS = -lm

.PHONY: all build data data-200 run-all run-followups test clean

all: build data run-all test

build: bin/clocks_engine

bin/clocks_engine: src/clocks_engine.c
	@mkdir -p bin
	$(CC) $(CFLAGS) src/clocks_engine.c $(LDFLAGS) -o bin/clocks_engine

data: build
	./bin/clocks_engine base2 100000000
	./bin/clocks_engine multibase 1000
	./bin/clocks_engine cyclic 100000000

data-200: build
	./bin/clocks_engine base2 100000000
	./bin/clocks_engine multibase 200
	./bin/clocks_engine cyclic 100000000

run-all:
	python3 tools/faddeeva_superres.py
	python3 tools/blackbox_conductor_rank.py
	python3 tools/missed_zero_radar.py
	python3 tools/family_triage_scanner.py
	python3 tools/hooley_races_and_crypto.py
	python3 tools/equal_conductor_pairs.py
	python3 tools/baseline_and_edge_refinements.py
	python3 tools/blind_auditor_benchmark.py
	python3 tools/solver_budget_study.py
	python3 tools/type1_type2_p3_shape_test.py
	python3 tools/crossed_X_U_triage_study.py
	python3 tools/invert_equal_conductor_pairs.py
	python3 tools/multiplet_joint_decoder.py
	python3 tools/positivity_scale_test.py
	python3 tools/two_pass_low_zero_search.py

run-followups:
	python3 tools/equal_conductor_pairs.py
	python3 tools/baseline_and_edge_refinements.py
	python3 tools/blind_auditor_benchmark.py
	python3 tools/solver_budget_study.py
	python3 tools/type1_type2_p3_shape_test.py
	python3 tools/crossed_X_U_triage_study.py
	python3 tools/invert_equal_conductor_pairs.py
	python3 tools/multiplet_joint_decoder.py
	python3 tools/positivity_scale_test.py
	python3 tools/two_pass_low_zero_search.py

test:
	python3 tests/test_suite.py

clean:
	rm -rf bin data_clocks results
