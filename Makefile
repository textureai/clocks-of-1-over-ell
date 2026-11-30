CC = cc
CFLAGS = -O3 -Wall -Wextra -pthread
LDFLAGS = -lm

.PHONY: all build data data-200 run-all test clean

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

test:
	python3 tests/test_suite.py

clean:
	rm -rf bin data_clocks results
