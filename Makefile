# Reproduce everything:  make all   (about 1.5-2 hours on one Apple M4 Mac mini; GPU via Metal; Python 3 + numpy + scipy; clang)
# Large outputs (runs/, results/film/) are not in git; they are regenerated here. Runs resume from checkpoints.
PY ?= python3

all:
	$(PY) run.py build base validate plan labmass conv dials results

engine:
	$(PY) run.py build

validate:
	$(PY) run.py build base validate

results:
	$(PY) run.py results

clean:
	rm -rf runs results/film

.PHONY: all engine validate results clean
