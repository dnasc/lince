# End to end on the toy KG: build -> prior -> train -> evaluate -> serve smoke test.
#   make -C examples/toy_kg all        (about 10 s on a laptop)
# Set LINCE to use another launcher, e.g. LINCE=lince inside an activated venv.
LINCE ?= uv run lince
PYTHON   ?= uv run python
P        ?= build/toy
PORT     ?= 8099

.PHONY: all data build prior train evaluate smoke delta clean
all: build prior train evaluate smoke

data:            # regenerate kg/ and corpus/ (checked in; deterministic)
	$(PYTHON) make_toy.py

build:           # KB + descriptions + dense + types + FastRP + graph aux + manifest.json
	$(LINCE) build config.yaml

prior:           # p(e|m) = aliases + the training corpus (an "editorial links" stand-in)
	$(LINCE) prior $(P) corpus/train.jsonl

train:           # prune model + YetiRank ranker, model cards under $(P)/models
	$(LINCE) train $(P) corpus/train.jsonl --dev corpus/dev.jsonl

evaluate:        # classic (AGDISTIS, no training) vs fast (trained) on the held-out test split
	$(LINCE) evaluate $(P) corpus/test.jsonl --profiles classic,fast | $(PYTHON) summarize.py

smoke:           # start the server, post one request, stop it
	sh smoke.sh "$(LINCE)" $(P) $(PORT)

delta:           # new entities without a rebuild: apply the delta, extend the static artefacts
	$(LINCE) --project $(P) delta --add kg/delta.nt --note "novo clube"
	$(LINCE) refresh $(P)
	$(LINCE) --project $(P) --profile fast disambiguate \
	  '{"text": "Inter de Limeira venceu com gol de Igor Limeira.", "mentions": [{"start": 0, "end": 16}, {"start": 35, "end": 47}]}'

clean:
	rm -rf build
