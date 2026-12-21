# make check    recompute the published numbers from the logged confusion matrices
# make test     unit tests and all configurations on synthetic records
# make data     download MIT-BIH and SVDB from PhysioNet
# make trees    Random Forest, XGBoost, LightGBM under both protocols
# make deep     MS-ResNet+RR under both protocols (GPU advised)
# make figures  README figures
# PIPELINE=paper runs the original pipeline instead of the corrected one
PYTHON   ?= python3
PIPELINE ?= corrected
RUN      := $(PYTHON) scripts/run.py --pipeline $(PIPELINE)

.PHONY: check test data trees deep figures clean

check:
	$(PYTHON) scripts/check_paper_numbers.py

test:
	$(PYTHON) -m pytest -q

data:
	$(PYTHON) scripts/download_data.py

trees:
	$(RUN) --model trees --protocol intra
	$(RUN) --model trees --protocol inter

deep:
	$(RUN) --model ms-resnet --protocol intra
	$(RUN) --model ms-resnet --protocol inter

figures:
	$(PYTHON) scripts/make_figures.py $(basename $(wildcard data/mitdb/100.hea))

clean:
	rm -rf data/cache .pytest_cache
