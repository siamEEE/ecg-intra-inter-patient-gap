# make check    recompute every reported metric from the confusion matrices
# make test     unit tests and all configurations on synthetic records
# make data     download MIT-BIH and SVDB from PhysioNet
# make trees    Random Forest, XGBoost, LightGBM under both protocols
# make deep     MS-ResNet+RR under both protocols (GPU advised)
# make figures  README figures
PYTHON ?= python3
RUN    := $(PYTHON) scripts/run.py

.PHONY: check test data trees deep figures clean

check:
	$(PYTHON) scripts/check_results.py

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
	$(PYTHON) scripts/make_figures.py

clean:
	rm -rf data/cache .pytest_cache
