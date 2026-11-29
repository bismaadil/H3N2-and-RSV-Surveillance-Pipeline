# Commands for the H3N2 and RSV Surveillance Pipeline.
PYTHON ?= python3
CORE_IMAGE ?= h3n2-rsv-surveillance:1.0.0
ESM_CPU_IMAGE ?= h3n2-rsv-surveillance-esm:1.0.0
ESM_CUDA_IMAGE ?= h3n2-rsv-surveillance-esm:1.0.0-cu126

.PHONY: help setup test smoke manifest docker docker-esm docker-esm-cuda \
        nextflow-preview data-offline all-checks identifiability sequence-trends bayes-full

help:
	@echo "setup | test | smoke | manifest | docker | docker-esm | docker-esm-cuda"
	@echo "nextflow-preview | data-offline | identifiability | sequence-trends | bayes-full"

setup:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements.lock

test:
	$(PYTHON) -m compileall -q scripts src tests
	$(PYTHON) -m pytest -q

smoke:
	$(PYTHON) scripts/06_fit_models.py --quick

manifest:
	$(PYTHON) scripts/verify_manifest.py --write
	$(PYTHON) scripts/verify_manifest.py

docker:
	docker build -t $(CORE_IMAGE) .
	docker run --rm $(CORE_IMAGE) python -m pytest -q

docker-esm:
	docker build -f Dockerfile.esm -t $(ESM_CPU_IMAGE) .

docker-esm-cuda:
	docker build -f Dockerfile.esm.cuda -t $(ESM_CUDA_IMAGE) .

nextflow-preview:
	./nextflow run main.nf -preview --stage all --project .

data-offline:
	./nextflow run main.nf -profile docker,offline --stage data --skip_esm true --project .

all-checks: test smoke

identifiability:
	$(PYTHON) scripts/38_identifiability_recovery.py recovery --replicates 10 --starts 3 --maxiter 500
	$(PYTHON) scripts/38_identifiability_recovery.py profile --points 9 --maxiter 400

sequence-trends:
	$(PYTHON) scripts/39_sequence_trend_statistics.py

bayes-full:
	$(PYTHON) scripts/30_bayesian_conditional_m1.py --draws 4000 --burnin 3000 --chains 4
