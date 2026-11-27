# Assignment 4 — Reproducible Build, Validation, Benchmark & Report Makefile
PYTHON ?= py
COMPOSE := docker compose -f docker/docker-compose.yml

.PHONY: build up down env check bench analyze report package clean

build:
	$(COMPOSE) build

up:
	$(COMPOSE) up -d spark-master spark-driver spark-worker-1 spark-worker-2 spark-worker-3 spark-worker-4

down:
	$(COMPOSE) down

env:
	$(PYTHON) scripts/collect_environment.py

check:
	$(PYTHON) scripts/run_correctness.py

bench:
	$(PYTHON) scripts/run_benchmarks.py

analyze:
	$(PYTHON) scripts/analyze_and_plot.py

report:
	docker run --rm -v "$(CURDIR)/report:/work" -v "$(CURDIR)/results/figures:/work/figures" -w /work texlive/texlive:latest sh -c "pdflatex -interaction=nonstopmode report.tex && bibtex report && pdflatex -interaction=nonstopmode report.tex && pdflatex -interaction=nonstopmode report.tex && cp report.pdf Assignment04_Rodriguez_Report.pdf"

package:
	$(PYTHON) scripts/package_materials.py

clean:
	$(COMPOSE) down
