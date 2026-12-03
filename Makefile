.PHONY: all data evaluate review reports test lint clean

all: data evaluate review reports

data:
	uv run python scripts/download_data.py

evaluate:
	uv run python scripts/run_evaluation.py

review:
	uv run python scripts/reproduce_review.py

reports:
	uv run python scripts/build_reports.py
	cd reports && tectonic evaluation_report.tex
	cd deck && tectonic findings.tex
	cd review && tectonic review_memo.tex

test:
	uv run pytest

lint:
	uv run ruff check .
	uv run ruff format --check .

clean:
	rm -rf data/processed outputs/*.npz reports/generated/* reports/figures/*
