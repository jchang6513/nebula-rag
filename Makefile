VENV := .venv
PY := $(VENV)/bin/python
-include .env
export

.PHONY: setup books ingest layout dev uninstall

setup:
	@if command -v uv >/dev/null 2>&1; then uv venv -p 3.12 $(VENV) && uv pip install -p $(PY) -r requirements.txt; \
	else python3 -m venv $(VENV) && $(PY) -m pip install -U pip && $(PY) -m pip install -r requirements.txt; fi
	@test -f .env || cp .env.example .env
	@mkdir -p data .cache

NOTES ?= samples/notes.json

ingest:  # 例如 make ingest NOTES=data/books.json
	$(PY) -m server.ingest $(NOTES)

books:  # 書籍 txt → data/books.json（一章一則），例如 make books TXT=~/Downloads/書.txt
	$(PY) -m server.books "$(TXT)" data/books.json

layout:
	$(PY) -m server.layout

dev:
	$(PY) -m uvicorn server.main:app --reload --port 8000

uninstall:
	rm -rf $(VENV) data .cache
	@echo "已移除 .venv、data、.cache。若用過 uv，可再執行 uv cache clean 清掉全域快取。"
