# ─────────────────────────────────────────────────────────────────────────────
#  ai-processor-linux — Makefile (intended for Linux / WSL)
# ─────────────────────────────────────────────────────────────────────────────

VENV  := .venv
APP   := app.main:app
HOST  := 0.0.0.0
PORT  := 8001

ifeq ($(OS),Windows_NT)
	PYTHON := $(VENV)/Scripts/python.exe
else
	PYTHON := $(VENV)/bin/python
endif

.DEFAULT_GOAL := help

.PHONY: help
help:
	@echo ""
	@echo "  ai-processor-linux"
	@echo "  ───────────────────────────────────────────"
	@echo "  make setup    Create .venv + install deps"
	@echo "  make install  Install requirements.txt"
	@echo "  make extra-<cap>  Install one capability (e.g. make extra-stt)"
	@echo "  make dev      Run with hot-reload"
	@echo "  make run      Run in production mode"
	@echo "  make test     Run pytest"
	@echo "  make clean    Delete .venv + caches"
	@echo "  ───────────────────────────────────────────"
	@echo ""
	@echo "  System packages (Debian/Ubuntu):"
	@echo "    apt-get install -y libzbar0 ffmpeg libgl1 libglib2.0-0 build-essential cmake"
	@echo ""

$(VENV):
	python3 -m venv $(VENV)

.PHONY: setup
setup: $(VENV) install

.PHONY: install
install: $(VENV)
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements.txt

.PHONY: extra-%
extra-%: $(VENV)
	$(PYTHON) -m pip install -r requirements/$*.txt

.PHONY: dev
dev: $(VENV)
	$(PYTHON) -m uvicorn $(APP) --host $(HOST) --port $(PORT) --reload

.PHONY: run
run: $(VENV)
	$(PYTHON) -m uvicorn $(APP) --host $(HOST) --port $(PORT)

.PHONY: test
test: $(VENV)
	$(PYTHON) -m pytest tests/ -v

.PHONY: clean
clean:
	rm -rf $(VENV) __pycache__ .pytest_cache
