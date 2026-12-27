.DEFAULT_GOAL := help
MODELS := $(shell cat models.list)   # the one list of model codes: src/cli.mk and scripts/models.py read it too

help:            ## list targets
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-12s %s\n", $$1, $$2}'

engine:          ## build build/redline with every model's engine embedded; MODEL=<code> builds that model's engine alone
ifdef MODEL
	$(MAKE) -C src MODEL=$(MODEL)
else
	$(MAKE) -C src -f cli.mk every
endif

tests:           ## build the C tests: build/host and each model's into build/engine-<code>; M=<code> builds that model's alone
	for m in $(or $(M),$(MODELS)); do $(MAKE) -C src MODEL=$$m tests || exit 1; done

BUILD ?= $(abspath build)
MODELS_DIR ?= $(abspath models)

check:           ## build and run the C tests (tests/run.sh); the tests that need a model and `redline score` use the model folders in MODELS_DIR (default ./models; they skip if it is missing); T=<pattern> filters, M=<code> builds and runs that model's tests only (no `redline score`)
	$(MAKE) -s engine
	$(MAKE) -s tests M=$(M)
	MODELS_DIR=$(MODELS_DIR) T=$(T) M=$(M) sh tests/run.sh $(BUILD)

.PHONY: help engine tests check
