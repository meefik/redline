# The redline executable ($BUILD/redline): the command line and supervisor of cli/ (with engine/json.c and engine/http.c) and every model's engine
# embedded as data. Each engine is the build of one model (Makefile, MODEL=<code>: $BUILD/engine-<code>/redline); at run time the one a weights
# file's header names (MODEL_RED_ID in its model.h) is exec'd from memory. Run as `make -f cli.mk` (redline alone) or `make -f cli.mk every`, which the top-level `make engine` does.
MODELS := $(shell cat ../models.list)
BUILD ?= $(abspath ../build)
CC ?= cc
CFLAGS ?= -std=c11 -Os -Wall -Wextra -Werror -ffunction-sections -fdata-sections
LDFLAGS ?= -Wl,--gc-sections
ENGINES := $(MODELS:%=$(BUILD)/engine-%/redline)
# the release number, compiled into the first line of `redline help`: no commit hash or date, so a build stays a function of the sources
VERSION := $(shell cat ../VERSION)
CLI_SRC := cli/main.c cli/config.c cli/super.c cli/engines.c engine/json.c engine/http.c

all: $(BUILD)/redline

every:   # each model's engine, then redline
	for m in $(MODELS); do $(MAKE) MODEL=$$m || exit 1; done
	$(MAKE) -f cli.mk

# each engine by its own model's build (incremental; make reads the file's time again afterwards, so an unchanged engine re-links nothing)
$(ENGINES): $(BUILD)/engine-%/redline: FORCE
	$(MAKE) -s MODEL=$* $@

# the engines as data, and the table engines.h declares: {start, end, red_id, code} per model, then a zero entry
$(BUILD)/cli/engines.S: $(ENGINES) $(MODELS:%=models/%/model.h) cli.mk ../models.list
	@mkdir -p $(@D)
	@{ echo '.section .rodata'; \
	   for m in $(MODELS); do s=$$(echo $$m | tr - _); printf '.balign 16\neng_%s:\n.incbin "%s/engine-%s/redline"\neng_%s_end:\ncode_%s: .asciz "%s"\n' $$s $(BUILD) $$m $$s $$s $$m; done; \
	   echo '.section .data.rel.ro'; echo '.balign 8'; echo '.globl redline_engines'; echo 'redline_engines:'; \
	   for m in $(MODELS); do s=$$(echo $$m | tr - _); id=$$(sed -n 's/^#define MODEL_RED_ID \([0-9]*\).*/\1/p' models/$$m/model.h); \
	     test -n "$$id" || { echo "models/$$m/model.h: no MODEL_RED_ID" >&2; exit 1; }; \
	     printf '.quad eng_%s, eng_%s_end, %s, code_%s\n' $$s $$s $$id $$s; done; \
	   echo '.quad 0, 0, 0, 0'; echo '.section .note.GNU-stack,"",@progbits'; } > $@

# the same table as text for the tests (tests/run.sh exports its path as $REDLINE_ENGINES): "<code> <red_id>" per model, in the table's order
$(BUILD)/cli/engines.list: $(MODELS:%=models/%/model.h) cli.mk ../models.list
	@mkdir -p $(@D)
	@for m in $(MODELS); do echo "$$m $$(sed -n 's/^#define MODEL_RED_ID \([0-9]*\).*/\1/p' models/$$m/model.h)"; done > $@

# assembled on its own, as kernels.o is: given to the link as a .S, gcc names a symbol after a random temporary file,
# and no two builds would be identical
$(BUILD)/cli/engines.o: $(BUILD)/cli/engines.S

$(BUILD)/redline: $(CLI_SRC) ../VERSION cli/*.h engine/json.h engine/http.h $(BUILD)/cli/engines.o $(BUILD)/cli/engines.list
	$(CC) $(CFLAGS) -DREDLINE_VERSION='"$(VERSION)"' -Iengine -Icli -o $@ $(CLI_SRC) $(BUILD)/cli/engines.o $(LDFLAGS)

FORCE:
.PHONY: all every FORCE
