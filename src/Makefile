# Standalone engine. Host code is C11 (libc, libm, libdl, pthread); device code is HIP: one code object per file in
# layers/kernels/ (shared) and models/<model>/kernels/, built for gfx1201 and embedded in the binary. engine/ holds the inference
# runtime every model shares (loader, tokenizer, device layer, server, CLI), with its C tests in engine/test/; layers/ holds the
# layer ops (GDN, attention, dense linear, trellis GEMV) and kernels that more than one model links; <model>/ holds one model's shapes (model.h), forward pass, chat
# template, tokenizer specifics, kernels and C tests, listed in models/<model>/model.mk. MODEL selects the model at build time
# (a second model is a build variant, never a run-time switch). Output goes to $(OUT): $(BUILD)/engine-<model>
# (BUILD defaults to build/ beside src/; override with BUILD= or OUT=); nothing is written inside src/.
MODEL ?= qwen3_8-27b
MDIR := models/$(MODEL)
ifeq ($(wildcard $(MDIR)/model.mk),)
$(error MODEL=$(MODEL): no $(MDIR)/model.mk)
endif
.DEFAULT_GOAL := all   # a rule in the model's makefile must not become the default
# OUT before the model's makefile, so that its own rules can name $(OUT)
BUILD ?= $(abspath ../build)
OUT ?= $(BUILD)/engine-$(MODEL)
include $(MDIR)/model.mk
CC ?= cc
# Device compiler: the clang of /opt/rocm, which needs the HIP headers (a ROCm install may ship the runtime without them).
# Override with ROCM=<tree>, or HIPCC= for another toolchain.
ROCM ?= /opt/rocm
HIPCC ?= $(if $(ROCM),$(ROCM)/lib/llvm/bin/clang++ -x hip)
CFLAGS ?= -std=c11 -fms-extensions -Os -Wall -Wextra -Werror -ffunction-sections -fdata-sections
LDFLAGS ?= -Wl,--gc-sections -ljpeg -lpng -ldl -lm
# The tests are built for speed, not size: their host-side references (loops over millions of elements) dominate a test's time.
TEST_CFLAGS ?= $(subst -Os,-O2,$(CFLAGS)) -Wno-error=maybe-uninitialized
# clang 24 does not find the device libraries of its own install tree: name them.
HIPFLAGS ?= -Ilayers/kernels -I$(MDIR) --offload-arch=gfx1201 --offload-device-only -O3 -std=c++17 $(if $(ROCM),--rocm-device-lib-path=$(ROCM)/lib/llvm/amdgcn/bitcode)

# a model's kernels: its own directory, plus the shared ones it names in LAYER_KERNELS (model.mk)
KDIRS := layers/kernels $(MDIR)/kernels
$(foreach k,$(LAYER_KERNELS),$(if $(wildcard layers/kernels/$(k).hip),,$(error LAYER_KERNELS: no layers/kernels/$(k).hip)))
KERNELS := $(sort $(LAYER_KERNELS) $(basename $(notdir $(wildcard $(MDIR)/kernels/*.hip))))
vpath %.hip $(KDIRS)
COS := $(KERNELS:%=$(OUT)/%.co)
LP := (
RP := )
KDEF := -DKERNELS='$(foreach k,$(KERNELS),X$(LP)$(k)$(RP))'

all: $(OUT)/redline

# The C tests (engine/test/test.h; tests/run.sh runs them). Host tests need no model and no engine link: engine/test/<name>.c with the sources
# HOST_SRC_<name> names, built once into $(BUILD)/host. Every other test links this model's engine: each engine/test/*.c that is not a host
# test (shared code checked per model), the model's own models/<model>/test/*.c (but OWN_TESTS, which model.mk builds itself), and the
# layers/test/*.c that model.mk lists in LAYER_TESTS (a layer's kernels are checked in a build of a model that links them).
# The tests that run the built executable ($REDLINE, over its command line and HTTP; a model's weights from $MODELS_DIR) link no engine, whatever the model: RUN_TESTS
# below for the ones that need no model, and a model's RUN_OWN_TESTS (set in its model.mk, built into $(OUT), listed with that model's tests) for the ones that serve it. Every
# model has the same four serve tests, serve_{check,clients_check,sessions_check,concurrent_check}: a ten-line wrapper in models/<model>/test/ that describes the model
# (a descriptor struct) and runs the shared body, engine/test/serve_<name>_test.h. Model-only checks go in the wrapper, as hooks the body calls.
# A model's own run tests (RUN_OWN_TESTS in its model.mk) are built the same way, but into $(OUT) and listed with that model's tests.
RUN_TESTS := cli_check
HOST_TESTS := ckpt_table_check host_check http_check $(RUN_TESTS)
HOST_SRC_ckpt_table_check := engine/ckpt.c
HOST_SRC_host_check := engine/sample.c engine/json.c
HOST_SRC_http_check := engine/http.c engine/json.c
$(foreach t,$(RUN_TESTS),$(eval HOST_SRC_$(t) := engine/json.c))
SHARED_TESTS := $(filter-out $(HOST_TESTS),$(basename $(notdir $(wildcard engine/test/*.c))))
MODEL_TESTS := $(filter-out $(OWN_TESTS) $(RUN_OWN_TESTS),$(basename $(notdir $(wildcard $(MDIR)/test/*.c))))
ALL_TESTS := $(SHARED_TESTS) $(MODEL_TESTS) $(LAYER_TESTS) $(OWN_TESTS) $(RUN_OWN_TESTS)
TEST_DEFS := -DTEST_GOLDEN='"$(abspath ../tests/golden)"'

tests: $(HOST_TESTS:%=$(BUILD)/host/%) $(ALL_TESTS:%=$(OUT)/%)
	@printf '%s\n' $(ALL_TESTS) > $(OUT)/tests.list
	@printf '%s\n' $(HOST_TESTS) > $(BUILD)/host/tests.list

# For a build outside this tree that links the engine (an extra harness): `make -s MODEL=<code> print-SRC` prints a variable
# (SRC, INC, KDEF, HDRS, CFLAGS, LDFLAGS, CHAT_DEFS); paths are relative to this directory, and $(OUT)/kernels.o is the kernels' object.
print-%:
	@echo "$($*)"

# -cuid: clang otherwise names a symbol after a hash of the output path, so the same source built in another directory
# would give a different binary.
$(OUT)/%.co: %.hip $(wildcard $(KDIRS:%=%/*.h)) Makefile
	$(if $(HIPCC),,$(error no HIP toolchain: install ROCm with amdgpu-install --usecase=graphics,hiplibsdk,rocm --gfxversion=gfx1201 (README.md, Requirements), or set ROCM= or HIPCC=))
	@mkdir -p $(OUT)
	$(HIPCC) $(HIPFLAGS) -cuid=$* -o $@ $<

# the code objects as data: co_<name> .. co_<name>_end
$(OUT)/kernels.S: $(COS) Makefile
	@mkdir -p $(OUT)
	@{ echo '.section .rodata'; echo '.balign 16'; \
	   for k in $(KERNELS); do printf '.globl co_%s\nco_%s:\n.incbin "%s/%s.co"\n.globl co_%s_end\nco_%s_end:\n.balign 16\n' $$k $$k $(OUT) $$k $$k $$k; done; \
	   echo '.section .note.GNU-stack,"",@progbits'; } > $@

$(OUT)/kernels.o: $(OUT)/kernels.S
	$(CC) -c -o $@ $<

HDRS := engine/*.h layers/*.h $(MDIR)/*.h
INC := -Iengine -Ilayers -I$(MDIR)

TEST_LINK = @mkdir -p $(OUT) && echo "  test $@" && $(CC) $(TEST_CFLAGS) $(KDEF) $(CHAT_DEFS) $(TEST_DEFS) $(INC) -Iengine/test -Ilayers/test -o $@ $< $(SRC) $(OUT)/kernels.o $(LDFLAGS) -lpthread
$(SHARED_TESTS:%=$(OUT)/%): $(OUT)/%: engine/test/%.c engine/test/*.h $(SRC) $(HDRS) $(OUT)/kernels.o
	$(TEST_LINK)
$(MODEL_TESTS:%=$(OUT)/%): $(OUT)/%: $(MDIR)/test/%.c engine/test/*.h $(wildcard layers/test/*.h $(MDIR)/test/*.h) $(SRC) $(HDRS) $(OUT)/kernels.o
	$(TEST_LINK)
$(LAYER_TESTS:%=$(OUT)/%): $(OUT)/%: layers/test/%.c engine/test/*.h $(wildcard layers/test/*.h) $(SRC) $(HDRS) $(OUT)/kernels.o
	$(TEST_LINK)
$(RUN_OWN_TESTS:%=$(OUT)/%): $(OUT)/%: $(MDIR)/test/%.c engine/test/*.h engine/json.c engine/*.h
	@mkdir -p $(OUT)
	$(CC) $(TEST_CFLAGS) $(TEST_DEFS) -Iengine -Iengine/test -Icli -o $@ $< engine/json.c $(LDFLAGS)

.SECONDEXPANSION:
$(HOST_TESTS:%=$(BUILD)/host/%): $(BUILD)/host/%: engine/test/%.c engine/test/*.h $$(HOST_SRC_$$*) engine/*.h
	@mkdir -p $(BUILD)/host
	$(CC) $(TEST_CFLAGS) $(TEST_DEFS) -Iengine -Iengine/test -Icli -o $@ $< $(HOST_SRC_$*) $(LDFLAGS)

$(OUT)/redline: engine/main.c $(SRC) $(HDRS) $(OUT)/kernels.o ../VERSION
	@mkdir -p $(OUT)
	$(CC) $(CFLAGS) $(KDEF) -DREDLINE_VERSION='"$(shell cat ../VERSION)"' $(INC) -o $@ engine/main.c $(SRC) $(OUT)/kernels.o $(LDFLAGS)

clean:
	rm -rf $(OUT)

.PHONY: all tests clean

