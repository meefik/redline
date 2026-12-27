# Notes for coding agents

How to build, run, change and check redline. What it does, how users install and run it, and every option: [README.md](README.md) (written for users; technical detail belongs here).

## Never

- Use a GPU that has someone else's process, or stop a `redline` process you did not start.
- Write into `models/` (build new model files in `build/models/<model>`), or make `ref.red` again to make a failing `score` pass.
- Loosen a test's threshold to pass, or make a golden from the engine.
- Add a format, dtype code or dtype branch.
- Write build output inside `src/`, `git add -A`, or commit unless asked.

## Layout

- `src/engine/`: the engine, model-agnostic. `src/engine/model_api.h` is the whole contract a model's `model.h` fulfils. Shared serve test bodies: `src/engine/test/serve_<name>_test.h`.
- `src/layers/`: shared HIP kernels and their C launchers.
- `src/models/<model>/`: model-specific code, `model.mk` and `test/`. The models are engine-agnostic. The model codes: `qwen3_8-27b`, `inkling-2-mini`, `qwen4-35b-a3b`, `muse-glimmer-1_5-30b` (`MODELS` in the `Makefile` and in `src/cli.mk`).
- `src/cli/`, `src/cli.mk`: the `redline` command line.
- `redline.example.yml`: every key of `redline serve`'s settings file, `redline.yml`, at its default.
- `models/`: model folders (`.red` parts only); the default `MODELS_DIR`. Not in git, shared, and mapped by running servers.
- `scripts/`: `quantize.py` and `pack.py` (checkpoint to `.red`), `ref.py` (records the bf16 reference, makes `ref.red`), `golden.py` (a model's tokenizer, chat and vision goldens), `gptq.py` (GPTQ's documents and Hessians), `calibrate.py` (a model's calibrated files in one command, and with `--search` its width search), `widths.py` (the width search: library, designs, fit, solve, assemble), `perf.py` (speed tools: `ab`, `step`, `rows`; Speed), `models.py` (the models' facts the scripts share; the codes are `models.list`) and `specs/` (a model's widths).
- `tests/`: the test runner (`tests/run.sh`), `tests/golden` (expected values made by reference implementations, never by the engine; "Golden files" in Reference below) and `tests/corpus` (the 66 KL documents `kl-v1` and the two bench texts that `ref.red` is built from; `calib-v1`, 90 documents of the calibration text, never used to measure; `vision-v1`, the images and their cases).
- `build/`: all output (`BUILD=<absolute dir>` to move it: the build runs in `src/`, so a relative `BUILD` lands inside `src/`). Never write build output inside `src/`. `build/ref/<model>` holds the bf16 recordings `ref.py pack` reads: hours to make again, never delete them.

## Build

```bash
make engine             # build/redline, every model's engine embedded; MODEL=<code> builds one model's engine alone
make tests              # build the C tests only; M=<code> builds one model's
make check              # build and run the C tests; a GPU test skips without a GPU
make check T=<name>     # filter tests by name
make check M=<code>     # build and run one model's tests only (no score run)
make check MODELS_DIR=<absolute dir>   # model folders for the tests that run a model and for the score run (absolute: the make runs in src/, a relative one fails the serve tests)
```

Always build with `-j$(nproc)`: it compiles each model's kernels and tests in parallel and gives the identical binary; the tests always run one at a time.

`MODELS_DIR` defaults to `./models`; the tests that need a model and `redline score` skip if it is missing. `make check` lists the slowest tests at the end. It takes about 2 minutes without models and about 10 with them. A run without a GPU skips the kernel and model tests, so green there proves nothing about a kernel or numerics change: run those on the GPU.

The engines link the system's libjpeg and libpng (`src/engine/image.c`; `apt install libjpeg-dev libpng-dev`).

The device code needs the HIP toolchain of `/opt/rocm`, with the HIP headers, installed with `amdgpu-install --usecase=graphics,hiplibsdk,rocm --gfxversion=gfx1201` (README.md, Requirements); `ROCM=` or `HIPCC=` override it. gfx1201 (the R9700) is the target. Without a GPU, build and run the tests that skip the GPU.

## Run

- `build/redline bench --prompt "<prompt>" --temperature 0 --max-tokens 60 --ctx 256 --json <model name>` (`--models <dir>`, default `./models`) for one greedy answer (the `answer` field; without `--temperature 0`, bench samples with the model's defaults).
- `build/redline score --models models <model name>` measures quality against the folder's `ref.red` and exits 1 if it moved.
- `.venv/bin/python scripts/ref.py score <model folder> <out.npz>` scores a folder on all 66 `kl-v1` documents of `build/ref/<model>` and keeps each document's KL, top-1 and NLL: compare two builds by the paired per-document differences (`ref.red` holds the same documents, but `score` prints their means alone). One free GPU, about 2.5 minutes.
- `build/redline serve --config <file>` for the server: every setting (models folder, listen address, models and their keys) is the file's (README.md, Settings, and `redline.example.yml`). Without `--config` it reads `./redline.yml` when there is one: a server you start for a check gets a file of its own. `score` and `bench` take arguments only.
- `make check` with models takes about 10 minutes and `serve` never exits: give them a timeout, start `serve` in the background, keep its PID and stop only that one.

GPU rules (breaking them gives wrong results or disturbs someone's work):

- One process on the GPU at a time: check `amd-smi` before starting one.
- Run GPU commands with `ROCR_VISIBLE_DEVICES=<n>` (e.g. `ROCR_VISIBLE_DEVICES=<n> build/redline bench ...`, `ROCR_VISIBLE_DEVICES=<n> make check`), so that they use one GPU only. `<n>` is the index of a free R9700: `amd-smi process` shows which GPUs have processes, and `amd-smi list` gives each index's PCI address (`/dev/dri/by-path/pci-<address>-card` links it to `cardN`; on a machine with one GPU, `cardN` is not necessarily index N, so check). Never use a GPU that has someone else's process. Set `ROCR_VISIBLE_DEVICES`, not `HIP_VISIBLE_DEVICES`, and not both.
- `redline serve` runs its models in worker processes named `redline`: after stopping it, wait until `pgrep -x redline` finds none before the next GPU job.
- `quantize.py` and `ref.py pack` use the GPU too: the same rules apply.

## The process

Every change follows it.

1. **Classify** the change: its track (below) decides the checks and the gate.
2. **Baseline**, before editing: build the unchanged tree and record what the gate compares, for each model the change affects, on the GPU you will keep using. A number without a baseline from the same GPU and flags means nothing. `build/redline` is rebuilt by `make check` and `make engine`, so it is no baseline: for a series, build the base commit in a git worktree (`git worktree add <dir> <commit>`, then `make -j$(nproc) engine BUILD=<abs dir>/build` there) and keep that binary.

   ```bash
   make -j$(nproc) engine BUILD=$(pwd)/build/base
   ROCR_VISIBLE_DEVICES=<n> build/base/redline score --models models <model>
   ROCR_VISIBLE_DEVICES=<n> build/base/redline bench --models models --runs 3 --json <model> > build/base/bench-<model>.json
   ```

3. **Change**: the smallest change that does it, in the shared place first (Development, below).
4. **Narrow check**: `make -j$(nproc) check M=<code> T=<name>` for what you touched. Never re-run an unchanged check. Run the essential tests only while developing: the one test of the code you changed (a kernel's `<kernel>_check`; for a model's step or drafting path, the one path check that covers it: `run_check`, `spec_decode_check`, `run_paths_check` or `batch_check`), not the model's whole `M=<code>` run. The whole `make check` (about 10 minutes with models) belongs to the final gate alone, never after each step of a series of changes; a change that leaves the numerics bit-identical needs no `score` run until the gate.
5. **Measure** against the baseline, when the track asks for it during development, with the lightest bench that shows the claim (Speed, "Fast iterations").
6. **Final gate**, once, when the change is finished:
   1. `ROCR_VISIBLE_DEVICES=<n> make -j$(nproc) check` with the model folders (this runs `score/<model>` too);
   2. wait until `pgrep -x redline` finds none (the serve tests leave workers that take a moment to exit);
   3. `ROCR_VISIBLE_DEVICES=<n> build/redline bench --models models --runs 3 --json <model>` for each affected model, with the baseline's flags;
   4. compare with the baseline: prefill, decode, drafted decode and drafted tokens per step. A drop larger than the ± range of both runs is a regression: fix it or explain it.
7. **Report**: what changed and why; which tests ran on the GPU and which skipped (and why); a before/after table of `score` and the `bench` medians. Commit only if asked.

A docs-only change has no gate.

### Tracks

| Track | Typical files | Narrow check | Measure while developing | Gate |
|---|---|---|---|---|
| Host engine (sessions, sampling, HTTP, JSON, CLI) | `src/engine/*.c`, `src/cli/` | `make check T=host/` or the test's name; no GPU needed | – | `make check` (and `T=serve` if serve behaviour changed); `bench` on every model |
| Shared kernel | `src/layers/` | its test `src/layers/test/<kernel>_check.c` on the GPU (`make check M=<code> T=<kernel>_check`, `<code>` a model that lists it in `LAYER_TESTS`), then `make check M=<code>` for every model whose `model.mk` lists the kernel in `LAYER_KERNELS` | `bench` on those models | `make check`, `score` and `bench` on those models |
| Model code | `src/models/<code>/` | `make check M=<code>` or `T=<code>/<test>` | `score` and `bench` for that model | `make check`, `bench` for that model |
| Engine–model contract | `src/engine/model_api.h` | `make check M=<code>` for every model, all updated in the same change | – | `make check`, `bench` on every model |
| Speed | any | the checks of what you touched stay green | `bench --runs 5` per change (Speed) | `make check`, `score`, `bench` |
| Model files | `.red`, `scripts/` | `make check M=<code> MODELS_DIR=$(pwd)/build/models` | `score` and `bench` on the new files | Model files |

A shared kernel's split-K, summation order or rounding moves every row count together: a verify row must equal its plain decode step bit for bit, and each model's path checks (`run_paths_check`: Inkling; `batch_check`: Qwen3.8, Qwen4, Inkling) pin that at its own shapes only (a split-K change once passed Qwen3.8's and failed Inkling's). Run them for every model that uses the kernel before the commit, not at the gate. `op_tq_lin`'s split table `sp` is one for 1, 2 and 3-16 rows for this reason.

### Speed

Decode is memory-bound: the bytes of weights and KV a step reads decide its speed.

1. **Ceiling**: work out the bytes one decode step reads and divide by the card's bandwidth. Close to the measured rate: only fewer bytes help (format, fusion, KV). Far from it: the kernel is the problem.
2. **Profile** before editing: `/opt/rocm/bin/rocprofv3 --kernel-trace -d <dir> -- build/redline bench ...` (environment traps in Adding a model: one step's kernels by name) tells which kernels take the time; `scripts/perf.py step NAME` prints one plain decode step's kernels by time. Per-launch averages mix prefill and decode: read one decode step. A kernel far below the bandwidth ceiling with few workgroups (a model with few KV heads) is a launch-shape problem before it is a kernel problem. To size a lever before writing it, **ablate**: make the code a no-op (results wrong, timing only) and read the step-time drop as its upper bound (once: a kernel's rotation 1.6 ms, its decode arithmetic 2.0 ms, a launch 0.3 ms of a 37 ms step: the fusion was not built). `hipcc` with the Makefile's `HIPFLAGS` and `-Rpass-analysis=kernel-resource-usage` (VGPRs, occupancy, LDS) or `-S` (count a loop's opcodes) says what a kernel costs a weight.
3. **One change per measurement**: `scripts/perf.py ab BASE NEW` (alternating, same GPU, seed, texts and contexts; the GPU is `--gpu`, default 0, which overrides `ROCR_VISIBLE_DEVICES`; both the prose and the code text: speed follows content; it waits for a free GPU), sized as in "Fast iterations" below. A sampled bench moves its text with any rounding change, so drafted tok/s and tokens a step differ between builds by luck (±10 %): judge such a change by prefill, plain decode and `--spec-rows W` (the step's ms, which `perf.py ab --spec-rows W` prints), or by many `--seeds`.
4. **Keep** a change only if the median improves by more than the ± range of both runs, the numerics contract holds (the bit-stable paths stay bit-stable) and `score` does not move, or the commit says why it moved.
5. A second implementation of something shared needs the measurement that justifies it, in a comment.
6. A model's row-cost tables (`SPEC_MS`, which the engine's choice of verify rows weighs) are made with `scripts/perf.py rows` (`bench --spec-rows W` forces each width), on a free GPU, one table for each number of sessions; they hold ratios, which move far less with the power cap than milliseconds; make them again after a change to the kernels of rows 3-16.
7. A model's own constants are measured, not inherited: its prefill chunk (`CH` in its `run.c`; Glimmer 4096, 8192 gave nothing), the decode attention's segment lengths (they set the merge order, so a change moves rounding; Glimmer 512 global, 128 sliding) and the split-K of `op_tq_lin`.

#### Fast iterations

A series of speed changes is many short cycles: keep each one to minutes, and leave the slow checks to the final gate.

- **Context:** `--ctx 4096` unless the cost grows with the context (attention, the KV pool, its pages: 16k or more); a 4k bench takes about 40 s, a 16k one several minutes.
- **Rounds:** `perf.py ab --rounds 2` (1 for a first look), 3 for a gain near the noise.
- **One model:** bench the model the change touches; for a shared kernel, the model that uses it most, then a 4k look at the others before the commit.
- **Output:** `--max-tokens` does not shorten a bench on the fixed texts; keep `--concurrent 1` unless the change is in the batched step.
- **Profile once per idea:** one traced bench at the context that matters (`--runs 1`), then ablate (Speed, step 2) to size the lever before writing code; do not trace again to confirm a gain the bench shows.
- **A sweep is a scratch override** (an environment variable read in the launcher, never committed) run over every shape class with `--spec-rows` or a plain bench; noise is about ±0.2 tok/s or ±0.15 ms, so a candidate inside it is no gain.
- **Record** each cycle, kept or rejected, with its numbers and the bench's flags, and commit a kept change on its own, its message saying what ran and what did not.

### Numerics failures

- Never loosen a threshold to pass, and never remake a golden from the engine ("Golden files" in Reference below): when a golden check fails, the engine or the test is wrong.
- Bottom up: the kernel's own test (its double-precision C reference), then the model's layer checks (`moe_check`, `gdn_check`, ...), then the forward and path checks (`run_check`, `run_paths_check`, `batch_check`), then `score`.
- Find the pair of paths that disagree (prefill and decode, chunked and whole, batched and alone, drafted and plain): the contract (`src/engine/test/contract.h`) holds between each pair, and the first pair that breaks it points to the code at fault.

### Model files

`models/` is not in git, is shared, and a running `serve` maps its files: writing one in use can crash it, and some files are hard links (editing in place changes the other copies too). `ref.red` carries the `meta.core_id` of the core it was measured with, and the engine refuses a pair that does not match.

| Change | Files to make again |
|---|---|
| quantisation (bits, allocation), `quantize.py` or `pack.py` | the affected parts (`core.red`, `drafter.red`, `ngram.red`), then `ref.red` |
| a tensor name or layout the engine reads | the affected parts, then `ref.red` |
| a deliberate numerics change, weights unchanged | `ref.red` only (`ref.py pack` on the same core) |
| the `.red` format or header | every part of every model (a contract change) |
| a `redline.yml` key | `src/cli/config.c`, `cli_check`, README.md and `redline.example.yml` |

1. **Baseline**: as in the process, and keep the old `ref.expect` (the numbers `score` prints) and the file sizes.
2. **Build in a new folder**, never in `models/<model>` (check the room with `df` first, a core is up to 18 GB):

   ```bash
   mkdir -p build/models/<model>
   ln models/<model>/<unchanged part>.red build/models/<model>/      # unchanged parts: hard links, no copy
   ROCR_VISIBLE_DEVICES=<n> .venv/bin/python scripts/quantize.py <code> <checkpoint> <q dir> ...
   python3 scripts/pack.py <code> <q dir> build/models/<model> ...
   ROCR_VISIBLE_DEVICES=<n> .venv/bin/python scripts/ref.py pack build/models/<model> build/ref/<model>
   ```

   The arguments of `quantize.py` and `pack.py` differ per model: "Make a model from its checkpoint" in Reference below. `ref.py pack` scores the folder with `build/redline`, so build the engine the files are for first; it reuses the recording in `build/ref/<model>` (it depends on the checkpoint and the corpus only).
3. **Gate**: `ROCR_VISIBLE_DEVICES=<n> make -j$(nproc) check MODELS_DIR=$(pwd)/build/models` and `bench --models build/models` on the new folder. `ref.py pack` writes the numbers the new build measures as the expected ones, so the new `score` passes by construction: the quality gate is the old `ref.expect` against the new one (KL mean, top-1, PPL ratio, bpw), with the old engine on the old files against the new engine on the new ones. A loss of quality is a quantisation decision: report it, do not accept it.
4. **Report**: the before/after numbers and sizes, every command with its arguments (the files are not in git: the commit body records them), and whether the old files still run on the new engine. Only the user replaces `models/<model>`, after stopping their servers.

Make `ref.red` again only for a new core, a deliberate numerics change or a change of the reference itself (its documents), and say which: never to make a failing `score` pass.

### Calibrated models

How the shipped files are made: GPTQ from the bf16 reference (`scripts/gptq.py`, `ref.py calibrate`, `quantize.py --hessians`). The layers: `gptq.py` is the library (`docs` makes the documents, `check` tests the loop), `ref.py calibrate` writes the Hessians with it, `quantize.py --hessians` codes with them, and `calibrate.py` runs all of those and `pack.py`. It is a Model files change: gate it as there, on `ref.expect` and `bench`. Needs the `.venv`, the checkpoint and its DFlash2 drafter checkpoint, the bf16 recording `build/ref/<model>` (hours to make again, never delete), a built `build/redline` and one free GPU.

```bash
ROCR_VISIBLE_DEVICES=<n> .venv/bin/python scripts/calibrate.py <model> <checkpoint> <drafter checkpoint> [--out build/models/<model>]
```

One resumable command (run a stopped one again with the same line; `--layers N` is a smoke run of the plumbing: the first N layers, no pack; `--dry-run` prints the commands and runs none). Its steps are in the script's header: the documents (`build/calib/<model>`), the Hessians (`build/hess/<model>`), the trellis checkpoint (`build/q/<model>`), the `.red` parts, `ref.red`. The Hessians decide the passes (`MODELS` in the script):

| Model | Hessians | Pass | Coding on one R9700 |
|---|---|---|---|
| Qwen3.8 | 111 GB | all 64 layers at once | 3-4 min a layer |
| Muse-Glimmer | 2.3 GB a layer, 121 GB | 13 layers, coded right after (`quantize.py --layers N --linears-only`), then dropped | 5 min a layer, 4 min a pass |
| Inkling | 128 GB | one layer | 14-16 min a pass and as much to code a layer's experts |
| Qwen4 | experts 184 GB | four layers, their experts coded right after (`--experts-only A:B`), then dropped | about 50 min a chunk |

Disk: a model's Hessians must fit beside everything else (`df` first; the chunked passes exist for that). Memory: the quantiser holds about 1 GB (`gptq.Hessians` opens a file per call; do not cache the mapped files: edits make their pages private and a run reached 80 GB).

- **Widths** are `quantize.py`'s defaults, except where `scripts/specs/<model>.json` exists (each unit's width, `head`, `embed`; read when neither `--spec` nor `--bits` is given; Inkling's holds its experts' layers only: `quantize.py inkling-2-mini <checkpoint> <out> --hessians build/hess/inkling-2-mini --calibrate experts` codes them, then `pack.py ... --experts <out>/experts`). A spec is part of the model's recipe: change it by editing the file, run again (the shards of unchanged units are reused) and gate the change on the paired per-document differences over all 66 `kl-v1` documents (Width search).
- Without a spec Qwen3.8 would be 3 bits everywhere (KL 0.0321 against 0.0176): never ship that.
- Gate with an absolute `MODELS_DIR`.

### Width search

A model's `scripts/specs/<model>.json` is found by measuring, not guessed. Needs the Hessians (Calibrated models) and the time of both GPUs. Tool: `scripts/widths.py` (`library`: a width's library, in passes; `designs` and `run`: the designs, built and scored by one worker a card; `assemble`, `fit`, `solve`, `compare`).

0. **One command:** `ROCR_VISIBLE_DEVICES=0,1 .venv/bin/python scripts/calibrate.py <model> <checkpoint> <drafter checkpoint> --search` runs the shipped-files steps on the first card, then steps 1 to 3 below on every card (library, designs, scores) and prints the fit; steps 4 to 6 are decisions and stay by hand. Qwen3.8's layout is untested with it (Muse-Glimmer's was run by hand with the same tools).
1. **Library:** every linear at each width, from the same Hessians, into `<lib>/q3/k<k>` (`widths.py library <model> <checkpoint> <k> <out> [--first A --last B]`, one process a card on half the layers each; or `quantize.py --bits k --head-bits k`). Partial widths are `k<k>a`, `k<k>b`, a head alone `h<k>`, an embedding alone `e<k>`; a width folder may hold only layers (the complete one gives the tokenizer, rest, embedding, head, config). `widths.py assemble <model> <lib> <spec> <out art dir>` then makes any allocation in about a minute with no coding. A model's units are in `MODELS` (`scripts/models.py`). Qwen4's are its routed experts, one unit a layer at 4, 5 or 6 bits: `widths.py library qwen4-35b-a3b <checkpoint> 5,6 <lib>` makes the Hessians four layers at a time and codes both widths from them (about 20 hours on one R9700); `<lib>/art` and `<lib>/k4` are the shipped calibrated ones.
2. **Measure on all 66 documents** (`ref.py score <folder> <tag>.npz`, the spec beside it as `<tag>.json`; the folder is named as the model). `widths.py compare` gives the paired per-document difference, whose standard error is several times smaller than that of two means.
3. **Fit, do not rank.** `widths.py designs` writes the classes (all units of a kind at the higher width), each class in four depth bands, and 40 random halves; `widths.py run` builds and scores them (one worker a card, a design in 1.5-2 minutes). `widths.py fit` a smooth profile along the depth per class: its leave-one-out error picks the knot count and smoothness. Picking units one at a time by their single measurement chose noise (predicted -0.0040 KL, gave -0.0006).
4. **Solve and build:** `widths.py solve` the units for a size (predicted KL is optimistic by 0.001-0.002: the units were picked for their fitted gain), `assemble`, measure the build and its neighbouring sizes.
5. **Split halves:** fit on `--docs even`, compare on `--docs odd`, and the other way round; trust the held-out gain.
6. **Prices differ by tensor:** the head is read every step (its bytes cost speed), the embedding is a one-row gather (file size and VRAM, no decode bytes). A width's coding time grows with it (Qwen3.8 3, 4, 5 bits: 3.1, 4.2, 9.8 minutes a layer), and 5 bits gained less a GB than 3 to 4, so units are 3 or 4.

**Routed experts (Inkling):** a model whose experts have a width a layer (`EXPERTS` in `scripts/models.py`) has one unit a layer, `L<i>.experts`, over the NVFP4 layers 0-19 (the MXFP8 layers 20-23 stay at 6 bits). The library is `<lib>/k<k>/layer<i>.safetensors` plus `config.json` (`k4` is the shipped calibrated experts, all 24 layers, and `<lib>/art` is `quantize.py`'s art), the other widths hold layers 0-19; `widths.py designs/run/fit/solve --widths 3,4,5,6` take any number of widths. Code a width with the Hessians (Calibrated models) through `quantize.py inkling-2-mini ... --hessians <dir> --calibrate experts --spec <a spec whose "default" is that width>` (about 15 minutes a layer a card; layers whose file exists are skipped if coded at the same width and calibration, else refused (a file from before these were recorded: by its width alone)). The size to hit is a budget of the 1M-token KV pool: 16 KiB a token is 17.2 GB, and the shipped build leaves 0.29 GB; a layer's 4 to 5 bits costs 0.127 GB, 4 to 3 saves 0.13 GB.

Results (KL on the 66 documents):

| Model | Spec | KL | Notes |
|---|---|---|---|
| Qwen3.8 | 151 of 256 units at 4 bits, the rest 3 | -10.7 % against the file it replaced, at its speed | between halves about -5 % (-1.6 % to -13 %): trust that |
| Muse-Glimmer | 141 of 208 at 4 bits, head 5 | 0.0202 (head 6: 0.0201; all 4: 0.0161, all 3: 0.0399) | decode 37.5 against 35.0 tok/s (+1 % and -168 MB with the 5-bit head: +0.00010 KL, top-1 unchanged, a sixth of the linears' price a GB); 62 designs, LOO rmse 0.0004; 11.4 GB of linears; halves lose about 4 %; 12.0 / 10.8 / 10.2 GB gave 0.0172 / 0.0246 / 0.0296 |
| Qwen4 | experts all 4 bits (shipped, no spec); no mix adopted, for room | 0.0310 (experts all 5: 0.0244, all 6: 0.0225; calibrated) | 51 designs over 4/5/6 bits, LOO rmse 0.00022 (K=4, lam=10). Built and measured: 28 of 40 layers at 5 bits, 0.02601 (-16 %, predicted 0.0262), top-1 94.47 against 94.02 %, core 21.3 against 18.5 GB; at ctx 16000 and 300 W prose decode 5-9 % and drafted 13 % slower with wide run-to-run spread (cause not found), code about the same; peak VRAM 30.4 against 27.6 GB at a 512k-token KV pool, and out of memory at 1M (`--kv-gpu-tokens 1048576`), where the shipped core peaks at 32.4 GB, 1.8 GB free on one session. The vision tower (`vision.red`, about 0.6 GB, 0.4 GB of scratch for a 2048 x 2048 picture) takes part of that room. Dense units, searched first and stopped: all five bits +4.2 % KL for about +5 % plain decode |
| Inkling | 16 of 20 NVFP4 layers (4-19) at 4 bits, 0-3 at 3, experts only; layers 20-23 stay 6 | 0.01050 (+3.9 % against all 4 bits, 0.01010, +3.9 standard errors; all 3: 0.0171, all 5: 0.0086, all 6: 0.0080), top-1 96.66 against 96.67 % | chosen for room, not quality: 14.0 GB core (-0.5 GB), peak 33.41 against 33.92 GB at the 1M-token KV pool (`--kv-gpu-tokens 1048576`), so 0.80 against 0.29 GB free of a 34.2 GB card; at ctx 16000 on one and eight sessions, prefill 5,995 / 5,980, decode 59.9 / 60.0, drafted 69.1 / 109.1 tok/s (the shipped files' README row was 5,880 / 5,873, 59.9 / 60.0, 66.8 / 110.6). 56 designs, LOO rmse 0.000185 (K=8, lam=0); no mix smaller than all 4 bits matched it, and the fit's best gain above all 4 bits was about -3 %, inside its optimism. The 14-layer mix (6-19 at 4, 9.43 GB, +8.4 %) failed `run_paths_check` (prefill against decode L2 0.0405 against 0.04): too many 3-bit layers for the contract. Calibration changed 5 and 6 bits little (all 5: 0.00880 uncalibrated, 0.00861 calibrated) and 3 bits a lot (0.0212, 0.0171) |

### Adding a model

Each phase ends at a gate; start the next only when it passes. Muse-Glimmer is the worked example of a dense model.

| Phase | Work | Gate |
|---|---|---|
| 0. Map | Each operation of the architecture against the shared layers (`lin`, `attn`, `gdn`, `tq`, `drafter`, the MoE) and the hooks of `src/engine/model_api.h` it needs; the shared limits below against its shapes. Write the plan down. | Every new item says why no shared layer, extended, does it; no shared limit is exceeded unnoticed. |
| 1. References | From the original checkpoint, never the engine: `scripts/golden.py` (its branch) writes `tests/golden/tok_<model>.gold` and `chat_<model>.gold`; `scripts/ref.py tokens` then `record` record the bf16 reference into `build/ref/<model>`. Encode as the engine does: a tokenizer that adds its own BOS (`encode` of the tokenizer.json post-processor) must not in the goldens or the recording. | The goldens and the recording exist. |
| 2. Weights | The model's branch of `scripts/quantize.py` and `pack.py`, a new `MODEL_RED_ID` ("The `.red` format"), existing formats only. Build in `build/models/<model>` (Model files). `scripts/specs/<model>.json` and `calibrate.py` / `widths.py` entries come later. | `pack.py` writes the parts. |
| 3. Skeleton | `src/models/<code>/`: `model.h`, `model.mk` (`SRC`, `LAYER_KERNELS`, `LAYER_TESTS`, `RUN_OWN_TESTS`), `ops.c`, `run.c`, `chat.c`, `tok_model.h`; the code in `models.list` (read by the Makefile and `src/cli.mk`) and in `scripts/models.py`. | `make -j$(nproc) engine MODEL=<code>` builds and opens the files. |
| 4. Tokenizer and chat | – | `make check M=<code> T=tok_check` and `T=chat_check` pass on the goldens. |
| 5. Forward | Layer checks against the reference (a kernel the model alone has gets its own check against a double reference), then the whole forward; `ref.py pack` writes `ref.red`. | `bench --prompt "<prompt>" --temperature 0` answers sensibly; `score` near the bf16 reference (KL ~0.02-0.04 at 4 bits uncalibrated; a wrong forward is 10x that). |
| 6. Paths | The hooks for the prefix cache, chunking, batching and drafting; the engine does the rest. | The path, batch and drafting checks meet the contract. |
| 7. Serve | The four serve wrappers, in `RUN_OWN_TESTS` (Tests of `redline serve`). | `make check M=<code> T=serve` passes. |
| 8. Speed | Speed against the closest existing model: ceiling, one profile, the fusions and splits it shows; `scripts/perf.py rows` for `SPEC_MS`; the 1M-context bench if it claims it (`bench --ctx 1000000`, about 40 minutes). | Its numbers recorded. |
| 9. Quality | Calibrated models, then the Width search; the widths in `scripts/specs/<model>.json`. | `ref.expect` and `bench` of the shipped files against the uncalibrated ones. |
| 10. Docs | README.md (models table, "How good and how fast"), the model codes in Layout, the checkpoints table and quantise command in Reference, `redline.example.yml`. | The final gate. |

**Shared limits to check in phase 0** (each is a kernel's launch rule; a test may pin it, and raising it means updating that test, never loosening a numeric threshold):

- `op_rotq` (the lin prologue and the drafter's `fc`): K a multiple of 128 up to 33,792 (instances `rotq_<NBW>`).
- Decode attention (`attn_verify`): head size 128 or 256; workgroups a KV head up to `AV_MAXSEG` (32) via the model's `nseg` (8 KV heads: 8 workgroups, 64 in all; 2 KV heads: 32), each model's own segment length; the split changes no bit.
- Drafter (`layers/drafter.h`): block `DRF_BLOCK` 8 (anchor and 7 mask rows), 5 layers, ring `DRF_RING`; a checkpoint with another block size uses the first 7 drafts, with lower acceptance.
- `lin` / `tq`: K a multiple of 128, rows a multiple of 256, bits 3-6; a prefill chunk's int8 scratch is `rows x K` (split a very wide matrix, as Glimmer's gate and up).
- Vocabulary and embedding padded to a multiple of 256; an `.red` tensor name is unique across parts.

**Environment traps**

- `hf download <repo> --local-dir <dir>` dies on network errors and resumes when run again; a checkpoint is 30-65 GB: `df` first. Models, Hessians and libraries share one disk (`build/hess` alone can be 240 GB).
- The profiler is `/opt/rocm/bin/rocprofv3` (not on `PATH`) and writes sqlite (`-d <dir>` then `*_results.db`: tables `rocpd_kernel_dispatch` and `rocpd_info_kernel_symbol`); one decode step is the span between two head launches (`rx_<bits>_1`), summed by kernel name.
- A background command's "completed" notice (`... &`, `nohup`) means its launcher exited, not that the job finished: have the script `echo finished` at its end and poll for that. A foreground wait over 600 s is moved to the background.
- A model's code goes in `models.list` (the Makefile and `src/cli.mk` read it) and in `scripts/models.py` (layers, Hessian pass, tokenizer file, width-search units); the import fails if they disagree.

## Tests of `redline serve`

Each model has the same serve tests in `src/models/<model>/test/`, named `serve_{check,clients_check,sessions_check,concurrent_check}.c`. A test is a short wrapper: it describes the model (folder, context, what its template does differently) in a descriptor and calls the shared body in `src/engine/test/serve_<name>_test.h`.

- A check every model should pass goes in the shared body.
- A check only one model can pass goes in that model's wrapper (a hook).
- Wrappers link no engine and run `$REDLINE`. Write wrappers for a new model rather than a copy of a body.

Run them with `ROCR_VISIBLE_DEVICES=<n> MODELS_DIR=<dir> make check T=serve`.

## Development

- Keep code small: reuse, remove dead or duplicated code, add no unneeded abstractions, options or fallbacks.
- Comments explain "why" (constraint, invariant, rejected alternative), not "what". Delete comments a change makes false.
- GPU kernels are HIP. Keep the layering: model-specific code in `src/models/<model>/`, shared kernels in `src/layers/`, the engine in `src/engine/`. The engine is model-agnostic, and the models are engine-agnostic.
- Performance first: decode is memory-bound, so the bytes of weights and KV read per step decide the speed. Choose the format and kernel that read the fewest bytes at the quality `redline score` accepts; the R9700 runs 8-bit matrix math (fp8, int8) at about twice the 16-bit rate.
- One implementation for each kind of thing, in the shared place (`src/layers/`, or `src/engine/` for what is not a layer): one linear, one MoE, one attention and KV pool, one GDN, one speculative loop, one sampler. A model passes shapes and options to it; it does not copy it. A second implementation needs a measured reason, written in a comment.
- The API between the engine and a model is small, uniform and extensible. A model provides primitives (its forward over rows, its head, its recurrent-state hooks, its drafter hooks, its shapes and capabilities); the engine builds everything else on them, once: sessions, the prefix cache and checkpoints, chunking, sampling, the drafted loop, batching, scoring. A new model fills in the primitives and gets all of that; a behaviour that every model needs is written in the engine, never once per model. Keep a model's own code to what only that model has, and extend the shared primitive (or the contract in `src/engine/model_api.h`) rather than adding a model-only path around it. A change to the contract updates every model in the same change.
- Unify before you add: a new model or feature first uses the shared kernel or launcher, extending it with a template parameter or option if it lacks one. Model-specific code is for what only that model has (its layout, its template, its hooks). Do not copy a shared kernel into a model to avoid touching it. When a model-specific kernel does the same job as a shared one, move it into `src/layers/` and port the models to it in the same change, keeping their numerics checks green.
- One format for each kind of tensor (`.red` format in Reference below): TQ (3-6 bits, per tensor) for large matrices (dense, experts, head, embedding), int8 with a scale per 128 for small or sensitive ones (routers, shared experts, selector codebooks), BF16 only for norms, scalars and conv taps. Activations are BF16, KV and queries fp8. Do not add a format, dtype code or dtype branch (fp16, f32, nvfp4, mxfp8, dense bf16 weights); convert the checkpoint with `scripts/quantize.py` instead. Changing a tensor's bits is a quantisation decision: check it with `redline score` and `bench`.
- Constants that fix a kernel's shape (heads, widths, bits) are template parameters instantiated from `model.h`, not runtime arguments with a generic fallback. A launcher that cannot take an input rejects it; it never falls back to other numerics.
- Fusions (norm, silu, residual, quantise) are options of the shared kernels, not per-model copies.
- Tests: do not add a test for what a shared body already covers; one check per behaviour, and remove a test that duplicates another. Write no per-model strictness into a shared test body.
- A change that moves numerics keeps `redline score`, the serve tests and the numerics contract (Reference below, Numerics; `src/engine/test/contract.h`: logits across paths within a relative L2, same text up to a near-tie) passing, or says what moved and why.
- Git: conventional commits (`fix:`, `feat:`, `test:`, `docs:`, `refactor:`); the body says why and what was verified.
- The tree may hold others' changes: stage only your files (`git add <paths>`, not `git add -A`). Do not commit unless asked.

## Reference

Technical detail moved out of `README.md`, which is for users.

### Make a model from its checkpoint

`scripts/quantize.py` turns a model's original checkpoint into trellis (and 8-bit) tensors, and `scripts/pack.py` packs those into `.red` files. `pack.py` needs only Python's standard library; `quantize.py` needs PyTorch with Triton on the GPU (ROCm 10.2, Python 3.13) and a free GPU (`ROCR_VISIBLE_DEVICES=0`). The commands below write into `build/models`: `models/` is never written into (Model files).

```bash
python3 -m venv .venv
.venv/bin/pip install -r scripts/requirements.txt
```

`scripts/requirements.txt` lists every package (the torch wheel comes from AMD's index). Which script needs what: `quantize.py` torch, triton, safetensors; `ref.py pack` numpy (`tokens` also tokenizers); `ref.py record` torch, transformers and safetensors; `golden.py` tokenizers, transformers (`regex` for Qwen4). `ref.py record` builds the models from transformers' own classes (`qwen3_5`, `qwen4_exp`, `inkling2_loop`): transformers 5.27.1 has all three with the names it imports (checked by reading the wheel, not by a recording), and the checkpoints themselves were saved with 5.8.0.dev0 (Qwen3.8) to 5.26.0.dev0 (Qwen4).

The original checkpoints (and each model's DFlash2 drafter, a bf16 checkpoint whose config `pack.py` checks against what the engine implements):

| Model | Checkpoint | Drafter |
|---|---|---|
| `qwen3_8-27b` | `Qwen/Qwen3.8-27B` | `incoai/Qwen3.8-27B-DFlash2` |
| `qwen4-35b-a3b` | `Qwen/Qwen4-35B-A3B` | `incoai/Qwen4-35B-A3B-DFlash2` |
| `inkling-2-mini` | `thinkingmachines/Inkling-2-Mini` | `incoai/Inkling-2-Mini-DFlash2` |
| `muse-glimmer-1_5-30b` | `meta-models/Muse-Glimmer-1.5-30B` | `meta-models/Muse-Glimmer-1.5-30B-assistant` (its block_size is 16: the shared drafter drafts the first 7) |

`hf download <repo> --local-dir <dir>` fetches one.

```bash
# Qwen3.8-27B (widths from scripts/specs/qwen3_8-27b.json: lm_head and embedding in 4 bits; --spec or --bits override it)
ROCR_VISIBLE_DEVICES=0 .venv/bin/python scripts/quantize.py qwen3_8-27b <checkpoint> <tq dir> --drafter <drafter checkpoint>
python3 scripts/pack.py qwen3_8-27b <tq dir> build/models/qwen3_8-27b --drafter <tq dir>/drafter

# Qwen4-35B-A3B: experts (4 bits; 5 in the layers of a spec's "experts": {"L12": 5}), dense projections, lm_head and embedding (6 bits) without calibration; n-gram table, small matrices and drafter in 8 bits
ROCR_VISIBLE_DEVICES=0 .venv/bin/python scripts/quantize.py qwen4-35b-a3b <checkpoint> <q dir> --drafter <drafter checkpoint>
python3 scripts/pack.py qwen4-35b-a3b <q dir>/art build/models/qwen4-35b-a3b --experts <q dir>/experts --drafter <q dir>/drafter

# Muse-Glimmer-1.5-30B (dense, as Qwen3.8; the shipped files are calibrated with the widths of scripts/specs/muse-glimmer-1_5-30b.json: scripts/calibrate.py runs it in one command)
ROCR_VISIBLE_DEVICES=0 .venv/bin/python scripts/quantize.py muse-glimmer-1_5-30b <checkpoint> <tq dir> --drafter <drafter checkpoint>
python3 scripts/pack.py muse-glimmer-1_5-30b <tq dir> build/models/muse-glimmer-1_5-30b --drafter <tq dir>/drafter

# Inkling-2-Mini: the experts (the NVFP4 layers at the widths of scripts/specs/inkling-2-mini.json: 0-3 in 3 bits, 4-19 in 4; the MXFP8 layers in 6), the attention projections, embedding and unembedding (6 bits) without calibration; the router and small projections in 8 bits; the rest as stored
ROCR_VISIBLE_DEVICES=0 .venv/bin/python scripts/quantize.py inkling-2-mini <checkpoint> <q dir> --drafter <drafter checkpoint>
python3 scripts/pack.py inkling-2-mini <q dir>/art build/models/inkling-2-mini --experts <q dir>/experts --drafter <q dir>/drafter
```

The vision towers (Qwen3.8, Qwen4, Muse-Glimmer) are a part of their own, made from the checkpoint alone: `quantize.py <code> <checkpoint> <q dir> --vision-only` (a GPU), then `python3 scripts/pack.py <code> <folder> --vision-only <q dir>/vision` writes `<folder>/vision.red` beside its `core.red`. `calibrate.py` does not make it. The towers share `src/layers/vit.c` (matrices, rotation, fp8 attention); the Qwens' tower is one, `src/layers/vit_qwen.c`, but for the merger's output width. Muse-Glimmer's also rotates q and k before fp8 (`vit_shape.rot_qk`): a few very large columns otherwise carry their rounding error into every score.

To remake only a drafter (the target is unchanged, so `core.red` and `ref.red` stay valid): quantize it alone with `ROCR_VISIBLE_DEVICES=<n> .venv/bin/python scripts/quantize.py drafter <drafter checkpoint> <tq dir>`, hard-link the model's `core.red` (and `ngram.red`) into the new folder, then `python3 scripts/pack.py <code> <folder> --drafter-only <tq dir>` writes `<folder>/drafter.red` beside it. The same for Qwen4's n-gram table (about 21 GB; `core.red` linked in): `quantize.py qwen4-35b-a3b <checkpoint> <tq dir> --ngram-only`, then `python3 scripts/pack.py qwen4-35b-a3b <folder> --ngram-only <tq dir>/art` writes `<folder>/ngram.red`.

The scripts print their usage without arguments. `ref.py tokens`, `record` and `record-vision` refuse to replace a recording without `--overwrite`, and `pack` takes only a whole one. They make `core.red`, `drafter.red` and (Qwen4) `ngram.red`; the checkpoints are the published ones. `ref.red` is made by `scripts/ref.py` from a recording of the original bf16 model (below). Nothing is calibrated by default (no Hessians, no GPTQ): the models come out with a larger error than the shipped ones. Calibration (GPTQ) is for all four models: `scripts/gptq.py docs <tokenizer.json> tests/corpus/calib-v1 <dir>` makes the documents, `scripts/ref.py calibrate <model> <checkpoint> <dir> [--layers 0:8,head]` runs the original bf16 model over them, layer by layer as `ref.py record` does, with hooks (`gptq.Calibrator`) on the inputs of the matrices `quantize.py` codes, and writes their Hessians to `build/hess/<model>` (about 4.6 GB a layer for Qwen4's experts, so a layer range at a time; `quantize.py` reads a layer's file when it codes it), and `quantize.py <model> ... --hessians <dir> [--calibrate experts,dense,head]` codes by GPTQ with them. Every document in 8 is held out; each matrix prints its held-out output error for H = I and for GPTQ. `gptq.py check` (CPU) and `quantize.py check` (GPU) test the loop. The result is a Model files change like any other: the gate compares `ref.expect`. "Calibrated models" below is the whole procedure for each model.

`scripts/ref.py record-vision <checkpoint>` records Qwen4 (no other model) with images (the cases of `tests/corpus/vision-v1/cases.json`, each scored from its last image on) to `build/ref/qwen4-35b-a3b-vision`, in the layout of a text recording. `vision-v1` is frozen like the other corpus sets.

#### `ref.red`

`tests/corpus/` holds the 66 documents (`kl-v1/g<NN>-<1|2>-<prose|md|code>.txt`, 22 of each kind, written by Claude for this, no licence) and the two bench texts (`bench-prose-v1.txt`, `bench-code-v1.txt`, also written for this, so no model has trained on them). `calib-v1` (90 documents, `c<NN>-<code|md|prose>.txt`, 30 of each kind, about 190k tokens by size, written by Claude for calibration, no licence, disjoint from both) is what `scripts/gptq.py docs` cuts into the calibration documents; it must never be scored on. All three sets are frozen: a change is a new version (`kl-v2`, `-v2`) and a new baseline, never an edit. `ref.py pack` stores the bench texts in each `ref.red`. The reference is the original bf16 model's top-512 log-probabilities on those documents (recorded on a GPU, hours, by `ref.py record` from the original checkpoint with transformers: `pip install transformers`; the recording is not published). Given a recording, `ref.py` takes all 66 documents, scores the model folder with `build/redline` (`make engine` first) and writes `<model folder>/ref.red` with the numbers those weights measured:

```bash
.venv/bin/python scripts/ref.py record qwen4-35b-a3b <checkpoint>  # to build/ref/<model> (default): qwen3_8-27b, muse-glimmer-1_5-30b, inkling-2-mini, qwen4-35b-a3b
.venv/bin/python scripts/ref.py tokens <checkpoint>/tokenizer.json <ids dir>  # the ids to record on (Qwen4: <checkpoint>/tokenizer-compat/tokenizer.json)
ROCR_VISIBLE_DEVICES=0 .venv/bin/python scripts/ref.py pack build/models/qwen4-35b-a3b <reference dir>
```

### The `.red` format

Version 3, little endian; the engine reads no other version. A `.red` file is a header, a table and the tensor data; a model is one file or a folder of up to 8 of them (the parts). Each part is a complete file, mapped and checked on its own; a tensor is found by name across the parts, and a name in two parts is an error. Tensors are used in place from the mapped file.

| Block | Layout |
|---|---|
| Header, 64 bytes | magic `REDLINE\0`, `u32` version (3), `u32` tensor count, `u64` table offset (64), `u64` data offset, `u64` file size, `u32` mad0, `u32` mad1, `u16` L, `u16` T, `u16` rot_block, `u16` rot_seed, `u16` embed_group, `u16` model, 4 bytes of padding |
| Table, 144 bytes a tensor | `char name[88]` (zero padded), `u32` dtype, `u32` flags, `u64` shape[4], `u64` offset, `u64` bytes |
| Data | every tensor at an offset that is a multiple of 4096 |

- **dtype:** 0 U8, 1 BF16, 2 F32, 3 I32, 4 F8_E4M3, 5 I64. **flags:** bits 0-7 the number of dimensions; bit 8 a signed rotation (on a `.tq_words` tensor); bit 9 host only: the engine never uploads the tensor and reads it from the mapped file (the n-gram table, the reference). Host-only tensors are stored after every device tensor, so the upload reads one contiguous region.
- **model:** which model the file holds (1 Qwen3.8-27B, 2 Inkling-2-Mini, 3 Qwen4-35B-A3B, 4 Muse-Glimmer-1.5-30B). An engine built for another model refuses the file. The trellis constants of the header (mad0, mad1, L, T, rot_block, rot_seed, embed_group) are the quantiser's and equal in every part, except that a part without a trellis-coded embedding may have embed_group 0; a model with no trellis-coded weights has them 0.
- **Weights:** the text model's tensors, named as in the checkpoint without its `model.language_model.` (Inkling: `model.llm.`) prefix, the vision tower left out. Where the checkpoint's format is the engine's (bf16) a tensor is stored as it is; trellis-coded weights are `<name>.tq_words` (the code words) with `<name>.tq_scale`. Projections the engine reads as one matrix are concatenated along the row axis, so one launch reads one contiguous tensor. Anything the engine does not know is an error, not skipped.
- **Tokenizer** (in `core.red`): `tok.vocab` (token strings in id order, one a line), `tok.merges`, `tok.special` and `tok.added` (ids), and the Unicode data it needs as `i32` triples: `tok.cls` (code point range, class bits), and where the model normalises, `tok.ccc`, `tok.dec_idx` / `tok.dec_data` and `tok.comp`.
- **Parts:** `core.red` (everything else), `drafter.red` (the drafter's tensors, named `drafter.`), `ngram.red` (Qwen4's n-gram table), `vision.red` (Qwen3.8's, Qwen4's and Muse-Glimmer's vision tower, tensors named `vision.`; requests with images run it) and `ref.red`. A model without a drafter still runs, without drafts.
- **Vision tower** (Qwen3.8, Qwen4, Muse-Glimmer): the matrices `<name>.q8` / `.q8s` (int8, a scale per 128), norms and biases bf16, `vision.pos_embed.weight` bf16 and host only; zero-padded to K a multiple of 128 and rows a multiple of 256, each attention head from 72 to 128 wide (`quantize.py`, `V_SHAPES`). Each matrix is coded rotated (`vision.rot_sign`, F32 [128]: signs, then the orthonormal 128-point Hadamard of its input axis) and the engine rotates its inputs the same way; a `vision.red` without the signs is refused. Muse-Glimmer's `vision.pos_embed.weight` is its host-only position table.
- **Drafter selector codebooks** (Qwen3.8, Qwen4): `drafter.candidate_selector.<predecessor|successor>_codebook` as `<name>.q8` (`U8` codes) with `<name>.q8s` (`F32`, a scale per 128), half the bytes of the bf16 and the same drafts.
- **`meta.core_id`** (`u8[32]`, host only, in `core.red`): a SHA-256 over every other tensor of the core in table order, each as its table entry with a zero offset followed by its bytes. It names the build of the weights.
- **`ref.red`** (every tensor host only): `ref.tokens` (`i32`, the reference documents one after another), `ref.docs` (`i32` [docs, 2]: token count, first scored position), `ref.top_ids` (`u8` [rows, 512, 3]: token ids, three bytes each, little-endian) and `ref.top_logp` (`u8` [rows, 512, 2]: IEEE half-precision log-probabilities): the bf16 model's 512 best tokens and their log-probabilities at each scored row, `ref.rows` (`f32` [rows, 3]: negative log-likelihood of the next token, entropy, probability mass outside the 512), `ref.core` (`u8[32]`: the `meta.core_id` it was measured with, which the engine checks against the core's), `ref.expect` (`f32[4]`: the KL mean, top-1 fraction, PPL ratio and bits per weight those weights measured; a `ref.red` packed before bpw was recorded has 3 floats, and `score` shows `-` for the fourth) and `ref.meta` (`u8`: JSON provenance).

The engine checks the magic, the version, that the table sits right after the header, that every tensor lies inside the file, in the order of the table, on a 4096 boundary, with a known dtype, and that `ref.core` equals the core's `meta.core_id`. It does not check the contents of the weights.

### Bench

```bash
redline bench [--models DIR] [--ctx 2048,8192,32768] [--max-tokens 512] [--concurrent 1,4] [--runs 1] [--temperature TEMP] [--top-p TOPP] [--top-k TOPK] [--seed SEED] [--enable-thinking 0|1] [--kv-gpu-tokens N] [--spec-rows W] [--text FILE | --prompt "<text>"|-] [--json] NAME
```

`NAME` is the model, a folder of `--models` (default `./models`, else `models/` next to the executable), for example `redline bench --models ./models --ctx 512 qwen4-35b-a3b`.

Measures speed with nothing but the model. Speed follows content (expert routing, attention selection and drafting all depend on it), so the tables are timed on real text, and the same text for every build. A model folder whose `ref.red` carries the two fixed texts (a prose and a code text, written for this and the same for every model) gets one set of tables for each: the contexts are the text's own tokens, read once, and a session starts further into it than the one before. `--text FILE` uses a file of your own instead, as one text.

Without those texts (or with `--prompt "<text>"`, `--prompt -` reading stdin, over a built-in request) the model is asked the request and its answer, `--max-tokens` tokens, is kept: the request and answer, repeated to the context length, are the text. That text is copied by the drafts, so its drafted rows are a best case, and they follow the answer the build happens to give.

Decoding is sampled as `serve` samples it: `--temperature`, `--top-p` and `--top-k` default to what `serve` uses for a model without `request_defaults` (1.0, 0.95, 20; Muse-Glimmer's `top_k` 64, Inkling's `top_p` 1.0) and `--seed` to 1, so a drafted step is timed with the acceptance it gets in use. Greedy drafts accept more tokens: `--temperature 0` times that case. With a temperature above 0, `--top-k` must be 1 to 64 (the device draws the tokens).

It prints one table for each pair of a number of concurrent sessions (`--concurrent`, default 1; the model must batch its decode steps, up to its `MODEL_MAX_CONCURRENT`) and a context length (`--ctx`). Each table has three rows, in tok/s. With `--runs N` above 1 (default 1) a row gives the median over the runs and ± the distance from it to the farthest run, so the range covers every run:

- **prefill**: the prompt of the context length, one session's rate (sessions prefill one after the other);
- **decode**: 64 steps from that context, the tokens of all the sessions together per second (a batched step as `serve` with `max_concurrent: N` runs it); with more than one session a column gives it per session;
- **drafted decode**: the same with the model's drafts, over four windows (other starting points of a fixed text, since the drafts follow the passage) and, under it, the **drafted tokens per step** a session got. Every model's batched step carries drafts; a model whose batched step had none would show `n/a` for more than one session, as does a context longer than a fixed text (it would have to repeat the text).

The KV pool is the model's whole context, or `--kv-gpu-tokens`; the sessions need room in it, and the pool counts in the peak VRAM. `--json` gives the same numbers (and, in the repeated-answer mode, the answer as text under `answer`: chat template with `--enable-thinking` (default the model's), what `serve` says for the same request) as a list of results, each as min, median and max over the runs, with the name of the text in each. It also records what the numbers depend on: the redline `version`, the KV pool's size (`kv_gpu_tokens`), the sampling, and in the repeated-answer mode (where a template that prints the date gets 2026-01-01, not today's) `max_tokens` and `enable_thinking`. In the repeated-answer mode, drafted text equals the plain one up to a near-tie (see Numerics); `--json` reports where it departs (`departs_at`).

### Numerics

One contract for every model. The same token at the same position gives logits that agree across paths (one prefill or chunked, prefill and decode steps, a resumed conversation, verify chunks, drafted or plain decode, a request alone or batched with others) to a relative L2 of 0.04, with the same arg max except at a near-tie (a top-2 gap within twice that tolerance of the logits' rms). The text of two paths (drafted vs plain, resumed vs cold, several sessions vs one) is equal up to the first divergence, and a divergence is accepted only at a near-tie. A seeded draw is reproducible per path (the same request on the same path gives the same tokens), not across paths. Some paths are bit-stable, and the tests check it. In the shared attention kernels a row's result depends on its position and the cache alone, not on the other rows, the chunk, the batch or how the work is split: the decode kernel (`attn_verify`) cuts the keys into segments of a fixed length per model and layer type (Qwen3.8 1,024 keys, Qwen4 512, Inkling 1,024 for its global layers and 256 for its sliding ones, Glimmer 512 and 128) and merges them in order, so a decode step, a verify row and a row of a batch are the same bits; the prefill kernel decides its softmax rescale row by row, so a prefill in chunks, a resumed one and one in a piece are the same bits. Prefill against decode (different summation orders) is only within the contract. Qwen3.8's and Qwen4's tests, and Inkling's, check these. The shared test bodies in `src/engine/test/` (`contract.h`) state the contract; `redline score` measures the quality.

### Golden files

A `.gold` file holds expected values a C test reads, made by a reference implementation outside this repository (Triton / FLA kernels, the checkpoint's own tokenizer and chat template), never by the engine: a golden produced by the code it checks proves nothing. If a test fails against one, the engine or the test is wrong, not the file.

Container (little endian): the 8 bytes `GOLD1\0\0\0`, then one record per array: `u32` name_len, elem_size, ndim, zero; the name (zero padded to a multiple of 8); `u64` dims[ndim]; the data (padded to a multiple of 8). There is no dtype, only the element size; the reading test knows the type. A string array is bytes padded with NULs; variable-length items are `<name>` plus `<name>_off` (`i64`, n + 1 offsets). `test_gold_open` and `test_gold_get` in `src/engine/test/test.h` read it.

| Files | Read by | Made by |
|---|---|---|
| `gdn_chunk_*`, `gdn_conv_c*`, `gdn_decode`, `small_cumsum` | `src/layers/test/gdn_*_check.c` | Triton kernels of flash-linear-attention (not in this repository); `o` of `gdn_chunk_S*`: Triton chunk kernels with the state rounded to fp16 after every chunk |
| `attn_prefill`, `attn_verify` | `attn_{prefill,verify}_check.c` | the Triton attention kernels, with an independent reference for verify |
| `vis_muse-glimmer-1_5-30b` | `src/models/muse-glimmer-1_5-30b/test/vision_check.c` | `scripts/golden.py muse-glimmer-1_5-30b <checkpoint> --vision` (a GPU; `tests/corpus/vision-v1`): preprocessed pixels, prompt ids and the tower's output |
| `tok_<model>`, `chat_<model>` | `src/engine/test/{tok,chat}_check.c` | `scripts/golden.py` from the original checkpoint's tokenizer and chat template |
| `vis_qwen3_8-27b`, `vis_qwen4-35b-a3b` | `src/layers/test/vit_qwen_{check,run_check}.c` | `scripts/golden.py <model> <checkpoint> --vision` (a GPU; `tests/corpus/vision-v1`): image preprocessing, prompt ids, three position ids and the tower's output, from the checkpoint's and `transformers`' own code |

A kernel test also checks a double-precision C reference on random data and uses the golden only for what depends on the reference's rounding; its thresholds are in the test's header comment. The tokenizer and chat tests skip without the model folder.

Remake the per-model goldens with `python3 scripts/golden.py <model> <original checkpoint>` (`-o <dir>` writes elsewhere; needs `tokenizers`, `transformers`, `regex` for Qwen4). The text excerpts in `tok_<model>.gold` come from `tests/corpus/kl-v1`. A kernel golden is remade by running the same reference on the test's inputs, writing the arrays in the container with the names the test asks for, and running the test: if it needs a looser threshold, the reference changed, which is a finding to explain, not to absorb.

### Score

```bash
redline score [--models DIR] NAME
```

Measures quality against the model's own reference: a `ref.red` part in the model's folder holds a fixed text (the 66 `kl-v1` documents, 22 each of code, Markdown and prose, 210,000-250,000 tokens by the model's tokenizer), the original bf16 model's 512 most likely tokens and their log-probabilities at every position, and the numbers these weights measured on it when they were packed. `score` runs the text through the model and prints, against those expected numbers:

- KL mean: how far the model's next-token distribution is from the bf16 model's, averaged over the positions;
- top-1: how often both pick the same most likely token;
- PPL ratio: the model's perplexity on the text over the bf16 model's;
- bpw: the bits per weight of the target, the bytes of every uploaded tensor (scales included; not the tokenizer, `meta.*`, host-only tensors, the drafter or the vision tower) over the number of weights they hold (a `.tq_words` tensor holds 256 weights for each index of its dimensions but the last). `ref.py pack` records it in `ref.expect` (the engine's own count, from `score -`), and `score` checks it with the other three.

A build that changes the numerics moves them, and `score` then exits 1; one that matches the expected numbers to the printed digits computes what the published weights were measured with. `ref.red` names the build of the weights it was measured with, and the engine refuses it beside another.

`redline score NAME <tokens.i32> <ids.i32> <out-prefix> [from]` scores any token sequence instead: it writes, for every position from `from`, the model's log-probabilities of a reference's top tokens (`<prefix>.xlookup`) and its own row statistics (`<prefix>.xrows`), the input of a KL comparison against that reference. `redline score NAME -` reads one such line per document on stdin, with one load of the weights.

### Sessions, batching and the KV pool in `serve`

`max_concurrent: N` (`redline.yml`) keeps N conversations resident; a request resumes the conversation it continues, reusing its prompt's cached tokens (`usage.prompt_tokens_details.cached_tokens`). Every model runs up to `max_concurrent` requests at once (at most 16 in one step): the decode steps of the requests in progress are one forward pass, so the weights are read once for all of them. Each request's drafts ride in the step: a batched step verifies several rows a request, and the drafter blocks of all the requests run in one launch; a request still decodes faster alone than in a crowd, though the crowd's total is higher. A request gets the tokens it would get alone, up to a near-tie (see Numerics). `kv.ram_tokens` (every model) keeps conversations that lose their session, or their pages when the KV pool runs out, in pinned host RAM instead of dropping them, and brings one back when its next turn arrives (a copy of a few GB takes a fraction of a second, against re-reading a long history: tens of seconds). `engine/tier.c` does it once for all models: a conversation moves as one image of its whole session (the KV in use, the recurrent or convolution states, the checkpoints and the drafter's rows; the bytes are each model's `image_out` / `image_in`), and the tier holds up to 64. Its budget is `ram_tokens` times the KV bytes of a token, so the state beside the KV counts against it (on Qwen3.8 a few hundred MB a conversation). Inkling's 8 global attention applications page their KV through the shared pool like the other models (`kv.gpu_tokens` is one pool for all the sessions, 16 KiB a token; a session may hold all of it, and a session that needs a page when the pool is empty takes it from the least recently used idle one); its 40 sliding applications keep a flat ring per session, as do the convolution states, snapshots and the drafter's rings, about 0.5 GB a session whatever the context, so a larger `max_concurrent` takes that much more of a 32 GB card.
