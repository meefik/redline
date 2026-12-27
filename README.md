# Redline

Redline runs large language models on your own computer, on a single **AMD Radeon AI PRO R9700** graphics card (32 GB). It is one Linux program with no Python needed to run it. It can start a local server that speaks the same API as OpenAI's, so chat apps and tools that work with OpenAI can use your own model instead.

It is built for this one card, and it fits models of about 30 billion parameters on it by storing their weights in a compact 3.5-6 bit form, with a small, measured loss of quality.

## Supported models

| Model | Context (how much text it can keep in mind) | Notes |
|---|---|---|
| [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) | 262,144 tokens | takes pictures; optional speed-up from "drafting" (see below) |
| [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | 1,048,576 tokens | optional speed-up from its own drafter |
| [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) | 1,048,576 tokens | takes pictures; fastest of the four; optional drafting |
| [Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) | 1,048,576 tokens | takes pictures; dense; the whole 1M context fits on the card (about 25 GB used, 27 GB with `vision.red`); optional drafting |

A token is roughly three quarters of an English word. One `redline` program runs all of them and picks the right engine from the model's files.

## What you get

- **A single program.** No Python, no extra services at run time.
- **Made for the R9700.** The GPU code is written for this card (RDNA4, `gfx1201`) rather than ported from a generic backend.
- **An OpenAI-compatible server.** Chat with streaming and tool calls, a model list, and optional API key protection.
- **Several models, one at a time.** A model loads when first asked for and unloads after it has been idle for a while, so you can keep many models in a folder and switch between them without restarting the server.
- **Fast.** Models read their weights once per step, and Redline can serve up to 16 conversations in one go.
- **Drafting (speculative decoding).** A small helper guesses the next few words and the main model checks them all at once. The answer is the same as without it (apart from rare cases where the model's top two choices are almost tied), and it is often much faster.
- **Very long context.** Up to 1 million on a 32GB card.
- **Conversations resume quickly.** Redline remembers the start of a conversation, so a follow-up message does not re-read the whole history. Conversations that have to leave GPU memory can wait in system RAM (set `kv.ram_tokens`, see Settings).
- **Quality and speed checks you can run yourself.** `redline score` and `redline bench` (below).

## How good and how fast

Measured on one R9700 limited to 300 W, with a 16,000-token context and one conversation at a time (except the last row). Speed is in tokens per second (higher is better) and is given for prose text / code text.

| | Qwen3.8-27B | Inkling-2-Mini | Qwen4-35B-A3B | Muse-Glimmer-1.5-30B |
|---|---|---|---|---|
| Closeness to the original model (KL, lower is better) | 0.0176 | 0.0105 | 0.0310 | 0.0202 |
| Picks the same next word as the original | 95.2 % | 96.7 % | 94.0 % | 95.4 % |
| Perplexity against the original's (1.000 is equal) | 1.0065 | 1.0016 | 1.0012 | 1.0115 |
| Bits per weight | 3.61 | 4.31 | 4.23 | 3.82 |
| Reading your prompt (prefill) | 3,409 / 3,403 | 5,995 / 5,980 | 11,581 / 11,403 | 3,438 / 3,437 |
| Writing the answer (decode) | 43.9 / 43.9 | 59.9 / 60.0 | 149.2 / 149.3 | 41.0 / 41.0 |
| Writing the answer, with drafting | 59.0 / 156.0 | 69.1 / 109.1 | 144.3 / 308.7 | 51.2 / 115.1 |
| Writing the answer, with drafting, 8 conversations at once (all together) | 244.0 / 288.6 | 178.7 / 188.0 | 516.4 / 607.0 | 208.3 / 255.5 |

"Closeness" compares Redline's compact model with the full-precision original on the same text. Drafting is slower than plain decoding on some prose, because the guesses are wrong more often there; on code and other predictable text it can be several times faster. The last row adds up the speed of 8 conversations running at the same time, so each one gets about an eighth of it. Inkling needs `kv.gpu_tokens` below its default for that many.

## What you need

- A Linux computer with an **AMD Radeon AI PRO R9700**, with glibc 2.38 or newer (Debian 13, Ubuntu 24.04 or later).
- AMD's driver and ROCm, installed with AMD's installer (see the [ROCm install guide](https://rocm.docs.amd.com/en/latest/install/rocm.html)):

  ```bash
  amdgpu-install --usecase=graphics,hiplibsdk,rocm --gfxversion=gfx1201
  ```

- The JPEG and PNG libraries. On Debian: `sudo apt install libjpeg62-turbo libpng16-16t64`; on Ubuntu: `sudo apt install libjpeg62 libpng16-16t64`.
- Disk space for the model you run (15-41 GB) and enough RAM to read it in.

## Install

Download the program from the [latest release](https://github.com/meefik/redline/releases/latest) into a folder of its own:

```bash
curl -LO https://github.com/meefik/redline/releases/latest/download/redline
chmod +x redline
```

It is a single file. Run the commands below from that folder.

### Build from source

Instead of downloading, you can build it from the source code. This also needs a compiler, `make` and the development files of the two libraries (on Debian or Ubuntu: `sudo apt install g++ make libjpeg-dev libpng-dev`). If ROCm lives somewhere other than `/opt/rocm`, build with `ROCM=<folder>`.

```bash
git clone https://github.com/meefik/redline.git
cd redline
make -j$(nproc) engine
```

This makes `build/redline`: use it wherever the commands below say `./redline`. The build takes a few minutes and gives the same program every time.

For development, one model's engine builds faster alone: `make -j$(nproc) engine MODEL=qwen4-35b-a3b` makes `build/engine-qwen4-35b-a3b/redline`, which runs `score` and `bench` but not `serve`.

To check that everything works on your machine (about 2 minutes without models, about 10 with them, and the GPU must be free):

```bash
make -j$(nproc) check
```

## Get a model

A model is a folder of `.red` files, for example `models/qwen4-35b-a3b/`. Put the model folders you want inside one parent folder (by default `./models`). A `.red` file made for one model is refused by the others.

The models are on Hugging Face, already made for Redline. Each page says what was changed from the original model and under which terms you may use it.

| Model | Download from | Folder | Size |
|---|---|---|---|
| Qwen3.8-27B | [meefik/Qwen3.8-27B-redline](https://huggingface.co/meefik/Qwen3.8-27B-redline) | `qwen3_8-27b` | 14.4 GB |
| Inkling-2-Mini | [meefik/Inkling-2-Mini-redline](https://huggingface.co/meefik/Inkling-2-Mini-redline) | `inkling-2-mini` | 15.0 GB |
| Qwen4-35B-A3B | [meefik/Qwen4-35B-A3B-redline](https://huggingface.co/meefik/Qwen4-35B-A3B-redline) | `qwen4-35b-a3b` | 41.1 GB |
| Muse-Glimmer-1.5-30B | [meefik/Muse-Glimmer-1.5-30B-redline](https://huggingface.co/meefik/Muse-Glimmer-1.5-30B-redline) | `muse-glimmer-1_5-30b` | 17.4 GB |

Get Hugging Face's download tool, `hf`, once (it needs Python, only for downloading; on Debian or Ubuntu first `sudo apt install python3-venv`):

```bash
python3 -m venv .venv
.venv/bin/pip install huggingface_hub
```

Then download the models you want, from the folder you run `redline` in:

```bash
.venv/bin/hf download meefik/Qwen3.8-27B-redline --local-dir models/qwen3_8-27b
.venv/bin/hf download meefik/Inkling-2-Mini-redline --local-dir models/inkling-2-mini
.venv/bin/hf download meefik/Qwen4-35B-A3B-redline --local-dir models/qwen4-35b-a3b
.venv/bin/hf download meefik/Muse-Glimmer-1.5-30B-redline --local-dir models/muse-glimmer-1_5-30b
```

If a download is interrupted, run the same command again and it carries on.

Two of the files are optional for every model. `drafter.red` holds the small helper model that drafting uses: without it the model gives its answers without that speed-up. To take pictures, a model's folder also needs a `vision.red` file (Qwen3.8, Qwen4 and Muse-Glimmer; see Images under Good to know). Without it the model runs on text only.

## Run

Start the server:

```bash
./redline serve
```

Then talk to it like any OpenAI-style server:

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "Hello!"}]}'
```

The first request loads the model, which takes a little while. For a chat app, set its API base URL to `http://127.0.0.1:8000/v1`.

For one quick answer without a server:

```bash
./redline bench --prompt "Say hello" --temperature 0 --max-tokens 60 --ctx 256 --json qwen4-35b-a3b
```

For every option: `./redline help`.

**Using a specific GPU.** If your machine has more than one GPU, pick a free one with `ROCR_VISIBLE_DEVICES=<number>` in front of the command, for example `ROCR_VISIBLE_DEVICES=0 ./redline serve`. `amd-smi list` shows the numbers and `amd-smi process` shows which are busy. Only one Redline job should use a GPU at a time.

## Settings

`redline serve` takes its settings from one file, `redline.yml`: `--config FILE` names it, else `./redline.yml`, else `redline.yml` next to `redline`. Without one, the server listens on `127.0.0.1:8000` and serves every model folder in `./models` with the defaults.

```yaml
# redline.yml
version: 1
server:
  listen: 127.0.0.1:8000      # 0.0.0.0:8000 lets other computers connect
  api_key: ${REDLINE_API_KEY} # require this bearer token on every request except /health (default: none)
  models_dir: models          # the folder of model folders, relative to this file (default ./models)
  keep_alive: 10m             # unload an idle model after this: 30s, 10m, 1h; 0 right away; -1 never
  max_concurrent: 1           # conversations kept ready at once, 1-16; more use more GPU memory
```

If anything is wrong, `serve` stops before it starts listening and says what and where.

### Models

Without a `models` list in `redline.yml`, every folder inside the models folder that holds `.red` files is a model, named after the folder, with its own defaults. A `models` list names the models instead, each with its settings; the first one is used by a request that names no model while none is loaded:

```yaml
# redline.yml
version: 1
server:
  max_concurrent: 2
models:
  qwen4:
    path: qwen4-35b-a3b       # the folder, in the models folder (default: the name)
    aliases: [qwen4-35b]      # more names a request may use
    keep_alive: -1            # this model's own keep_alive and max_concurrent
    max_concurrent: 4
    gpu: 0                    # which GPU runs it (default 0); see below
    draft: true               # false turns drafting off and saves the drafter's memory
    images:
      max_pixels: 4194304     # a larger picture is scaled down to this many pixels (65536-16777216)
    kv:
      gpu_tokens: 256k        # how much conversation memory to keep on the GPU
      ram_tokens: 0           # system RAM for conversations pushed off the GPU (in tokens)
    request_defaults:         # used when a request does not say otherwise
      temperature: 1.0
      top_p: 0.95
      top_k: 20
      # max_tokens: 1000
      enable_thinking: true
      reasoning_effort: high
      preserve_thinking: true
  qwen4-fast:                 # the same weights with other defaults (switching between them reloads the model)
    path: qwen4-35b-a3b
    request_defaults: {enable_thinking: false}
```

[`redline.example.yml`](redline.example.yml) lists every key with its default. Numbers take `k` (x1,024) and `M` (x1,048,576). `${NAME}` inserts an environment variable (it must be set; `$$` gives a literal `$`). Unknown keys and bad values are reported and stop the server, never ignored. `redline bench` and `redline score` do not read the file: they take a model folder's name and their own arguments.

### Endpoints

| Address | What it does |
|---|---|
| `POST /v1/chat/completions` | Chat, with streaming and tools. `model` is a model's name or alias; leave it out to use a loaded model (the one on the lowest GPU), or the first one (the first in `redline.yml`'s list, else the first folder alphabetically). An unknown name gives 404. |
| `GET /v1/models` | Lists the models and which are loaded. |
| `POST /v1/models/<model>/load` | Loads a model ahead of time. Replies when it is ready. |
| `POST /v1/models/<model>/unload` | Unloads a model when its running requests finish. |
| `GET /health` | Answers if the server is alive. Never needs the API key. |

### Good to know

- **One model in memory on a GPU at a time.** Asking for another model on the same GPU unloads the current one after its requests finish. Models with different `gpu` numbers are loaded together and served independently; a request for one never unloads another. `gpu` counts the GPUs the server sees, so with `ROCR_VISIBLE_DEVICES=1,3` set on the server, `gpu: 1` is GPU 3. One model never spans GPUs. If a model fails to load, waiting requests get a 500 error and the reason is in the server's log.
- **Waiting line.** A model works on up to 16 requests; up to 64 more wait. After that you get 503 with a `Retry-After` header.
- **Thinking.** `reasoning_effort` sets how much a model thinks before answering. Qwen4 accepts `xhigh`, `high` (default), `low` and `off`; Qwen3.8 accepts `xhigh`, `medium` (default) and `low`; Inkling accepts `none`, `minimal`, `low`, `medium`, `high` (default), `xhigh` and `max`; Muse-Glimmer accepts `low`, `medium`, `high` and `xhigh` (default). Asking for `low`, `medium`, `high`, `xhigh` or `max` on a model that does not have it gets 400. `off`, or any other value the model does not accept, runs with thinking off (Muse-Glimmer: at its lowest level, `low`).
- **Sampling.** Settings you do not send come from the model's `request_defaults` in `redline.yml`, then from the model's own defaults. A request with a `seed` gives the same answer each time.
- **Context limit.** A request can use as many tokens as the model's context or `kv.gpu_tokens` allows, whichever is smaller. A longer prompt gets 400 `context_length_exceeded`. By default `kv.gpu_tokens` is the whole context, except on Qwen4 (half of it). Inkling's takes about 17 GB, so it keeps at most 2 conversations on a 32 GB card: lower `kv.gpu_tokens` to set `max_concurrent` higher. When the conversations in progress fill the memory, one of them ends with `finish_reason` `length` (or a new one gets 400) and the others go on.
- **Not supported (400 error):** asking for more than one answer per request (`n` above 1), token probabilities (`logprobs`), presence, frequency or repetition penalties, `min_p`, `logit_bias`, structured output (`response_format` other than plain text, or guided decoding), the old `functions` fields, forcing a particular tool (`tool_choice` other than `auto` or `none`), video, audio, and images on models without them (below).
- **Images.** Qwen3.8, Qwen4 and Muse-Glimmer take them when the model's folder has a `vision.red` file: an `image_url` part in a message, holding a `data:` URL of a PNG or JPEG. The server does not fetch web addresses. At most 64 pictures a request; one larger than `images.max_pixels` is scaled down first. A picture takes one token for every 32 x 32 pixels on Qwen3.8 and Qwen4, and every 28 x 28 pixels on Muse-Glimmer, which also scales any picture down to 4,096 tokens (about 3.2 megapixels). `vision.red` stays in GPU memory with the model: about 0.6 GB on Qwen3.8 and Qwen4, 2.1 GB on Muse-Glimmer. Larger pictures use more memory while they are read: a 2048 x 2048 picture takes up to about 0.5 GB more, which still leaves room for the whole context's conversation memory with one conversation. On Qwen4, if you raise the limit, lower `kv.gpu_tokens`: with 1M tokens, a 4096 x 4096 picture does not fit. A picture there is no memory for gets 400 with the reason; other requests and cached conversations are not affected.
- **Closing the connection** while a long prompt is being read stops the work; what was already read stays cached.

## Check quality: `redline score`

```bash
./redline score --models models <model name>
```

Compares the model with the original full-precision version on a fixed set of texts and prints four numbers: how far its predictions are from the original's (KL, lower is better), how often it picks the same most likely next word (top-1), a perplexity ratio (1.0 is identical), and the bits per weight. It exits with an error if the numbers are not the ones the model was published with, so it also tells you that your build and your model files agree.

## Check speed: `redline bench`

```bash
./redline bench --models models --ctx 2048,8192 --runs 3 <model name>
```

Measures how fast the model reads a prompt (prefill) and writes an answer (decode), with and without drafting, on real text, for the context sizes you choose. `--concurrent 1,4` tries several conversations at once, `--runs 3` repeats the test and shows the spread, and `--json` prints machine-readable results. `--text FILE` or `--prompt "<text>"` measures on your own text. Speed depends on the content, so compare numbers only from the same text, GPU and options.

## For developers

How to build and test changes, how the code is laid out, how to make model files from an original checkpoint, the `.red` file format and the exact numerics rules are in [AGENTS.md](AGENTS.md).

## Licence

Apache-2.0 ([LICENSE](LICENSE)); code and constants derived from other projects are listed in [NOTICE](NOTICE).
