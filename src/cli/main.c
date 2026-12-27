#define _GNU_SOURCE
// redline: the command line (README.md). One executable for every model: it carries each model's engine (engines.h) and runs the one the weights
// file's header names.
//   redline serve [--config FILE]   the supervisor (super.c) for the models of redline.yml, else the folders of models/
//   redline score|bench [--models DIR] NAME ...   the engine of the model DIR/NAME, with the rest of the command line (src/engine/main.c)
//   redline help (-h, --help)   the release number (../VERSION, compiled in by cli.mk) and the usage, on stdout
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "config.h"
#include "engines.h"
#include "super.h"

extern char **environ;

static const char USAGE[] =
    "redline " REDLINE_VERSION "\n"
    "\n"
    "usage: redline <command> [arguments]\n"
    "\n"
    "command  argument                       description\n"
    "serve    --config FILE                  settings file: models, listen address, API key, ... (README.md, redline.example.yml;\n"
    "                                        default ./redline.yml, else redline.yml next to redline, else every folder of ./models with the defaults)\n"
    "score    NAME                           KL, top-1, PPL ratio and bpw on the model's ref.red, against its expected numbers\n"
    "         NAME TOKENS IDS PREFIX [FROM]  score your own token sequence (.i32 files); writes PREFIX.xlookup and PREFIX.xrows\n"
    "         NAME -                         read one \"TOKENS IDS PREFIX FROM\" line per document from stdin\n"
    "         --models DIR                   folder of model folders (default ./models, else models/ next to redline)\n"
    "bench    NAME                           the model: its folder in --models (anywhere among the options)\n"
    "         --models DIR                   folder of model folders, as for score\n"
    "         --ctx N,N,...                  prompt lengths, up to 8, each at least 256 (default 16384)\n"
    "         --concurrent N,N,...           sessions at once, up to 8 counts (default 1)\n"
    "         --runs N                       runs per case, 1-16; with more, the median ± the farthest run (default 1)\n"
    "         --max-tokens N                 tokens to generate, 16-8192 (default 512)\n"
    "         --temperature TEMP             temperature, 0-2; 0 is greedy (default the model's)\n"
    "         --top-p TOPP                   top_p (default the model's)\n"
    "         --top-k TOPK                   top_k, 1-64 unless the temperature is 0 (default the model's)\n"
    "         --enable-thinking 0|1          thinking in the request (default the model's)\n"
    "         --kv-gpu-tokens N              KV pool in tokens, 1024-100000000 (default the model's context; Qwen4 512k)\n"
    "         --seed SEED                    random seed (default 1)\n"
    "         --spec-rows W                  verify W rows in every drafted step, 1-16 (default the model's own choice; for calibrating its row costs)\n"
    "         --text FILE                    time on this text instead of the two in the model's ref.red\n"
    "         --prompt TEXT                  the request to run; - reads it from stdin (default a built-in one)\n"
    "         --json                         JSON output (with --prompt, the answer text too)\n"
    "help     (none)                         this text (also -h, --help)\n"
    "\n"
    "environment:\n"
    "  LD_LIBRARY_PATH         where libamdhip64.so is looked for, then /opt/rocm/lib\n";

// the directory of the running executable + "/" + name
static void beside_exe(const char *name, char *out, size_t n) {
  char exe[4096];
  const ssize_t k = readlink("/proc/self/exe", exe, sizeof exe - 1);
  exe[k > 0 ? k : 0] = 0;
  char *slash = strrchr(exe, '/');
  if (slash) *slash = 0;
  snprintf(out, n, "%s/%s", exe, name);
}

// the value of the flag at argv[*i]: the next argument, or the text after "--flag=" (any text, so "-1" works); NULL after the message when missing
static const char *flag_value(int argc, char **argv, int *i, const char *flag) {
  const size_t n = strlen(flag);
  if (argv[*i][n] == '=') return argv[*i] + n + 1;
  if (*i + 1 >= argc) { fprintf(stderr, "%s needs a value\n", flag); return NULL; }
  return argv[++*i];
}

static int is_flag(const char *arg, const char *flag) {
  const size_t n = strlen(flag);
  return !strncmp(arg, flag, n) && (!arg[n] || arg[n] == '=');
}

// the folder of model folders: `arg`, else ./models, else models/ next to the executable (`beside` holds that one)
static const char *models_dir(const char *arg, char *beside, size_t n) {
  if (arg) return arg;
  if (!access("models", F_OK)) return "models";
  beside_exe("models", beside, n);
  return beside;
}

// The settings file of serve: the argument, else ./redline.yml, else redline.yml next to the executable, if it exists; NULL for none (an argument naming a
// missing file is returned for cfg_read to refuse)
static const char *config_file(const char *arg, char *beside, size_t n) {
  if (arg) return arg;
  if (!access("redline.yml", F_OK)) return "redline.yml";
  beside_exe("redline.yml", beside, n);
  return access(beside, F_OK) ? NULL : beside;
}

// score / bench: `redline score|bench [--models DIR] NAME ...`. The folder DIR/NAME is passed to the engine that the weights' header names as --model (the
// engine runs from a memfd, where "next to the executable" means nothing, so it is given the path). For score the name is the first argument and what follows
// (TOKENS IDS PREFIX [FROM], or -) is the engine's; for bench the name is the one argument that is no option and no option's value.
static int cmd_engine(int argc, char **argv) {
  const int bench = !strcmp(argv[1], "bench");
  const char *dir = NULL, *name = NULL;
  char folder[8400], dirbuf[4200], err[512];
  char **args = calloc((size_t)argc * 2 + 16, sizeof *args);
  int n = 0;
  args[n++] = argv[0];
  args[n++] = argv[1];
  for (int i = 2; i < argc; i++) {
    if (is_flag(argv[i], "--models")) {
      if (!(dir = flag_value(argc, argv, &i, "--models"))) return 2;
    } else if (!strcmp(argv[i], "--model") || !strcmp(argv[i], "-m") || !strncmp(argv[i], "--model=", 8)) {
      fprintf(stderr, "redline %s: no --model option; name the model: redline %s [--models DIR] NAME\n", argv[1], argv[1]);
      return 2;
    } else if (argv[i][0] != '-' && !name) name = argv[i];
    else if (argv[i][0] != '-' && bench) {
      fprintf(stderr, "bench takes one model name, got \"%s\" and \"%s\"\n", name, argv[i]);
      return 2;
    } else if (bench && !strncmp(argv[i], "--", 2) && strchr(argv[i], '=')) {   // --flag=value: the engine's parser takes the flag and its value apart
      const char *eq = strchr(argv[i], '=');
      args[n++] = strndup(argv[i], (size_t)(eq - argv[i]));
      args[n++] = (char *)eq + 1;
    } else {
      args[n++] = argv[i];
      if (bench && strcmp(argv[i], "--json") && i + 1 < argc) args[n++] = argv[++i];   // a bench option takes a value, which may look like a name
    }
  }
  if (!name) { fprintf(stderr, "redline %s needs the model's name: redline %s [--models DIR] NAME\n", argv[1], argv[1]); return 2; }
  const char *models = models_dir(dir, dirbuf, sizeof dirbuf);
  struct stat st;
  snprintf(folder, sizeof folder, "%s/%s", models, name);
  if (strchr(name, '/') || stat(folder, &st) || !S_ISDIR(st.st_mode)) { fprintf(stderr, "no model '%s' in %s\n", name, models); return 2; }
  args[n++] = "--model";
  args[n++] = folder;
  const int e = engine_of(folder, err, sizeof err);
  const int fd = e < 0 ? -1 : engine_fd(e, err, sizeof err);
  if (fd < 0) { fprintf(stderr, "%s\n", err); return 1; }
  fexecve(fd, args, environ);
  perror("redline: cannot start the engine");
  return 1;
}

// serve: `redline serve [--config FILE]`; every other setting is the file's (a duplicate in flags or variables would be a second place to look)
static int cmd_serve(int argc, char **argv) {
  static cfg c;
  cfg_init(&c);
  const char *file = NULL;
  char beside[4200], filebuf[4200], err[1024];
  for (int i = 2; i < argc; i++) {
    if (is_flag(argv[i], "--config") && !file) {
      if (!(file = flag_value(argc, argv, &i, "--config"))) return 2;
    } else {
      fprintf(stderr, "redline serve: unknown argument '%s'\nusage: redline serve [--config FILE] (the settings are the file's: README.md, redline.example.yml)\n", argv[i]);
      return 2;
    }
  }
  file = config_file(file, filebuf, sizeof filebuf);
  if ((file && cfg_read(&c, file, err, sizeof err)) || cfg_models(&c, c.models_dir ? c.models_dir : models_dir(NULL, beside, sizeof beside), err, sizeof err)) {
    fprintf(stderr, "%s\n", err);
    return 2;
  }
  return super_run(&c);
}

int main(int argc, char **argv) {
  if (argc >= 2 && (!strcmp(argv[1], "score") || !strcmp(argv[1], "bench"))) return cmd_engine(argc, argv);
  if (argc >= 2 && !strcmp(argv[1], "serve")) return cmd_serve(argc, argv);
  // an asked-for help goes to stdout with status 0 (pipeable to less); a wrong command line gets the same text on stderr with status 2
  const int asked = argc == 2 && (!strcmp(argv[1], "help") || !strcmp(argv[1], "-h") || !strcmp(argv[1], "--help"));
  fputs(USAGE, asked ? stdout : stderr);
  return asked ? 0 : 2;
}
