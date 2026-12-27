// What `redline serve` offers and how: the server's settings and the models, from the optional redline.yml (format and keys: README.md, redline.example.yml).
// Read once at start; every error names the file and line, and nothing unknown is ignored.
#ifndef CONFIG_H
#define CONFIG_H
#include <stddef.h>

#define CFG_MODELS 32
#define CFG_ALIASES 8
#define CFG_GPUS 16   // a model's gpu is 0 to CFG_GPUS - 1

// A model's options that go to its worker as `--<flag> <value>` (the worker checks them again; engine/main.c cmd_worker)
enum { O_KV_GPU, O_KV_RAM, O_DRAFT, O_TEMP, O_TOP_P, O_TOP_K, O_MAX_TOKENS, O_THINK, O_EFFORT, O_PRESERVE, O_IMAGE_PIXELS, O_N };
extern const char *const cfg_flag[O_N];   // the worker's option names, without the dashes

typedef struct {
  char *name;
  char *alias[CFG_ALIASES];
  int naliases;
  char *path;           // the weights: the model's folder of .red parts, absolute
  int engine;           // the engine its header names (engines.h)
  char *opt[O_N];       // the worker's options, NULL when the model does not set them
  long keep_alive_ms;   // CFG_UNSET: the server's
  int max_sessions;     // 0: the server's
  int gpu;              // which GPU its worker uses (0-based, among those the server sees); models on one GPU take turns, models on different ones run together
} cfg_model;
#define CFG_UNSET (-2)

typedef struct {
  char host[64];
  int port;
  char *api_key;        // NULL: no authentication
  long keep_alive_ms;   // how long an idle model stays loaded; -1: until another model is asked for
  int max_sessions;
  char *models_dir;     // the file's server.models_dir (absolute), or NULL
  void *list;           // the file's `models` mapping until cfg_models resolves it (NULL: no list, every model folder is a model)
  char *file;           // the config file read, for its error messages
  cfg_model m[CFG_MODELS];
  int n;
} cfg;

// The defaults of the server's settings
void cfg_init(cfg *c);
// Reads the settings file `path` into c: the server's settings, c->models_dir, and the models list for cfg_models.
// Returns 0, or -1 with "path[:line]: message" in err.
int cfg_read(cfg *c, const char *path, char *err, size_t errn);
// The models in models_dir: the file's list in its order (a relative path is under models_dir), else each subfolder with .red files, named after it, in name order.
// The first is the one a request that names none gets while nothing is loaded. Returns 0, or -1 with "path[:line]: message" in err.
int cfg_models(cfg *c, const char *models_dir, char *err, size_t errn);
// The model a request's "model" names (a name or an alias), or -1
int cfg_find(const cfg *c, const char *name);

#endif
