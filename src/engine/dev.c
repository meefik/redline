#define _GNU_SOURCE
#include "dev.h"

#include <dlfcn.h>
#include <glob.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Embedded code objects (src/Makefile generates kernels.S): KERNELS expands to X(name) per file in src/layers/kernels and src/models/<model>/kernels.
#define X(n) extern const char co_##n[], co_##n##_end[];
KERNELS
#undef X
static const struct { const char *name; const char *b, *e; } CO[] = {
#define X(n) {#n, co_##n, co_##n##_end},
    KERNELS
#undef X
};

typedef int hipError_t;
typedef void *hipModule_t, *hipFunction_t, *hipStream_t;

#define HIP_SYMS(Y)                                                                                           \
  Y(int, hipInit, (unsigned)) Y(int, hipSetDevice, (int)) Y(int, hipMalloc, (void **, size_t))                \
  Y(int, hipFree, (void *)) Y(int, hipMemcpy, (void *, const void *, size_t, int))                            \
  Y(int, hipMemset, (void *, int, size_t)) Y(int, hipStreamCreate, (hipStream_t *))                           \
  Y(int, hipStreamSynchronize, (hipStream_t)) Y(int, hipModuleLoadData, (hipModule_t *, const void *))        \
  Y(int, hipModuleGetFunction, (hipFunction_t *, hipModule_t, const char *))                                  \
  Y(int, hipModuleLaunchKernel, (hipFunction_t, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,   \
                                 unsigned, hipStream_t, void **, void **))                                    \
  Y(const char *, hipGetErrorString, (int))                                                                   \
  Y(int, hipStreamBeginCapture, (hipStream_t, int)) Y(int, hipStreamEndCapture, (hipStream_t, void **))                \
  Y(int, hipGraphInstantiateWithFlags, (void **, void *, unsigned long long)) Y(int, hipGraphLaunch, (void *, hipStream_t)) \
  Y(int, hipGraphDestroy, (void *)) Y(int, hipGraphExecDestroy, (void *)) Y(int, hipHostMalloc, (void **, size_t, unsigned)) \
  Y(int, hipHostFree, (void *)) Y(int, hipMemGetInfo, (size_t *, size_t *)) Y(int, hipDeviceGetName, (char *, int, int)) Y(int, hipDeviceGetPCIBusId, (char *, int, int)) \
  Y(int, hipMemcpyAsync, (void *, const void *, size_t, int, hipStream_t))

static struct {
#define Y(r, n, a) r(*n) a;
  HIP_SYMS(Y)
#undef Y
} H;

static char errbuf[512];
static hipStream_t stream;
static hipModule_t mods[sizeof CO / sizeof CO[0]];

const char *dev_error(void) { return errbuf; }
static int hip_fail(const char *what, int rc) {
  snprintf(errbuf, sizeof errbuf, "%s: %s (%d)", what, rc ? H.hipGetErrorString(rc) : "?", rc);
  return rc ? rc : -1;
}

int dev_init(void) {
  // a runtime already loaded in this process is shared; otherwise the loader's path (LD_LIBRARY_PATH, ld.so.cache),
  // then /opt/rocm/lib, which ld.so does not search by itself
  void *lib = dlopen("libamdhip64.so.7", RTLD_NOW | RTLD_NOLOAD);
  if (!lib) lib = dlopen("libamdhip64.so", RTLD_NOW | RTLD_LOCAL);
  if (!lib) lib = dlopen("/opt/rocm/lib/libamdhip64.so", RTLD_NOW | RTLD_LOCAL);
  if (!lib) {
    snprintf(errbuf, sizeof errbuf, "cannot load libamdhip64.so (is ROCm's HIP runtime installed? add its lib directory to LD_LIBRARY_PATH): %s", dlerror());
    return -1;
  }
#define Y(r, n, a)                                                       \
  if (!(*(void **)&H.n = dlsym(lib, #n))) {                              \
    snprintf(errbuf, sizeof errbuf, "libamdhip64.so has no %s", #n);     \
    return -1;                                                           \
  }
  HIP_SYMS(Y)
#undef Y
  int rc;
  if ((rc = H.hipInit(0))) return hip_fail("hipInit", rc);
  if ((rc = H.hipSetDevice(0))) return hip_fail("hipSetDevice", rc);
  if ((rc = H.hipStreamCreate(&stream))) return hip_fail("hipStreamCreate", rc);
  return 0;
}

void *dev_alloc(size_t n) {
  void *p = NULL;
  int rc = H.hipMalloc(&p, n);
  if (rc) {
    snprintf(errbuf, sizeof errbuf, "out of device memory: need %zu bytes (%s)", n, H.hipGetErrorString(rc));
    return NULL;
  }
  return p;
}
void dev_free(void *p) { if (p) H.hipFree(p); }
int dev_mem_info(size_t *free, size_t *total) {
  int rc = H.hipMemGetInfo(free, total);
  return rc ? hip_fail("hipMemGetInfo", rc) : 0;
}
int dev_name(char *name, size_t n) {
  int rc = H.hipDeviceGetName(name, (int)n, 0);
  return rc ? hip_fail("hipDeviceGetName", rc) : 0;
}
double dev_power_cap_w(void) {
  char id[32], pat[96], buf[32];
  if (H.hipDeviceGetPCIBusId(id, sizeof id, 0)) return -1;
  for (char *c = id; *c; c++) if (*c >= 'A' && *c <= 'F') *c += 32;   // sysfs names the device in lower case
  snprintf(pat, sizeof pat, "/sys/bus/pci/devices/%s/hwmon/hwmon*/power1_cap", id);
  glob_t g;
  if (glob(pat, 0, NULL, &g)) return -1;
  FILE *f = fopen(g.gl_pathv[0], "r");
  globfree(&g);
  if (!f) return -1;
  const char *r = fgets(buf, sizeof buf, f);
  fclose(f);
  return r ? atof(buf) / 1e6 : -1;
}
int dev_upload(void *dst, const void *src, size_t n) {
  int rc = H.hipMemcpy(dst, src, n, 1);
  return rc ? hip_fail("hipMemcpy H2D", rc) : 0;
}
int dev_download(void *dst, const void *src, size_t n) {
  int rc = H.hipMemcpy(dst, src, n, 2);
  return rc ? hip_fail("hipMemcpy D2H", rc) : 0;
}
int dev_memset(void *dst, int byte, size_t n) {
  int rc = H.hipMemset(dst, byte, n);
  return rc ? hip_fail("hipMemset", rc) : 0;
}

struct dev_fn { hipFunction_t f; };
#define MAX_FN 256
static struct dev_fn fns[MAX_FN];
static const char *fn_key[MAX_FN][2];
static int nfn;

dev_fn *dev_kernel(const char *module, const char *fn) {
  for (int i = 0; i < nfn; i++)
    if (!strcmp(fn_key[i][0], module) && !strcmp(fn_key[i][1], fn)) return &fns[i];
  for (size_t m = 0; m < sizeof CO / sizeof CO[0]; m++) {
    if (strcmp(CO[m].name, module)) continue;
    int rc;
    if (!mods[m] && (rc = H.hipModuleLoadData(&mods[m], CO[m].b))) { hip_fail(module, rc); return NULL; }
    if (nfn == MAX_FN) { snprintf(errbuf, sizeof errbuf, "too many kernels"); return NULL; }
    if ((rc = H.hipModuleGetFunction(&fns[nfn].f, mods[m], fn))) { hip_fail(fn, rc); return NULL; }
    fn_key[nfn][0] = CO[m].name;
    fn_key[nfn][1] = strdup(fn);
    return &fns[nfn++];
  }
  snprintf(errbuf, sizeof errbuf, "no embedded kernel module %s", module);
  return NULL;
}

int dev_launch(dev_fn *k, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz, unsigned lds,
               const void *args, size_t nargs) {
  void *extra[] = {(void *)0x01, (void *)args, (void *)0x02, &nargs, (void *)0x03};
  int rc = H.hipModuleLaunchKernel(k->f, gx, gy, gz, bx, by, bz, lds, stream, NULL, extra);
  return rc ? hip_fail("hipModuleLaunchKernel", rc) : 0;
}

int dev_sync(void) {
  int rc = H.hipStreamSynchronize(stream);
  return rc ? hip_fail("device synchronize", rc) : 0;
}

// ---- launch recording: the launches of one step captured once, replayed with one call
struct dev_graph { void *exec; };
int dev_record_begin(void) {
  int rc = H.hipStreamBeginCapture(stream, 0);
  return rc ? hip_fail("hipStreamBeginCapture", rc) : 0;
}
dev_graph *dev_record_end(void) {
  void *g = NULL;
  int rc = H.hipStreamEndCapture(stream, &g);
  if (rc) { hip_fail("hipStreamEndCapture", rc); return NULL; }
  dev_graph *d = malloc(sizeof *d);
  rc = H.hipGraphInstantiateWithFlags(&d->exec, g, 0);
  H.hipGraphDestroy(g);
  if (rc) { hip_fail("hipGraphInstantiate", rc); free(d); return NULL; }
  return d;
}
int dev_replay(dev_graph *g) {
  int rc = H.hipGraphLaunch(g->exec, stream);
  return rc ? hip_fail("hipGraphLaunch", rc) : 0;
}
void dev_graph_free(dev_graph *g) {
  if (g) { H.hipGraphExecDestroy(g->exec); free(g); }
}
void *dev_host_alloc(size_t n) {
  void *p = NULL;
  return H.hipHostMalloc(&p, n, 0) ? NULL : p;
}
void dev_host_free(void *p) {
  if (p) H.hipHostFree(p);
}
int dev_copy(void *dst, const void *src, size_t n) {   // device to device, ordered with the launches on the stream
  int rc = H.hipMemcpyAsync(dst, src, n, 3, stream);
  return rc ? hip_fail("hipMemcpyAsync D2D", rc) : 0;
}
int dev_upload_async(void *dst, const void *src, size_t n) {
  int rc = H.hipMemcpyAsync(dst, src, n, 1, stream);
  return rc ? hip_fail("hipMemcpyAsync H2D", rc) : 0;
}
int dev_download_async(void *dst, const void *src, size_t n) {
  int rc = H.hipMemcpyAsync(dst, src, n, 2, stream);
  return rc ? hip_fail("hipMemcpyAsync D2H", rc) : 0;
}
