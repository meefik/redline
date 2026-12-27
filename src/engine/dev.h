// Device layer: the only code that knows about HIP. libamdhip64.so is dlopen'ed (no link-time ROCm dependency); kernels are
// code objects embedded in the binary (src/Makefile) and launched with hipModuleLaunchKernel. A direct-KFD backend would
// replace dev.c and nothing else.
#ifndef DEV_H
#define DEV_H
#include <stddef.h>
#include <stdint.h>

typedef struct dev_fn dev_fn;   // a kernel handle

// All functions return 0 (or a valid pointer) on success; dev_error() then holds the last failure's message.
int dev_init(void);
const char *dev_error(void);
void *dev_alloc(size_t n);
void dev_free(void *p);
// The device's free and total memory, every process's allocations counted.
int dev_mem_info(size_t *free, size_t *total);
// The name of the device in use (the first visible one, as dev_init sets), e.g. "AMD Radeon AI PRO R9700".
int dev_name(char *name, size_t n);
// The power cap of the device in watts (the hwmon power1_cap of its PCI device), or -1 if sysfs does not give it.
double dev_power_cap_w(void);
int dev_upload(void *dst, const void *src, size_t n);
int dev_download(void *dst, const void *src, size_t n);
int dev_memset(void *dst, int byte, size_t n);
// Kernel `fn` of the embedded code object `module` (the file name in src/layers/kernels or src/models/<model>/kernels without .hip). Loaded on first use.
dev_fn *dev_kernel(const char *module, const char *fn);
// A launcher's kernel, looked up once into the static `f`; the launcher returns `rc` when it is missing.
#define DEV_KERNEL(f, module, fn, rc) \
  static dev_fn *f;                   \
  if (!f && !(f = dev_kernel(module, fn))) return rc
// Launches with the kernel arguments as one packed buffer (the by-value argument struct of the kernel).
int dev_launch(dev_fn *k, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz, unsigned lds,
               const void *args, size_t nargs);
int dev_sync(void);
// gfx1201 runs a launch of about 2^16 threads some 16 us slower than its neighbours, whatever the kernel does (even an empty one): 253-256 blocks of 256 threads, 127-128
// of 512, 64 of 1,024, 512 of 128 and 1,024 of 64 are slow; 252 or 257 blocks of 256, 506 of 128 and 60 of 1,024 are not. A launcher whose grid lands
// here pads it (an idle block) or reshapes it.
static inline int dev_slow_grid(long blocks, int threads) {
  const long t = blocks * threads;
  return t > 64512 && t <= 65536;
}
// Launch recording: the launches between dev_record_begin and dev_record_end are captured (not run) into a graph that dev_replay runs with
// one call. Kernels must have been launched once before (modules load lazily) and take everything that changes from device memory.
typedef struct dev_graph dev_graph;
int dev_record_begin(void);
dev_graph *dev_record_end(void);
int dev_replay(dev_graph *g);
void dev_graph_free(dev_graph *g);
// Pinned host memory and stream-ordered copies (the small per-step inputs and the logits).
void *dev_host_alloc(size_t n);
void dev_host_free(void *p);
// Device to device copy, ordered with the launches on the stream.
int dev_copy(void *dst, const void *src, size_t n);
int dev_upload_async(void *dst, const void *src, size_t n);
int dev_download_async(void *dst, const void *src, size_t n);
#endif
