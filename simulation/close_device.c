/* Some OpenCL workloads exit without closing the device, and the coverage file is written on closing.
   This library is preloaded and closes the device at exit. It changes neither the RTL nor the workload. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdlib.h>

static void *device;
static int (*close_device)(void *);

static void at_exit(void) {
  if (device && close_device) {
    void *open = device;
    device = 0;
    close_device(open);
  }
}

int vx_dev_open(void **handle) {
  int (*open_device)(void **) = dlsym(RTLD_NEXT, "vx_dev_open");
  close_device = dlsym(RTLD_NEXT, "vx_dev_close");
  int result = open_device(handle);
  if (!result) {
    device = *handle;
    atexit(at_exit);
  }
  return result;
}

int vx_dev_close(void *handle) {
  if (!close_device)
    close_device = dlsym(RTLD_NEXT, "vx_dev_close");
  if (handle != device)
    return device ? close_device(handle) : 0;
  device = 0;
  return close_device(handle);
}
