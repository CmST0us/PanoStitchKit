#define _GNU_SOURCE
#include <sched.h>
#include <dlfcn.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/ioctl.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <poll.h>
#ifdef __linux__
#include <linux/dma-buf.h>
#include <linux/dma-heap.h>
#endif
#ifdef __APPLE__
#include <pthread.h>
#include <pthread/qos.h>
#endif
