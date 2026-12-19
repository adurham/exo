// residency_counter.m -- count the calls a process makes into Apple's private IOGPUMetalResidencySet (the class whose removeAllocation: aborts, see docs/iogpu-residency-set-abort.md).
//
// Why: the "residency pin" (EXO_DSV41_RESIDENCY_PIN=1) freezes ONE residency set holding only the weights, on the claim that after the freeze nothing ever reaches addAllocation: / removeAllocation:
// / commit. This library turns the claim into a measurement: it swizzles those methods, counts every call (split into calls made by the API's caller and calls Apple's own code makes from inside
// another counted method), and appends the totals to /tmp/residency_counter_<pid>.log. Diagnostic only: it forwards every call unchanged and never throws.
//
// Use:   DYLD_INSERT_LIBRARIES=/path/residency_counter.dylib <process>        (hardened binaries strip DYLD_*; the exo runner's python is ad-hoc signed and keeps it)
// Log:   one line whenever a counter changed (checked every 5 s) and at least every 60 s:
//        ts=<unix s> pid=<pid> cls=<class> add=<n> rm=<n> commit=<n> req=<n> end=<n> addN=<n> rmN=<n> rmAll=<n> int_add=<n> int_rm=<n> ... (int_* = made from inside another counted method)
// A process that never creates a residency set within 120 s of start (exo's master, helpers) writes a single "class_not_found" line and its thread exits.

#import <Foundation/Foundation.h>
#import <objc/message.h>
#import <objc/runtime.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>
#include <unistd.h>

enum { K_ADD, K_RM, K_COMMIT, K_REQ, K_END, K_ADDN, K_RMN, K_RMALL, K_N };
static const char* const kName[K_N] = {"add", "rm", "commit", "req", "end", "addN", "rmN", "rmAll"};
static const char* const kSel[K_N] = {"addAllocation:", "removeAllocation:", "commit", "requestResidency", "endResidency", "addAllocations:count:", "removeAllocations:count:", "removeAllAllocations"};

static _Atomic unsigned long long g_ext[K_N];  // called by the API's caller (MLX)
static _Atomic unsigned long long g_int[K_N];  // called from inside another counted method on the same thread (Apple's own add -> remove path)
static IMP g_orig[K_N];
static __thread int tl_depth;
static const char* g_cls = "";

static inline void bump(int k) {
  atomic_fetch_add_explicit(tl_depth > 0 ? &g_int[k] : &g_ext[k], 1, memory_order_relaxed);
}

#define W0(K)                                                       \
  static void w0_##K(id self, SEL _cmd) {                           \
    bump(K);                                                        \
    tl_depth++;                                                     \
    ((void (*)(id, SEL))g_orig[K])(self, _cmd);                     \
    tl_depth--;                                                     \
  }
#define W1(K)                                                       \
  static void w1_##K(id self, SEL _cmd, id a) {                     \
    bump(K);                                                        \
    tl_depth++;                                                     \
    ((void (*)(id, SEL, id))g_orig[K])(self, _cmd, a);              \
    tl_depth--;                                                     \
  }
#define W2(K)                                                                  \
  static void w2_##K(id self, SEL _cmd, const void* a, unsigned long n) {      \
    bump(K);                                                                   \
    tl_depth++;                                                                \
    ((void (*)(id, SEL, const void*, unsigned long))g_orig[K])(self, _cmd, a, n); \
    tl_depth--;                                                                \
  }
W1(K_ADD) W1(K_RM) W0(K_COMMIT) W0(K_REQ) W0(K_END) W2(K_ADDN) W2(K_RMN) W0(K_RMALL)

static void* const kWrap[K_N] = {w1_K_ADD, w1_K_RM, w0_K_COMMIT, w0_K_REQ, w0_K_END, w2_K_ADDN, w2_K_RMN, w0_K_RMALL};

static int install(Class cls) {
  int n = 0;
  for (int k = 0; k < K_N; k++) {
    Method m = class_getInstanceMethod(cls, sel_registerName(kSel[k]));
    if (!m) continue;
    const char* enc = method_getTypeEncoding(m);
    if (!enc || enc[0] != 'v') continue;  // only void methods: ignoring a return value would change behaviour
    g_orig[k] = method_getImplementation(m);
    class_replaceMethod(cls, sel_registerName(kSel[k]), (IMP)kWrap[k], enc);
    n++;
  }
  return n;
}

static void emit(FILE* f, unsigned long long* snap) {
  struct timeval tv;
  gettimeofday(&tv, NULL);
  fprintf(f, "ts=%ld.%03d pid=%d cls=%s", (long)tv.tv_sec, (int)(tv.tv_usec / 1000), getpid(), g_cls);
  for (int k = 0; k < K_N; k++) fprintf(f, " %s=%llu", kName[k], snap[k]);
  for (int k = 0; k < K_N; k++) fprintf(f, " int_%s=%llu", kName[k], snap[K_N + k]);
  fputc('\n', f);
  fflush(f);
}

static void* worker(void* arg) {
  (void)arg;
  char path[64];
  snprintf(path, sizeof path, "/tmp/residency_counter_%d.log", getpid());
  Class cls = Nil;
  for (int i = 0; i < 60000 && !cls; i++) {  // 120 s at 2 ms
    cls = objc_getClass("IOGPUMetalResidencySet");
    if (!cls) usleep(2000);
  }
  FILE* f = fopen(path, "a");
  if (!f) return NULL;
  if (!cls) {
    fprintf(f, "ts=%ld pid=%d class_not_found\n", (long)time(NULL), getpid());
    fclose(f);
    return NULL;
  }
  g_cls = class_getName(cls);
  int n = install(cls);
  fprintf(f, "ts=%ld pid=%d installed=%d class=%s\n", (long)time(NULL), getpid(), n, g_cls);
  fflush(f);
  unsigned long long last[2 * K_N] = {0}, cur[2 * K_N];
  time_t last_write = 0;
  for (;;) {
    for (int k = 0; k < K_N; k++) {
      cur[k] = atomic_load_explicit(&g_ext[k], memory_order_relaxed);
      cur[K_N + k] = atomic_load_explicit(&g_int[k], memory_order_relaxed);
    }
    time_t now = time(NULL);
    if (memcmp(cur, last, sizeof cur) != 0 || now - last_write >= 60) {
      emit(f, cur);
      memcpy(last, cur, sizeof cur);
      last_write = now;
    }
    sleep(5);
  }
  return NULL;
}

__attribute__((constructor)) static void rc_init(void) {
  pthread_t t;
  pthread_attr_t a;
  pthread_attr_init(&a);
  pthread_attr_setdetachstate(&a, PTHREAD_CREATE_DETACHED);
  pthread_create(&t, &a, worker, NULL);
}
