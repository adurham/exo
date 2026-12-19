// residency_counter.m -- count (and optionally freeze) the calls a process makes into Apple's private IOGPUMetalResidencySet, the class whose removeAllocation: aborts
// (docs/iogpu-residency-set-abort.md).
//
// COUNT (always): swizzles addAllocation: / removeAllocation: / commit / requestResidency / endResidency / addAllocations:count: / removeAllocations:count: / removeAllAllocations, counts every call
//   (split into calls made by the API's caller and calls Apple's own code makes from inside another counted method) and appends the totals to /tmp/residency_counter_<pid>.log.
// FREEZE (opt-in, rc_freeze()): after the call, an addAllocation: for a buffer is NOT forwarded to Apple, a removeAllocation: is forwarded only for a buffer that really was added before the freeze,
//   and a commit is forwarded only if a real add/remove happened since the last one. MLX keeps its own bookkeeping, but Apple's set is never touched again: the weights stay pinned, nothing else is
//   inserted or removed, so the abort path is not reachable. The log's fwd_* counters (calls forwarded to Apple since the freeze) are the proof: they stay 0.
//
// Use:   DYLD_INSERT_LIBRARIES=/path/residency_counter.dylib <process>       (hardened binaries strip DYLD_*; the exo runner's python is ad-hoc signed and keeps it)
// Freeze from python after the weights are loaded:  ctypes.CDLL("/path/residency_counter.dylib").rc_freeze()     (memory_levers.py, EXO_DSV41_RESIDENCY_FREEZE=shim)
// Log:   one line whenever a counter changed (checked every 5 s) and at least every 60 s:
//        ts=<unix s> pid=<pid> cls=<class> add=.. rm=.. commit=.. req=.. end=.. addN=.. rmN=.. rmAll=.. int_<same>=.. frozen=0|1 skip_<add|rm|commit|addN|rmN>=.. fwd_<add|rm|commit>=.. live=<buffers added>
// A process that never creates a residency set within 120 s of start (exo's master, helpers) writes a single "class_not_found" line and its thread exits.

#import <Foundation/Foundation.h>
#import <objc/message.h>
#import <objc/runtime.h>
#include <os/lock.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>
#include <unistd.h>

enum { K_ADD, K_RM, K_COMMIT, K_REQ, K_END, K_ADDN, K_RMN, K_RMALL, K_N };
static const char* const kName[K_N] = {"add", "rm", "commit", "req", "end", "addN", "rmN", "rmAll"};
static const char* const kSel[K_N] = {"addAllocation:", "removeAllocation:", "commit", "requestResidency", "endResidency", "addAllocations:count:", "removeAllocations:count:", "removeAllAllocations"};

static _Atomic unsigned long long g_ext[K_N];   // called by the API's caller (MLX)
static _Atomic unsigned long long g_int[K_N];   // called from inside another counted method on the same thread (Apple's own add -> remove path)
static _Atomic unsigned long long g_skip[K_N];  // since the freeze: calls swallowed
static _Atomic unsigned long long g_fwd[K_N];   // since the freeze: calls forwarded to Apple (must stay 0 for the pin's claim to hold)
static _Atomic int g_frozen, g_dirty;
static _Atomic long g_live;
static IMP g_orig[K_N];
static __thread int tl_depth;
static const char* g_cls = "";

static inline void bump(int k) { atomic_fetch_add_explicit(tl_depth > 0 ? &g_int[k] : &g_ext[k], 1, memory_order_relaxed); }

// ---- the set of buffers that really are in Apple's residency set (open addressing, linear probing, tombstones)
#define TAB_BITS 21
#define TAB_N (1u << TAB_BITS)
#define TOMB ((uintptr_t)1)
static uintptr_t* g_tab;
static os_unfair_lock g_lock = OS_UNFAIR_LOCK_INIT;
static inline unsigned slot_of(uintptr_t p) { return (unsigned)((((unsigned long long)(p >> 4)) * 0x9E3779B97F4A7C15ull) >> (64 - TAB_BITS)); }

static void set_add(uintptr_t p) {
  os_unfair_lock_lock(&g_lock);
  if (!g_tab) g_tab = (uintptr_t*)calloc(TAB_N, sizeof(uintptr_t));
  if (g_tab) {
    unsigned i = slot_of(p), tomb = TAB_N;
    for (unsigned n = 0; n < TAB_N; n++, i = (i + 1) & (TAB_N - 1)) {
      uintptr_t v = g_tab[i];
      if (v == p) break;
      if (v == TOMB && tomb == TAB_N) tomb = i;
      if (v == 0) {
        g_tab[tomb != TAB_N ? tomb : i] = p;
        atomic_fetch_add_explicit(&g_live, 1, memory_order_relaxed);
        break;
      }
    }
  }
  os_unfair_lock_unlock(&g_lock);
}
static int set_find(uintptr_t p, int erase) {
  int found = 0;
  os_unfair_lock_lock(&g_lock);
  if (g_tab) {
    unsigned i = slot_of(p);
    for (unsigned n = 0; n < TAB_N; n++, i = (i + 1) & (TAB_N - 1)) {
      uintptr_t v = g_tab[i];
      if (v == 0) break;
      if (v == p) {
        found = 1;
        if (erase) {
          g_tab[i] = TOMB;
          atomic_fetch_sub_explicit(&g_live, 1, memory_order_relaxed);
        }
        break;
      }
    }
  }
  os_unfair_lock_unlock(&g_lock);
  return found;
}

// ---- wrappers
static void w_add(id self, SEL _cmd, id a) {
  bump(K_ADD);
  int fz = atomic_load_explicit(&g_frozen, memory_order_acquire);
  if (fz && tl_depth == 0) {
    atomic_fetch_add_explicit(&g_skip[K_ADD], 1, memory_order_relaxed);
    return;
  }
  if (fz) atomic_fetch_add_explicit(&g_fwd[K_ADD], 1, memory_order_relaxed);
  set_add((uintptr_t)a);
  atomic_store(&g_dirty, 1);
  tl_depth++;
  ((void (*)(id, SEL, id))g_orig[K_ADD])(self, _cmd, a);
  tl_depth--;
}
static void w_rm(id self, SEL _cmd, id a) {
  bump(K_RM);
  int fz = atomic_load_explicit(&g_frozen, memory_order_acquire);
  if (fz && tl_depth == 0 && !set_find((uintptr_t)a, 0)) {  // never really added (it was skipped after the freeze): Apple must not see the remove
    atomic_fetch_add_explicit(&g_skip[K_RM], 1, memory_order_relaxed);
    return;
  }
  if (fz) atomic_fetch_add_explicit(&g_fwd[K_RM], 1, memory_order_relaxed);
  set_find((uintptr_t)a, 1);
  atomic_store(&g_dirty, 1);
  tl_depth++;
  ((void (*)(id, SEL, id))g_orig[K_RM])(self, _cmd, a);
  tl_depth--;
}
static void w_commit(id self, SEL _cmd) {
  bump(K_COMMIT);
  int fz = atomic_load_explicit(&g_frozen, memory_order_acquire);
  if (fz && tl_depth == 0 && !atomic_exchange(&g_dirty, 0)) {  // nothing real changed since the last commit
    atomic_fetch_add_explicit(&g_skip[K_COMMIT], 1, memory_order_relaxed);
    return;
  }
  if (fz) atomic_fetch_add_explicit(&g_fwd[K_COMMIT], 1, memory_order_relaxed);
  else atomic_store(&g_dirty, 0);
  tl_depth++;
  ((void (*)(id, SEL))g_orig[K_COMMIT])(self, _cmd);
  tl_depth--;
}
#define W0(K, NAME)                                                 \
  static void NAME(id self, SEL _cmd) {                             \
    bump(K);                                                        \
    tl_depth++;                                                     \
    ((void (*)(id, SEL))g_orig[K])(self, _cmd);                     \
    tl_depth--;                                                     \
  }
W0(K_REQ, w_req) W0(K_END, w_end)
static void w_rmall(id self, SEL _cmd) {
  bump(K_RMALL);
  tl_depth++;
  ((void (*)(id, SEL))g_orig[K_RMALL])(self, _cmd);
  tl_depth--;
  os_unfair_lock_lock(&g_lock);
  if (g_tab) memset(g_tab, 0, (size_t)TAB_N * sizeof(uintptr_t));
  atomic_store(&g_live, 0);
  os_unfair_lock_unlock(&g_lock);
}
#define W2(K, NAME)                                                                       \
  static void NAME(id self, SEL _cmd, const void* a, unsigned long n) {                   \
    bump(K);                                                                              \
    if (atomic_load_explicit(&g_frozen, memory_order_acquire) && tl_depth == 0) {         \
      atomic_fetch_add_explicit(&g_skip[K], 1, memory_order_relaxed);                     \
      return;                                                                             \
    }                                                                                     \
    tl_depth++;                                                                           \
    ((void (*)(id, SEL, const void*, unsigned long))g_orig[K])(self, _cmd, a, n);         \
    tl_depth--;                                                                           \
  }
W2(K_ADDN, w_addn) W2(K_RMN, w_rmn)

static void* const kWrap[K_N] = {w_add, w_rm, w_commit, w_req, w_end, w_addn, w_rmn, w_rmall};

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

// ---- the freeze, called by the process that owns the weights (python ctypes) once they are loaded
__attribute__((visibility("default"))) void rc_freeze(void) { atomic_store_explicit(&g_frozen, 1, memory_order_release); }
__attribute__((visibility("default"))) int rc_is_frozen(void) { return atomic_load_explicit(&g_frozen, memory_order_acquire); }
__attribute__((visibility("default"))) long rc_live(void) { return atomic_load_explicit(&g_live, memory_order_relaxed); }

// ---- reporter
#define SNAP_N (4 * K_N + 2)
static void snap(unsigned long long* s) {
  for (int k = 0; k < K_N; k++) {
    s[k] = atomic_load_explicit(&g_ext[k], memory_order_relaxed);
    s[K_N + k] = atomic_load_explicit(&g_int[k], memory_order_relaxed);
    s[2 * K_N + k] = atomic_load_explicit(&g_skip[k], memory_order_relaxed);
    s[3 * K_N + k] = atomic_load_explicit(&g_fwd[k], memory_order_relaxed);
  }
  s[4 * K_N] = (unsigned long long)atomic_load(&g_frozen);
  s[4 * K_N + 1] = (unsigned long long)atomic_load(&g_live);
}
static void emit(FILE* f, const unsigned long long* s) {
  struct timeval tv;
  gettimeofday(&tv, NULL);
  fprintf(f, "ts=%ld.%03d pid=%d cls=%s", (long)tv.tv_sec, (int)(tv.tv_usec / 1000), getpid(), g_cls);
  for (int k = 0; k < K_N; k++) fprintf(f, " %s=%llu", kName[k], s[k]);
  for (int k = 0; k < K_N; k++) fprintf(f, " int_%s=%llu", kName[k], s[K_N + k]);
  fprintf(f, " frozen=%llu", s[4 * K_N]);
  for (int k = 0; k < K_N; k++)
    if (k == K_ADD || k == K_RM || k == K_COMMIT || k == K_ADDN || k == K_RMN) fprintf(f, " skip_%s=%llu", kName[k], s[2 * K_N + k]);
  for (int k = 0; k < K_N; k++)
    if (k == K_ADD || k == K_RM || k == K_COMMIT) fprintf(f, " fwd_%s=%llu", kName[k], s[3 * K_N + k]);
  fprintf(f, " live=%llu\n", s[4 * K_N + 1]);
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
  unsigned long long last[SNAP_N] = {0}, cur[SNAP_N];
  time_t last_write = 0;
  for (;;) {
    snap(cur);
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
