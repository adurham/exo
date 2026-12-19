"""jaccl_patch_all.py -- reliable_all_reduce_v2: (1) per-call phase timing in the JACCL_TRACE_TIMING trace (pre_us / loop_us / red_us), (2) MLX_JACCL_V2_OPT bitmask optimizations.

  MLX_JACCL_V2_OPT (default 0 = byte-for-byte the old behaviour):
    1  persistent assembly buffer (no malloc / page-fault / zero fill per call)
    2  zero only the receive header (64 B) of a re-armed pool slot instead of the whole chunk
    4  multi-threaded bulk copy (in -> out) and final reduction (GCD dispatch_apply, 4 parts, payloads >= 1 MiB)
   16  DEBUG ONLY (never in production): poison the persistent assembly buffer (bit 1) and the re-armed receive frames beyond their 64-byte header (bit 2) with 0xFF (a NaN in bf16 / fp16 / fp32), so a byte
       that is read without having been written in this call turns the result into NaN instead of silently reusing an older call's data (depth/jaccl_bench.py BENCH_VERIFY=1).
  With bit 1 or 2 a chunk whose header length is not the length it must have is dropped like a lost one (review fix A, jaccl_v2_len_ok).

Applied to a scratch copy (JACCL_ROOT) by jaccl_build.sh. The trace line keeps its old prefix (call_id op bytes transport_us=...) and appends pre_us / loop_us / red_us.
"""
import os
import re
import sys

root = os.environ.get("JACCL_ROOT", os.path.expanduser("~/repos/exo/mlx/mlx/distributed/jaccl/lib/jaccl/"))


def rd(fn):
    return open(root + fn).read()


def wr(fn, s):
    open(root + fn, "w").write(s)


def once(s, old, new, what):
    if s.count(old) != 1:
        print("ANCHOR", what, s.count(old))
        sys.exit(2)
    return s.replace(old, new, 1)


# ------------------------------------------------------------------ mesh.cpp: trace line reads the phase values from mesh_
s = rd("mesh.cpp")
s = once(s, '''  std::fprintf(
      trace_file_,
      "\\ttransport_us=%.1f%s",
      transport_us,
      hash_enabled_ ? "" : "\\n");
  std::fflush(trace_file_);''', '''  std::fprintf(
      trace_file_,
      "\\ttransport_us=%.1f\\tpre_us=%.1f\\tloop_us=%.1f\\tred_us=%.1f\\taor=%d\\tpolls=%d\\tempty=%d%s",
      transport_us,
      mesh_.v2_pre_us_,
      mesh_.v2_loop_us_,
      mesh_.v2_red_us_,
      mesh_.v2_aor_mode_,
      mesh_.v2_polls_,
      mesh_.v2_empty_polls_,
      hash_enabled_ ? "" : "\\n");
  mesh_.v2_pre_us_ = mesh_.v2_loop_us_ = mesh_.v2_red_us_ = 0.0;
  mesh_.v2_aor_mode_ = mesh_.v2_polls_ = mesh_.v2_empty_polls_ = 0;
  std::fflush(trace_file_);''', "mesh.cpp trace_duration")
wr("mesh.cpp", s)

# ------------------------------------------------------------------ mesh_impl.h
s = rd("mesh_impl.h")
lines = s.split("\n")

# includes
inc = next(i for i, l in enumerate(lines) if l.startswith("#include"))
lines.insert(inc, "#include <dispatch/dispatch.h>")
lines.insert(inc, "#include <memory>")

# helpers right after the namespace opening
ns = next(i for i, l in enumerate(lines) if l.startswith("namespace jaccl"))
helpers = r'''
// ---- MLX_JACCL_V2_OPT (bitmask, default 0): optimizations of reliable_all_reduce_v2's CPU-bound memory traffic (18 MB payloads: ~12 passes over the payload on one core).
//   1 = persistent assembly buffer (no malloc / page faults / zero fill per call)     2 = zero only the receive header of a re-armed pool slot (not the whole 16 KB)
//   4 = multi-threaded bulk copy (in -> out) and final reduction (GCD dispatch_apply)
class MeshGroup;

inline int jaccl_v2_opt() {
  static const int v = []() {
    const char* e = std::getenv("MLX_JACCL_V2_OPT");
    return e ? std::atoi(e) : 0;
  }();
  return v;
}

// Review fix A (2026-12-19). With bit 1 or 2 the assembly buffer is not zero-filled any more, so a chunk is accepted only when the length in its header is exactly the length that chunk must have (a full
// chunk, or the remainder for the last one): a short chunk would otherwise leave stale bytes where the stock code left zeros. A rejected chunk is treated like a dropped one (status / retransmit).
inline bool jaccl_v2_len_ok(int64_t got_len, int64_t chunk_bytes, int64_t remaining) {
  if ((jaccl_v2_opt() & 3) == 0) {
    return true;
  }
  const int64_t want = std::min<int64_t>(chunk_bytes, remaining);
  if (got_len == want) {
    return true;
  }
  static std::atomic<int> logged{0};
  if (logged.fetch_add(1) < 16) {
    std::fprintf(stderr, "[jaccl-v2] chunk length %lld, want %lld: dropped\n", (long long)got_len, (long long)want);
    std::fflush(stderr);
  }
  return false;
}

struct JacclParCtx {
  const char* src;
  char* dst;
  size_t bytes;
  size_t parts;
};

inline void jaccl_par_copy_fn(void* c, size_t i) {
  auto* x = static_cast<JacclParCtx*>(c);
  size_t per = ((x->bytes + x->parts - 1) / x->parts + 63) & ~size_t(63);
  size_t off = i * per;
  if (off >= x->bytes) {
    return;
  }
  size_t n = std::min(per, x->bytes - off);
  std::memcpy(x->dst + off, x->src + off, n);
}

inline void jaccl_par_memcpy(void* dst, const void* src, size_t bytes) {
  if (bytes < (size_t(1) << 20)) {
    std::memcpy(dst, src, bytes);
    return;
  }
  JacclParCtx ctx{static_cast<const char*>(src), static_cast<char*>(dst), bytes, 4};
  dispatch_apply_f(
      ctx.parts, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &ctx, jaccl_par_copy_fn);
}

template <typename T, typename Op>
struct JacclParReduceCtx {
  const T* src;
  T* dst;
  int64_t n;
  size_t parts;
  const Op* op;
};

template <typename T, typename Op>
void jaccl_par_reduce_fn(void* c, size_t i) {
  auto* x = static_cast<JacclParReduceCtx<T, Op>*>(c);
  int64_t per = ((x->n + static_cast<int64_t>(x->parts) - 1) / static_cast<int64_t>(x->parts) + 63) & ~int64_t(63);
  int64_t off = static_cast<int64_t>(i) * per;
  if (off >= x->n) {
    return;
  }
  int64_t n = std::min(per, x->n - off);
  (*x->op)(x->src + off, x->dst + off, static_cast<size_t>(n));
}

template <typename T, typename Op>
inline void jaccl_par_reduce(const T* src, T* dst, int64_t n, const Op& op) {
  if (n * static_cast<int64_t>(sizeof(T)) < (int64_t(1) << 20)) {
    op(src, dst, static_cast<size_t>(n));
    return;
  }
  JacclParReduceCtx<T, Op> ctx{src, dst, n, 4, &op};
  dispatch_apply_f(
      ctx.parts, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &ctx, jaccl_par_reduce_fn<T, Op>);
}
'''
brace = ns if lines[ns].rstrip().endswith("{") else next(i for i in range(ns, ns + 5) if lines[i].strip() == "{")
lines[brace + 1:brace + 1] = helpers.split("\n")

# class MeshImpl: friend + members
ci = next(i for i, l in enumerate(lines) if l.startswith("class MeshImpl {"))
lines.insert(ci + 1, "  friend class MeshGroup;")
mi = next(i for i, l in enumerate(lines) if l.strip() == "int v2_prev_sz_ = 0;")
lines[mi + 1:mi + 1] = [
    "  // reliable_all_reduce_v2 phase timing of the call in flight (us): setup (copy in->out, assembly buffer, first sends), chunk loop, final reduce; read by MeshGroup::trace_duration.",
    "  double v2_pre_us_ = 0.0;",
    "  double v2_loop_us_ = 0.0;",
    "  double v2_red_us_ = 0.0;",
    "  int v2_aor_mode_ = 0;      // 0 = legacy assembly path, 1 = add-on-receive out of place, 2 = add-on-receive on a snapshot of an in-place (donated) input",
    "  int v2_polls_ = 0;         // CQ polls of the loop / how many of them returned nothing",
    "  int v2_empty_polls_ = 0;",
    "  // persistent assembly buffer (MLX_JACCL_V2_OPT & 1): allocated once, never zero-filled, reused by every call.",
    "  std::unique_ptr<char[]> v2_asm_;",
    "  size_t v2_asm_cap_ = 0;",
]

# the v2 function
start = next(i for i, l in enumerate(lines) if "void reliable_all_reduce_v2(" in l)
end = next(i for i in range(start + 1, len(lines)) if "void reliable_all_reduce(" in lines[i] and "v2" not in lines[i])
text = "\n".join(lines[start:end])

text = once(text, "      ReduceOp reduce_op) {\n", "      ReduceOp reduce_op) {\n    const uint64_t _ph0 = mach_absolute_time();\n", "v2 signature")
text = once(text, "      std::memcpy(out_ptr, in_ptr, size * sizeof(T));", '''      if (jaccl_v2_opt() & 4) {
        jaccl_par_memcpy(out_ptr, in_ptr, static_cast<size_t>(size) * sizeof(T));
      } else {
        std::memcpy(out_ptr, in_ptr, size * sizeof(T));
      }''', "v2 memcpy")
text = once(text, "    std::vector<char> asm_buf(total_bytes, 0);", '''    std::vector<char> asm_buf_local;
    char* asm_data = nullptr;
    if (jaccl_v2_opt() & 1) {
      if (v2_asm_cap_ < static_cast<size_t>(total_bytes)) {
        v2_asm_.reset(new char[total_bytes]);
        v2_asm_cap_ = static_cast<size_t>(total_bytes);
      }
      asm_data = v2_asm_.get();
      if (jaccl_v2_opt() & 16) {
        std::memset(asm_data, 0xFF, static_cast<size_t>(total_bytes));   // DEBUG ONLY: poison (see the header of jaccl_patch_all.py)
      }
    } else {
      asm_buf_local.assign(total_bytes, 0);
      asm_data = asm_buf_local.data();
    }''', "v2 asm_buf")
text = text.replace("asm_buf.data()", "asm_data")
# phase 1 stamp after the first top_up_sends() call (a statement line, not the lambda)
ls = text.split("\n")
j = next(i for i, l in enumerate(ls) if l.strip() == "top_up_sends();")
ls.insert(j + 1, "    const uint64_t _ph1 = mach_absolute_time();")
text = "\n".join(ls)
# zero_recv_buffer in consume_pool (re-arm after a consumed completion)
text = once(text, "      int n = poll(pool_connections_, 16, wc);\n      bool progressed = false;\n", "      int n = poll(pool_connections_, 16, wc);\n      v2_polls_++;\n      if (n == 0) {\n        v2_empty_polls_++;\n      }\n      bool progressed = false;\n", "v2 poll counters")
text = once(text, "      zero_recv_buffer(rb);\n      pool_connections_[peer].post_recv(\n          rb, make_wr_id(0, POOL_RECV_WR, buff, peer));\n      return progress;", '''      if (jaccl_v2_opt() & 2) {
        std::memset(rb.data<char>(), 0, std::min<size_t>(rb.size(), 64));
        if ((jaccl_v2_opt() & 16) && rb.size() > 64) {
          std::memset(rb.data<char>() + 64, 0xFF, rb.size() - 64);   // DEBUG ONLY: poison the rest of the frame
        }
        JACCL_DMA_BARRIER();
      } else {
        zero_recv_buffer(rb);
      }
      pool_connections_[peer].post_recv(
          rb, make_wr_id(0, POOL_RECV_WR, buff, peer));
      return progress;''', "v2 consume_pool zero")
# the ENTER log line (first 8 calls of the process) also reports the active MLX_JACCL_V2_OPT, so a runner log shows whether the patched library is the one loaded
text = once(text, '"num_chunks=%d small=%d\\n",\n          rank_, call_id, (long long)total_bytes, sz, num_chunks, small ? 1 : 0);', '"num_chunks=%d small=%d opt=%d\\n",\n          rank_, call_id, (long long)total_bytes, sz, num_chunks, small ? 1 : 0, jaccl_v2_opt());', "ENTER log opt")
# review fix A: a chunk whose header length is not the length it must have is dropped (bits 1/2 only; jaccl_v2_len_ok)
text = once(text, "          if (len > 0) {\n            std::memcpy(asm_data + off, bytes.data(), len);", "          if (len > 0 && jaccl_v2_len_ok(static_cast<int64_t>(bytes.size()), chunk_bytes, total_bytes - off)) {\n            std::memcpy(asm_data + off, bytes.data(), len);", "fix A stash")
text = once(text, "          if (!got[hdr.seq] && len > 0 &&\n              hdr.len <= static_cast<uint32_t>(chunk_bytes)) {", "          if (!got[hdr.seq] && len > 0 &&\n              hdr.len <= static_cast<uint32_t>(chunk_bytes) &&\n              jaccl_v2_len_ok(static_cast<int64_t>(hdr.len), chunk_bytes, total_bytes - off)) {", "fix A data")
# final reduce + phase stamps
text = once(text, "    reduce_op(reinterpret_cast<T*>(asm_data), out_ptr, size);", '''    const uint64_t _ph2 = mach_absolute_time();
    if (jaccl_v2_opt() & 4) {
      jaccl_par_reduce<T, ReduceOp>(reinterpret_cast<const T*>(asm_data), out_ptr, size, reduce_op);
    } else {
      reduce_op(reinterpret_cast<T*>(asm_data), out_ptr, size);
    }
    const uint64_t _ph3 = mach_absolute_time();
    v2_pre_us_ = static_cast<double>(mach_ticks_to_us(_ph1 - _ph0));
    v2_loop_us_ = static_cast<double>(mach_ticks_to_us(_ph2 - _ph1));
    v2_red_us_ = static_cast<double>(mach_ticks_to_us(_ph3 - _ph2));''', "v2 final reduce")
lines[start:end] = text.split("\n")
wr("mesh_impl.h", "\n".join(lines))
print("patched: mesh.cpp trace_duration, mesh_impl.h (members, helpers, v2 function)")
