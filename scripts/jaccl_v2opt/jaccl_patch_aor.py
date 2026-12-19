"""jaccl_patch_aor.py -- MLX_JACCL_V2_OPT bit 8: ADD-ON-RECEIVE in reliable_all_reduce_v2 (applied after jaccl_patch_all.py).

Instead of copying every received chunk into an assembly buffer and reducing the whole buffer at the end, each first-time chunk is reduced straight into the output:
    out[chunk] = in[chunk] OP peer[chunk]       (3-operand form of the reduction functor)
The sends read the untouched input (in_ptr), so the output may be written while later chunks are still being sent. Removes: the in -> out memcpy, the assembly buffer
(alloc / zero / per-chunk copy) and the final pass over it. Disabled (legacy path) for in-place calls (in_ptr == out_ptr), element sizes above 4 bytes and chunk sizes that are not
a multiple of the element size. Duplicates / retransmits are ignored by the got[] mask exactly as before, so every chunk is applied once.
"""
import os
import sys

root = os.environ.get("JACCL_ROOT", os.path.expanduser("~/repos/exo/mlx/mlx/distributed/jaccl/lib/jaccl/"))
fn = "mesh_impl.h"
s = open(root + fn).read()
lines = s.split("\n")
start = next(i for i, l in enumerate(lines) if "void reliable_all_reduce_v2(" in l)
end = next(i for i in range(start + 1, len(lines)) if "void reliable_all_reduce(" in lines[i] and "v2" not in lines[i])
text = "\n".join(lines[start:end])


def once(t, old, new, what):
    if t.count(old) != 1:
        print("ANCHOR", what, t.count(old))
        sys.exit(2)
    return t.replace(old, new, 1)


text = once(text, "    const uint64_t _ph0 = mach_absolute_time();\n",
            "    const uint64_t _ph0 = mach_absolute_time();\n    const bool aor_pre = (jaccl_v2_opt() & 8) && sizeof(T) <= 4 && size_ == 2 && size > 0;\n", "ph0")
text = once(text, "    if (in_ptr != out_ptr) {\n      if (jaccl_v2_opt() & 4) {", "    if (in_ptr != out_ptr && !aor_pre) {\n      if (jaccl_v2_opt() & 4) {", "top memcpy")
text = once(text, "    const int num_chunks =\n        static_cast<int>((total_bytes + chunk_bytes - 1) / chunk_bytes);\n",
            "    const int num_chunks =\n        static_cast<int>((total_bytes + chunk_bytes - 1) / chunk_bytes);\n"
            "    const bool aor = aor_pre && (chunk_bytes % static_cast<int64_t>(sizeof(T)) == 0);\n"
            "    if (aor_pre && !aor && in_ptr != out_ptr) {\n      std::memcpy(out_ptr, in_ptr, size * sizeof(T));\n    }\n", "chunk count")
# no assembly buffer when add-on-receive
text = once(text, "    if (jaccl_v2_opt() & 1) {\n      if (v2_asm_cap_ < static_cast<size_t>(total_bytes)) {", """    const T* src_ptr = in_ptr;
    v2_aor_mode_ = 0;
    if (aor) {
      asm_data = nullptr;
      v2_aor_mode_ = (in_ptr == out_ptr) ? 2 : 1;
      if (in_ptr == out_ptr) {
        // donated (in-place) input: the sends and the 3-operand reduce need the ORIGINAL local values while out is overwritten chunk by chunk -> snapshot once (persistent buffer)
        if (v2_asm_cap_ < static_cast<size_t>(total_bytes)) {
          v2_asm_.reset(new char[total_bytes]);
          v2_asm_cap_ = static_cast<size_t>(total_bytes);
        }
        if (jaccl_v2_opt() & 4) {
          jaccl_par_memcpy(v2_asm_.get(), in_ptr, static_cast<size_t>(total_bytes));
        } else {
          std::memcpy(v2_asm_.get(), in_ptr, static_cast<size_t>(total_bytes));
        }
        src_ptr = reinterpret_cast<const T*>(v2_asm_.get());
      }
    } else if (jaccl_v2_opt() & 1) {
      if (v2_asm_cap_ < static_cast<size_t>(total_bytes)) {""", "asm alloc")
# apply_chunk lambda before the stash application
text = once(text, "    // Apply lookahead stash from the previous call's loop.\n", '''    // Apply one first-time chunk: add-on-receive reduces it straight into out; otherwise it lands in the assembly buffer (reduced once at the end).
    auto apply_chunk = [&](int64_t off, const char* src, int64_t len) {
      if (aor) {
        const size_t eoff = static_cast<size_t>(off) / sizeof(T);
        reduce_op(
            src_ptr + eoff,
            reinterpret_cast<const T*>(src),
            out_ptr + eoff,
            static_cast<size_t>(len) / sizeof(T));
      } else {
        std::memcpy(asm_data + off, src, static_cast<size_t>(len));
      }
    };

    // Apply lookahead stash from the previous call's loop.
''', "apply lambda")
text = once(text, "            std::memcpy(asm_data + off, bytes.data(), len);", "            apply_chunk(off, bytes.data(), len);", "stash apply")
text = once(text, "            std::memcpy(asm_data + off, p + V2_HDR, len);", "            apply_chunk(off, p + V2_HDR, len);", "consume apply")
text = once(text, "reinterpret_cast<const char*>(out_ptr) + off,", "(aor ? reinterpret_cast<const char*>(src_ptr) : reinterpret_cast<const char*>(out_ptr)) + off,", "send source")
text = once(text, "    const uint64_t _ph2 = mach_absolute_time();\n    if (jaccl_v2_opt() & 4) {", "    const uint64_t _ph2 = mach_absolute_time();\n    if (aor) {\n      // every chunk was reduced into out as it arrived\n    } else if (jaccl_v2_opt() & 4) {", "final reduce")
lines[start:end] = text.split("\n")
open(root + fn, "w").write("\n".join(lines))
print("patched: add-on-receive (opt bit 8)")
