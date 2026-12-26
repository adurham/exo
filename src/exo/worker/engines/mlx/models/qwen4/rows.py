# pyright: reportPrivateUsage=false, reportUnknownMemberType=false, reportAny=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false
"""A pass of Qwen4 that writes: a few tokens of a few replies, each computed as if it came alone
(adurham fork).

Drafted tokens are checked beside the token before them, and replies are written beside others. If
a token's numbers depended on what is computed beside it, a reply would be another one with drafts
than without, and another one beside others than alone. In MLX they do depend on it: it has one
kernel for a single row, others for two and more, and each adds up in an order of its own. The last
bit differs, and now and then a word.

Here every row gets the arithmetic of a single one, in the same order, so the same result to the
last bit. A pass takes rows that lie one behind the other, [1, rows, ...]: the first reply's tokens,
then the second one's, and so on (`Layout`). Most of the model doesn't care whose they are. A pass
of one row makes the very calls that mlx-lm's own does.

- Quantized projections: `_ROWS`, which is MLX's affine_qmv_fast (kernels/quantized.h) for several
  vectors. It reads the weights once for all of them, which is why four tokens don't take four
  times as long as one.
- The routers of the experts, which aren't quantized: as so many products of one row each.
- The convolutions and the recurrent state of the linear attention: row after row of each reply.
- The sparse attention: every row chooses what it reads from what a pass of its own would have seen.

Which rows stand is known only later: a draft can be wrong, and then the rows behind it are, too. So
a pass changes the caches as far as that can be taken back (`Pass`). `settle` says how many rows of
each reply stand. After it the caches are what they would be had only these been written."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import cached_property, lru_cache
from itertools import pairwise
from typing import Any, Final, Protocol, cast, final

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.kernels import hyper_connection
from mlx_lm.kernels.gated_delta import gated_delta_kernel
from mlx_lm.layers.common import swiglu
from mlx_lm.layers.recurrent import compute_g, gated_delta_ops
from mlx_lm.models import qwen4_moe  # pyright: ignore[reportAttributeAccessIssue]
from mlx_lm.models.qwen4_moe import (
    Qwen4Attention,
    Qwen4DecoderLayer,
    Qwen4GatedDeltaNet,
    Qwen4GatedResidual,
    Qwen4LinearCache,
    Qwen4PLELayer,
    Qwen4SparseMoeBlock,
)
from mlx_lm.models.qwen4_qsa import (  # pyright: ignore[reportMissingImports]
    BatchQSAKVCache,
    QSAKVCache,
    _rows_of_blocks,
    _steps,
    block_scores,
)

# A matrix of at least so many bytes doesn't stay in the GPU's caches while it is read
_LARGE: Final = 1 << 26


@final
@dataclass(frozen=True)
class Layout:
    """How many of a pass's rows each reply has. They lie one reply behind the other."""

    counts: tuple[int, ...]

    @cached_property
    def starts(self) -> tuple[int, ...]:
        return tuple(sum(self.counts[:n]) for n in range(len(self.counts)))

    @cached_property
    def rows(self) -> int:
        return sum(self.counts)

    @cached_property
    def width(self) -> int:
        return max(self.counts)

    @cached_property
    def is_even(self) -> bool:
        return min(self.counts) == self.width

    def spans(self) -> list[tuple[int, int]]:
        return [(at, at + n) for at, n in zip(self.starts, self.counts, strict=True)]

    def lasts(self) -> list[int]:
        return [stop - 1 for _, stop in self.spans()]

    @cached_property
    def _sources(self) -> mx.array:
        rows = [
            at + min(n, count - 1)
            for at, count in zip(self.starts, self.counts, strict=True)
            for n in range(self.width)
        ]
        return mx.array(rows, dtype=mx.int32)

    @cached_property
    def _places(self) -> mx.array:
        rows = [
            reply * self.width + n
            for reply, count in enumerate(self.counts)
            for n in range(count)
        ]
        return mx.array(rows, dtype=mx.int32)

    def apart(self, x: mx.array) -> mx.array:
        """[1, rows, ..] as [replies, width, ..]. What a reply has too few rows for is copies."""
        rest = x.shape[2:]
        if not self.is_even:
            x = x[0][self._sources]
        return x.reshape(len(self.counts), self.width, *rest)

    def together(self, x: mx.array) -> mx.array:
        """The other way round"""
        flat = x.reshape(-1, *x.shape[2:])
        return (flat if self.is_even else flat[self._places])[None]


# --- Projections

# load_vector, qdot and simd_sum of qmv_fast_impl for 8 bits, for ROWS vectors at once: `results`
# rows of the weights from `first` on, by one simdgroup. from: which vectors; to: which outputs
_MULTIPLY: Final = """
template <int ROWS, int RESULTS, int GROUP, typename T>
inline void multiply(
    const device uint8_t* w,
    const device T* scales,
    const device T* biases,
    const device T* x,
    device T* y,
    const thread int* from,
    const thread int* to,
    const int ins,
    const int outs,
    const int first,
    const int lane) {
  constexpr int VALUES = 8;  // of a vector, for each thread
  const int groups = ins / GROUP;
  const int last = min(RESULTS, outs - first) - 1;
  const device uint8_t* ws = w + (size_t)first * ins + lane * VALUES;
  const device T* s = scales + (size_t)first * groups + lane / (GROUP / VALUES);
  const device T* b = biases + (size_t)first * groups + lane / (GROUP / VALUES);
  const device T* v = x + lane * VALUES;
  float result[RESULTS][ROWS] = {};
  for (int k = 0; k < ins; k += VALUES * 32) {
    float part[VALUES][ROWS];
    float sum[ROWS] = {};
    for (int m = 0; m < ROWS; m++) {
      const device T* mine = v + (size_t)from[m] * ins;
      for (int i = 0; i < VALUES; i++) {
        part[i][m] = float(mine[i]);
        sum[m] += part[i][m];
      }
    }
    for (int r = 0; r < RESULTS; r++) {
      const int src = min(r, last);
      const device uint8_t* wl = ws + (size_t)src * ins;
      const float scale = s[src * groups];
      const float bias = b[src * groups];
      float accum[ROWS] = {};
      for (int i = 0; i < VALUES; i++) {
        const float q = float(wl[i]);
        for (int m = 0; m < ROWS; m++) {
          accum[m] += part[i][m] * q;
        }
      }
      for (int m = 0; m < ROWS; m++) {
        result[r][m] += scale * accum[m] + sum[m] * bias;
      }
    }
    ws += VALUES * 32;
    s += VALUES * 32 / GROUP;
    b += VALUES * 32 / GROUP;
    v += VALUES * 32;
  }
  for (int r = 0; r < RESULTS; r++) {
    for (int m = 0; m < ROWS; m++) {
      const float total = simd_sum(result[r][m]);
      if (lane == 0 && r <= last) {
        y[(size_t)to[m] * outs + first + r] = static_cast<T>(total);
      }
    }
  }
}
"""

_ROWS: Final = """
    const int simds = simdgroups_per_threadgroup;
    const int first = (threadgroup_position_in_grid.y * simds + simdgroup_index_in_threadgroup) * RESULTS;
    if (first >= outs) {
      return;
    }
    int at[ROWS];
    for (int m = 0; m < ROWS; m++) {
      at[m] = min(int(threadgroup_position_in_grid.x * ROWS) + m, rows - 1);
    }
    multiply<ROWS, RESULTS, GROUP>(
        (const device uint8_t*)w, scales, biases, x, y, at, at, ins, outs, first, thread_index_in_simdgroup);
"""


@lru_cache(maxsize=1)
def _rows_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="exo_qmv_rows",
        input_names=["w", "scales", "biases", "x", "ins", "outs", "rows"],
        output_names=["y"],
        source=_ROWS,
        header=_MULTIPLY,
    )


def _on_gpu() -> bool:
    return mx.metal.is_available() and mx.default_device() == mx.gpu


def _has_kernel(linear: nn.Module, x: mx.array) -> bool:
    return (
        isinstance(linear, nn.QuantizedLinear)
        and linear.bits == 8
        and linear.mode == "affine"
        and linear.group_size in (64, 128)
        and "bias" not in linear
        and x.dtype == mx.bfloat16
        and linear.scales.dtype == mx.bfloat16
        # As affine_qmv_fast
        and x.shape[-1] % 512 == 0
        and _on_gpu()
    )


def project(linear: nn.Module, x: mx.array) -> mx.array:
    """`linear(x)` for x [1, rows, size], each row as if it was the only one"""
    rows, size = x.shape[1], x.shape[2]
    if rows == 1:
        return cast(mx.array, linear(x))
    if _has_kernel(linear, x):
        return _project_quantized(cast(nn.QuantizedLinear, linear), x)
    if type(linear) is nn.Linear and "bias" not in linear and _on_gpu():
        # As products of one row each, which takes a gap between the rows and weights with a batch
        # dimension, too. Else MLX makes one matrix of the rows, and has another kernel for that:
        # one in ten thousand of its results is another one in bfloat16
        weight = linear.weight
        apart = mx.pad(x[0], [(0, 0), (0, 64)])[:, None, :size]
        y = apart @ mx.broadcast_to(weight.T, (rows, size, weight.shape[0]))
        return y.reshape(1, rows, -1)
    return mx.concatenate(
        [cast(mx.array, linear(x[:, r : r + 1])) for r in range(rows)], axis=1
    )


def _tiles(rows: int, *, is_large: bool) -> tuple[int, int]:
    """How many rows share a read of the weights, and how many such tiles there are. The last one
    may have too few. More rows need more registers than a thread has."""
    if rows <= 4 and not is_large and rows != 3:
        return 2, -(-rows // 2)
    count = -(-rows // 4)
    return max(2, -(-rows // count)), count


def _project_quantized(linear: nn.QuantizedLinear, x: mx.array) -> mx.array:
    rows, ins = x.shape[1], x.shape[2]
    outs = int(linear.weight.shape[0])
    tile, tiles = _tiles(rows, is_large=ins * outs >= _LARGE)
    results, simds = 2, 4
    return cast(
        mx.array,
        _rows_kernel()(
            inputs=[linear.weight, linear.scales, linear.biases, x, ins, outs, rows],
            template=[
                ("T", x.dtype),
                ("GROUP", linear.group_size),
                ("ROWS", tile),
                ("RESULTS", results),
            ],
            grid=(32 * tiles, simds * -(-outs // (results * simds)), 1),
            threadgroup=(32, simds, 1),
            output_shapes=[(1, rows, outs)],
            output_dtypes=[x.dtype],
        )[0],
    )


# --- What a layer keeps until it is known which rows stand


class _Kept(Protocol):
    def settle(self, cache: Any, taken: Sequence[int]) -> None:
        """Puts into the cache what is there after so many rows of each reply"""
        ...

    def extract(self, cache: Any, reply: int, taken: int) -> Any:
        """A cache of one reply with that"""
        ...


def _windows(x: mx.array, starts: Sequence[int], width: int) -> mx.array:
    """From each of x [replies, rows, size], `width` rows from its place on"""
    if min(starts) == max(starts):
        return mx.contiguous(x[:, starts[0] : starts[0] + width])
    at = mx.array(starts, dtype=mx.int32)[:, None] + mx.arange(width, dtype=mx.int32)
    return mx.take_along_axis(x, at[..., None], axis=1)


# --- Linear attention

# The packed kernel of mlx_lm/kernels/gated_delta.py, but each reply has its own number of rows
_RAGGED: Final = """
    constexpr int lanes_per_row = 4;
    constexpr int rows_per_simdgroup = 32 / lanes_per_row;
    constexpr int values_per_lane = Dk / lanes_per_row;
    constexpr int partials_per_lane = values_per_lane / 4;

    auto n = thread_position_in_grid.z;
    auto b_idx = n / Hv;
    auto hv_idx = n % Hv;
    auto hk_idx = hv_idx / (Hv / Hk);

    auto lane = thread_index_in_simdgroup;
    auto row_in_simdgroup = lane / lanes_per_row;
    auto lane_in_row = lane & (lanes_per_row - 1);
    auto row_group = thread_position_in_grid.y;
    auto dv_idx = row_group * rows_per_simdgroup + row_in_simdgroup;

    auto q_ = q + (b_idx * T * Hk + hk_idx) * Dk + lane_in_row * values_per_lane;
    auto k_ = k + (b_idx * T * Hk + hk_idx) * Dk + lane_in_row * values_per_lane;
    auto v_ = v + (b_idx * T * Hv + hv_idx) * Dv;
    y += (b_idx * T * Hv + hv_idx) * Dv;
    auto i_state = state_in + (n * Dv + dv_idx) * Dk + lane_in_row * values_per_lane;
    auto o_state = state_out + (n * Dv + dv_idx) * Dk + lane_in_row * values_per_lane;

    float state[values_per_lane];
    for (int i = 0; i < values_per_lane; ++i) {
      state[i] = static_cast<float>(i_state[i]);
    }
    auto g_ = g + b_idx * T * Hv;
    auto beta_ = beta + b_idx * T * Hv;

    const int mine = counts[b_idx];
    for (int t = 0; t < mine; ++t) {
      float gt = static_cast<float>(g_[hv_idx]);
      float part[partials_per_lane];
      for (int pb = 0; pb < partials_per_lane; ++pb) {
        float acc = 0.0f;
        for (int i = 0; i < 4; ++i) {
          int e = pb * 4 + i;
          state[e] = state[e] * gt;
          acc += state[e] * static_cast<float>(k_[e]);
        }
        part[pb] = acc;
      }
      float kv_mem =
          ((part[0] + part[1]) + (part[2] + part[3])) +
          ((part[4] + part[5]) + (part[6] + part[7]));
      kv_mem += simd_shuffle_xor(kv_mem, 1);
      kv_mem += simd_shuffle_xor(kv_mem, 2);
      auto delta =
          (static_cast<float>(v_[dv_idx]) - kv_mem) *
          static_cast<float>(beta_[hv_idx]);
      for (int pb = 0; pb < partials_per_lane; ++pb) {
        float acc = 0.0f;
        for (int i = 0; i < 4; ++i) {
          int e = pb * 4 + i;
          state[e] = state[e] + static_cast<float>(k_[e]) * delta;
          acc += state[e] * static_cast<float>(q_[e]);
        }
        part[pb] = acc;
      }
      float out =
          ((part[0] + part[1]) + (part[2] + part[3])) +
          ((part[4] + part[5]) + (part[6] + part[7]));
      out += simd_shuffle_xor(out, 1);
      out += simd_shuffle_xor(out, 2);
      if (lane_in_row == 0) {
        y[dv_idx] = static_cast<InT>(out);
      }
      q_ += Hk * Dk;
      k_ += Hk * Dk;
      v_ += Hv * Dv;
      y += Hv * Dv;
      g_ += Hv;
      beta_ += Hv;
    }
    for (int i = 0; i < values_per_lane; ++i) {
      o_state[i] = static_cast<StT>(state[i]);
    }
"""


@lru_cache(maxsize=1)
def _ragged_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="exo_gated_delta_ragged",
        input_names=["q", "k", "v", "g", "beta", "state_in", "counts", "T"],
        output_names=["y", "state_out"],
        source=_RAGGED,
    )


@final
@dataclass(frozen=True)
class _Recurrence:
    """The inputs of the recurrent state, [replies, width, ..], and the state before them"""

    q: mx.array
    k: mx.array
    v: mx.array
    g: mx.array
    beta: mx.array
    before: mx.array

    def after(self, taken: Sequence[int]) -> tuple[mx.array, mx.array]:
        """What comes of the first rows of each reply, and the state after them"""
        inputs, most = (self.q, self.k, self.v, self.g, self.beta), max(taken)
        if min(taken) == most:
            if most < self.q.shape[1]:
                inputs = tuple(mx.contiguous(x[:, :most]) for x in inputs)
            if _on_gpu() and self.k.shape[-1] % 32 == 0:
                return cast(
                    tuple[mx.array, mx.array], gated_delta_kernel(*inputs, self.before)
                )
            return cast(
                tuple[mx.array, mx.array], gated_delta_ops(*inputs, self.before)
            )
        width, (heads, dims) = self.q.shape[1], self.v.shape[2:]
        if _on_gpu() and self.k.shape[-1] == 128 and dims % 8 == 0:
            replies, _, k_heads, k_dims = self.k.shape
            y, state = _ragged_kernel()(
                inputs=[
                    *inputs,
                    self.before,
                    # A single number would become a constant of the kernel
                    mx.array([*taken, 0], dtype=mx.int32),
                    width,
                ],
                template=[
                    ("InT", self.q.dtype),
                    ("StT", self.before.dtype),
                    ("Dk", k_dims),
                    ("Dv", dims),
                    ("Hk", k_heads),
                    ("Hv", heads),
                ],
                grid=(32, dims // 8, replies * heads),
                threadgroup=(32, 2, 1),
                output_shapes=[(replies, width, heads, dims), self.before.shape],
                output_dtypes=[self.q.dtype, self.before.dtype],
            )
            return y, state
        ys, states = [], []
        for reply, count in enumerate(taken):
            y, state = self.of(reply).after([count])
            ys.append(mx.pad(y, [(0, 0), (0, width - count), (0, 0), (0, 0)]))
            states.append(state)
        return mx.concatenate(ys, axis=0), mx.concatenate(states, axis=0)

    def of(self, reply: int) -> "_Recurrence":
        parts = (self.q, self.k, self.v, self.g, self.beta, self.before)
        return _Recurrence(*(x[reply : reply + 1] for x in parts))


@final
@dataclass(frozen=True)
class _KeptLinear:
    layout: Layout
    # The rows that the convolution sees: those from before, and this pass's
    seen: mx.array
    recurrence: _Recurrence
    # The state after all rows
    state: mx.array

    def settle(self, cache: Any, taken: Sequence[int]) -> None:
        cache[0] = _windows(self.seen, taken, self.seen.shape[1] - self.layout.width)
        cache[1] = (
            self.state
            if tuple(taken) == self.layout.counts
            else self.recurrence.after(taken)[1]
        )

    def extract(self, cache: Any, reply: int, taken: int) -> Any:
        one = Qwen4LinearCache(len(cache.cache))
        width = self.seen.shape[1] - self.layout.width
        one[0] = mx.contiguous(self.seen[reply : reply + 1, taken : taken + width])
        one[1] = (
            self.state[reply : reply + 1]
            if taken == self.layout.counts[reply]
            else self.recurrence.of(reply).after([taken])[1]
        )
        return one


@lru_cache(maxsize=None)
def _no_state(shape: tuple[int, ...], dtype: mx.Dtype) -> mx.array:
    return mx.zeros(shape, dtype)


def _step_weights(net: Qwen4GatedDeltaNet) -> list[list[mx.array]]:
    """The convolution's four weights, for the queries, for the keys and for the values"""
    weight = net.conv1d.weight
    known = net.__dict__.get("_rows_weights")
    if known is None or known[0] is not weight:
        cuts = (0, net.key_dim, 2 * net.key_dim, net.conv_dim)
        parts = [
            [
                mx.contiguous(weight[None, None, start:stop, i, 0].astype(mx.float32))
                for i in range(4)
            ]
            for start, stop in pairwise(cuts)
        ]
        mx.eval(parts)
        known = (weight, parts)
        object.__setattr__(net, "_rows_weights", known)
    return cast(list[list[mx.array]], known[1])


def _convolved(net: Qwen4GatedDeltaNet, seen: mx.array, width: int) -> list[mx.array]:
    """silu of the causal convolution, for the last `width` rows of `seen`: queries, keys, values"""
    size, cuts = net.conv_kernel_size, [net.key_dim, 2 * net.key_dim]
    if size == 4 and net.conv1d.weight.dtype in (mx.bfloat16, mx.float16):
        if width == seen.shape[0] == 1:
            return mx.split(net._conv_step(seen[:, :3], seen[:, 3:]), cuts, axis=-1)
        # One by one, so that each comes out in one piece: nothing has to be copied behind it
        return [
            cast(
                mx.array,
                qwen4_moe._conv_4(
                    *(part[:, at : at + width] for at in range(4)), *weights
                ),
            )
            for part, weights in zip(
                mx.split(seen, cuts, axis=-1), _step_weights(net), strict=True
            )
        ]
    rows = [nn.silu(net.conv1d(seen[:, at : at + size])) for at in range(width)]
    return mx.split(mx.concatenate(rows, axis=1), cuts, axis=-1)


def _linear_attention(
    net: Qwen4GatedDeltaNet, x: mx.array, layout: Layout, cache: Any
) -> tuple[mx.array, _KeptLinear]:
    replies, width = len(layout.counts), layout.width
    mixed = layout.apart(project(net.in_proj_qkv, x))
    gate = project(net.in_proj_z, x)
    b, a = project(net.in_proj_b, x), project(net.in_proj_a, x)

    before = cache[0]
    if before is None:
        before = _no_state((replies, net.conv_kernel_size - 1, net.conv_dim), x.dtype)
    seen = mx.concatenate([before, mixed], axis=1)
    q, k, v = (
        part.reshape(replies, width, heads, dims)
        for part, heads, dims in zip(
            _convolved(net, seen, width),
            (net.num_k_heads, net.num_k_heads, net.num_v_heads),
            (net.head_k_dim, net.head_k_dim, net.head_v_dim),
            strict=True,
        )
    )
    q, k = net._normalize_qk(q, k)
    state = cache[1]
    if state is None:
        shape = (replies, net.num_v_heads, net.head_v_dim, net.head_k_dim)
        state = _no_state(shape, mx.float32)
    recurrence = _Recurrence(
        q,
        k,
        v,
        compute_g(net.A_log, layout.apart(a), net.dt_bias),
        mx.sigmoid(layout.apart(b).astype(mx.float32)),
        state,
    )
    out, after = recurrence.after(layout.counts)
    out = layout.together(out)
    out = net.norm(out, gate.reshape(1, layout.rows, -1, net.head_v_dim))
    out = project(net.out_proj, out.reshape(1, layout.rows, -1))
    return out, _KeptLinear(layout, seen, recurrence, after)


# --- Sparse attention


def attention(
    net: Qwen4Attention,
    x: mx.array,
    layout: Layout,
    caches: Sequence[QSAKVCache],
    *,
    only_lasts: bool = False,
) -> mx.array:
    """Adds the rows to the replies' caches, and lets each read what came before it and itself.
    `only_lasts`: only the last row of each reply reads, and there is an output only for these."""
    rows, heads, kv_heads = (
        x.shape[1],
        net.num_attention_heads,
        net.num_key_value_heads,
    )
    indexer = net.indexer
    places = [
        cache.offset + n
        for cache, count in zip(caches, layout.counts, strict=True)
        for n in range(count)
    ]
    only_lasts = only_lasts and rows > len(caches)
    reading = layout.lasts() if only_lasts else list(range(rows))
    readers = x[:, mx.array(reading)] if only_lasts else x

    def rotated(parts: mx.array, of: Sequence[int]) -> mx.array:
        """[1, rows, heads, size] as [rows, heads, 1, size], turned by the rows' places"""
        at = of[0] if len(of) == 1 else mx.array(of, dtype=mx.int32)
        return net.rotary_emb.rotate(parts.transpose(1, 2, 0, 3), at)

    queries, gate = mx.split(
        project(net.q_proj, readers).reshape(1, len(reading), heads, -1), 2, axis=-1
    )
    queries = rotated(net.q_norm(queries), [places[r] for r in reading])
    keys = net.k_norm(project(net.k_proj, x).reshape(1, rows, kv_heads, -1))
    keys = rotated(keys, places).transpose(2, 1, 0, 3)
    values = project(net.v_proj, x).reshape(1, rows, kv_heads, -1)
    values = values.transpose(0, 2, 1, 3)
    index = project(indexer.index_qk_proj, x)
    index = index.reshape(1, rows, indexer.n_heads + indexer.kv_heads, indexer.head_dim)
    asked, raw = index[:, :, : indexer.n_heads], index[:, :, indexer.n_heads]
    if only_lasts:
        asked = asked[:, mx.array(reading)]
    asked = indexer.q_layernorm(asked)

    outs: list[mx.array] = []
    at = 0
    for cache, (start, stop) in zip(caches, layout.spans(), strict=True):
        count = 1 if only_lasts else stop - start
        outs += _read(
            net,
            cache,
            queries[at : at + count],
            asked[:, at : at + count],
            (keys[:, :, start:stop], values[:, :, start:stop], raw[:, start:stop]),
            places[stop - count : stop],
        )
        at += count
    out = outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=0)
    out = out.transpose(2, 0, 1, 3).reshape(1, len(reading), -1)
    out = qwen4_moe._gated_output(out, gate.reshape(1, len(reading), -1))
    return project(net.o_proj, out)


def _read(
    net: Qwen4Attention,
    cache: QSAKVCache,
    queries: mx.array,
    asked: mx.array,
    new: tuple[mx.array, mx.array, mx.array],
    places: Sequence[int],
) -> list[mx.array]:
    """One reply's rows: into its cache, and what those at `places` read, [rows, heads, 1, size]"""
    indexer, (keys, values, raw) = net.indexer, new
    if cache.index_offset != cache.offset:
        raise ValueError(
            f"The QSA cache has {cache.offset} rows, but {cache.index_offset} in its index."
        )
    ratio = indexer.compress_ratio
    cache.update_indexer(raw, None)
    pooled = cache.block_keys(ratio, indexer._pool)
    # Those that still have so few rows before them that they read all
    few = sum((place + 1) // ratio <= indexer.block_topk for place in places)
    if few == len(places):
        # Nothing reads the index yet: tie it to the keys, or its graph grows
        keys = mx.depends(keys, cache.pending())
    cache.append(keys, values)
    outs: list[mx.array] = []
    for n, place in enumerate(places[:few]):
        all_keys, all_values = cache.keys_and_values()
        outs.append(
            mx.fast.scaled_dot_product_attention(
                queries[n : n + 1],
                all_keys[:, :, : place + 1],
                all_values[:, :, : place + 1],
                scale=net.scale,
            )
        )
    # MLX's attention on a CPU isn't the same beside other rows
    step = len(places) if _on_gpu() else 1
    for at in range(few, len(places), step):
        some = slice(at, at + step)
        rows, valid = _selected(net, asked[:, some], pooled, places[some])
        chosen_keys, chosen_values = cache.take(rows)
        outs.append(
            mx.fast.scaled_dot_product_attention(
                queries[some],
                chosen_keys,
                chosen_values,
                scale=net.scale,
                mask=valid,
            )
        )
    return outs


def _selected(
    net: Qwen4Attention, asked: mx.array, pooled: mx.array, places: Sequence[int]
) -> tuple[mx.array, mx.array | None]:
    """The rows [1, readers, n] that each reads, as `select_rows` has it for a single one: the best
    blocks of those that are complete with its own row, and the rows of its own block. Which of
    these are none, as a mask."""
    indexer = net.indexer
    ratio, topk = indexer.compress_ratio, indexer.block_topk
    at = places[0] if len(places) == 1 else mx.array(places, dtype=mx.int32)
    turned = net.rotary_emb.rotate(asked.transpose(1, 2, 0, 3), at)
    complete = [(place + 1) // ratio for place in places]
    scores = block_scores(turned.transpose(2, 1, 0, 3), pooled, complete[-1])
    if complete[0] < complete[-1]:
        there = (
            mx.arange(complete[-1], dtype=mx.int32)
            < mx.array(complete, dtype=mx.int32)[:, None]
        )
        scores = mx.where(there, scores, -mx.inf)
    top = mx.argpartition(scores, kth=-topk, axis=-1)[..., -topk:]
    rows = _rows_of_blocks(top[..., None], _steps(ratio), ratio)
    rows = rows.reshape(1, len(places), -1)
    own = [
        list(range(blocks * ratio, place + 1))
        for blocks, place in zip(complete, places, strict=True)
    ]
    most = max(len(it) for it in own)
    if not most:
        return rows, None
    filled = mx.array([it + [0] * (most - len(it)) for it in own], dtype=mx.int32)
    rows = mx.concatenate([rows, filled[None]], axis=-1)
    if min(len(it) for it in own) == most:
        return rows, None
    # At the end, so what is added up before them stays what it is
    valid = np.ones((len(places), 1, 1, topk * ratio + most), dtype=np.bool_)
    for n, it in enumerate(own):
        valid[n, 0, 0, topk * ratio + len(it) :] = False
    return rows, mx.array(valid)


@final
@dataclass(frozen=True)
class _KeptSparse:
    """Rows are only ever added behind the others: those that don't stand are written over"""

    layout: Layout

    def settle(self, cache: Any, taken: Sequence[int]) -> None:
        rows = cast(BatchQSAKVCache, cache).rows
        for row, count, stands in zip(rows, self.layout.counts, taken, strict=True):
            _cut(row, count - stands)

    def extract(self, cache: Any, reply: int, taken: int) -> Any:
        one = cast(BatchQSAKVCache, cache).rows[reply].share()
        _cut(one, self.layout.counts[reply] - taken)
        return one


def _cut(cache: QSAKVCache, count: int) -> None:
    """Only the model's own rows: those of the draft head (draft.LastCache) aren't of a pass"""
    if count > 0:
        QSAKVCache.trim(cache, count)


# --- The n-gram table


@final
@dataclass(frozen=True)
class _KeptNgrams:
    layout: Layout
    # The tokens before this pass's, and these
    history: np.ndarray
    seen: mx.array

    def settle(self, cache: Any, taken: Sequence[int]) -> None:
        cache[2] = _windows(self.seen, taken, self.seen.shape[1] - self.layout.width)
        size = self.history.shape[1] - self.layout.width
        at = np.array(taken)[:, None] + np.arange(size)
        cache[3] = mx.array(np.take_along_axis(self.history, at, axis=1))

    def extract(self, cache: Any, reply: int, taken: int) -> Any:
        width = self.seen.shape[1] - self.layout.width
        size = self.history.shape[1] - self.layout.width
        cache[2] = mx.contiguous(self.seen[reply : reply + 1, taken : taken + width])
        cache[3] = mx.array(self.history[reply : reply + 1, taken : taken + size])
        return cache


def _ngrams(
    ple: Qwen4PLELayer,
    hidden: mx.array,
    tokens: Sequence[Sequence[int]],
    layout: Layout,
    cache: Any,
) -> tuple[mx.array, _KeptNgrams]:
    replies, width, rows = len(layout.counts), layout.width, layout.rows
    table = ple.ple_embedding
    context = cache[3]
    before = (
        np.full((replies, table.context_len), table.eos_token_id, np.int64)
        if context is None
        else np.array(context).astype(np.int64)
    )
    # What a reply has too few rows for comes behind its own ones, which don't see it
    filled = [list(it) + [0] * (width - len(it)) for it in tokens]
    history = np.concatenate([before, np.array(filled, dtype=np.int64)], axis=1)
    places = table.ngram_rows(history)[:, -width:]
    places = np.concatenate(
        [places[n, :count] for n, count in enumerate(layout.counts)]
    )[None]
    embeddings = table.ngram_embedding(places).reshape(1, rows, -1)

    streams = (1, rows, ple.hc_count, ple.hidden_size)
    keys = ple.norm_key(project(ple.key_proj, embeddings)).reshape(streams)
    values = project(ple.value_proj, embeddings)
    queries = ple.norm_query(hidden).reshape(streams)
    gate = mx.sum(keys * queries, axis=-1, keepdims=True) / (ple.hidden_size**0.5)
    gate = mx.sign(gate) * mx.sqrt(mx.maximum(mx.abs(gate), 1e-6))
    gated = (mx.sigmoid(gate) * values[..., None, :]).reshape(hidden.shape)
    normed = layout.apart(ple.norm_conv(gated))
    state = cache[2]
    if state is None:
        shape = (replies, ple.short_conv_state_len, normed.shape[-1])
        state = _no_state(shape, normed.dtype)
    seen = mx.concatenate([state, normed], axis=1)
    convolved = layout.together(nn.silu(ple.conv1d(seen)))
    return gated + convolved, _KeptNgrams(layout, history, seen)


# --- The rest of a layer


# Rows that go through one threadgroup of a hyper connection's kernels. Their registers don't grow
# with them, but its shared memory does
_MIXED_AT_ONCE: Final = 16


def mix(
    site: Qwen4GatedResidual,
    streams: mx.array,
    pending: tuple[mx.array, mx.array] | None = None,
) -> tuple[mx.array, mx.array, mx.array]:
    """`site.mix`: a block's input, the streams, and the gates for the block's output"""
    rows = streams.shape[1]
    if rows == 1:
        return site.mix(streams, pending)

    def some(at: int, step: int) -> tuple[mx.array, mx.array, mx.array]:
        part = streams[:, at : at + step]
        before = pending and (
            pending[0][:, at : at + step],
            pending[1][:, at : at + step],
        )
        if step == 1:
            return site.mix(part, before)
        mixed, kept, gates = hyper_connection.mix(
            part,
            before,
            site.hc_count,
            site.hc_norm.weight,
            site.hc_norm.eps,
            site.input_mix_weight_down,
            site.input_mix_weight_up,
            site.block_inject_weight,
        )
        assert gates is not None
        return mixed, kept, gates

    step = _MIXED_AT_ONCE if site._fused(streams[:, :1]) else 1
    if rows <= step:
        return some(0, rows)
    parts = [some(at, step) for at in range(0, rows, step)]
    mixed, kept, gates = (
        mx.concatenate(list(it), axis=1) for it in zip(*parts, strict=True)
    )
    return mixed, kept, gates


def mix_down(site: Qwen4GatedResidual, streams: mx.array) -> mx.array:
    """What the LM head gets: `site(streams)` behind the last layer"""
    if streams.shape[1] == 1:
        return cast(mx.array, site(streams))
    normed = site.hc_norm(streams)
    activate, mix_streams, _ = qwen4_moe._qwen4_hyper_pointwise(
        site.hc_count, site.hidden_size
    )
    down = activate(project(site.input_mix_weight_down, normed))
    return mix_streams(project(site.input_mix_weight_up, down), normed)


# The best K experts of each row in the order in which argpartition has them (the best one last, and
# of two that are as good the later one), their weights as mx.softmax(.., precise=True) computes
# them, and who shares an expert with whom: for each pair of a row and an expert, how many pairs
# have this expert, from this one on, and which. 0 if another one has it before
_ROUTE: Final = """
    constexpr int PER = E / 32;
    const int lane = thread_index_in_simdgroup;
    const int row = simdgroup_index_in_threadgroup;
    const device T* mine = gates + row * E;
    float v[PER];
    for (int i = 0; i < PER; i++) {
      v[i] = float(mine[lane + 32 * i]);
    }
    float value[K];
    int which[K];
    for (int k = K - 1; k >= 0; k--) {
      float best = -INFINITY;
      int at = -1;
      for (int i = 0; i < PER; i++) {
        if (v[i] >= best) {
          best = v[i];
          at = lane + 32 * i;
        }
      }
      value[k] = simd_max(best);
      which[k] = simd_max(best == value[k] ? at : -1);
      for (int i = 0; i < PER; i++) {
        v[i] = lane + 32 * i == which[k] ? -INFINITY : v[i];
      }
    }
    float total = 0;
    for (int k = 0; k < K; k += 4) {
      float some = 0;
      for (int j = k; j < k + 4; j++) {
        value[j] = metal::fast::exp(value[j] - value[K - 1]);
        some += value[j];
      }
      total += some;
    }
    const float norm = 1 / total;
    threadgroup int picked[ROWS * K];
    if (lane < K) {
      const int p = row * K + lane;
      picked[p] = which[lane];
      chosen[p] = which[lane];
      scores[p] = T(value[lane] * norm);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane < K) {
      const int p = row * K + lane;
      device short* out = shares + p * (ROWS + 1);
      int n = 0;
      bool is_first = true;
      for (int q = 0; q < ROWS * K; q++) {
        if (picked[q] == picked[p]) {
          is_first = is_first && q >= p;
          if (q >= p) {
            out[1 + n++] = q;
          }
        }
      }
      out[0] = is_first ? n : 0;
    }
"""

# One or two projections of the experts, for all pairs. Those with the same expert are computed
# together, so that it is read once
_EXPERTS: Final = """
    const device short* mine = shares + threadgroup_position_in_grid.x * (ROWS + 1);
    const int count = mine[0];
    const int blocks = outs / 8;
    const bool is_b = int(threadgroup_position_in_grid.y) >= blocks;
    const int first = (threadgroup_position_in_grid.y - (is_b ? blocks : 0)) * 8 + simdgroup_index_in_threadgroup * RESULTS;
    if (count == 0) {
      return;
    }
    const size_t expert = chosen[threadgroup_position_in_grid.x];
    const size_t rows_before = expert * outs;
    const device uint8_t* weights = (const device uint8_t*)(is_b ? wb : wa) + rows_before * ins;
    const device T* s = (is_b ? sb : sa) + rows_before * (ins / GROUP);
    const device T* b = (is_b ? bb : ba) + rows_before * (ins / GROUP);
    device T* to_y = y + (is_b ? (size_t)ROWS * K * outs : 0);
    for (int at = 0; at < count; at += 4) {
      int from[4], to[4];
      const int n = min(4, count - at);
      for (int m = 0; m < n; m++) {
        to[m] = mine[1 + at + m];
        from[m] = to[m] / PAIRS_PER_INPUT;
      }
      const int lane = thread_index_in_simdgroup;
      switch (n) {
        case 1:
          multiply<1, RESULTS, GROUP>(weights, s, b, x, to_y, from, to, ins, outs, first, lane);
          break;
        case 2:
          multiply<2, RESULTS, GROUP>(weights, s, b, x, to_y, from, to, ins, outs, first, lane);
          break;
        case 3:
          multiply<3, RESULTS, GROUP>(weights, s, b, x, to_y, from, to, ins, outs, first, lane);
          break;
        default:
          multiply<4, RESULTS, GROUP>(weights, s, b, x, to_y, from, to, ins, outs, first, lane);
      }
    }
"""


@lru_cache(maxsize=1)
def _route_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="exo_route",
        input_names=["gates"],
        output_names=["chosen", "scores", "shares"],
        source=_ROUTE,
    )


@lru_cache(maxsize=1)
def _experts_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="exo_experts",
        input_names=[
            *("wa", "sa", "ba", "wb", "sb", "bb"),
            *("x", "chosen", "shares", "ins", "outs"),
        ],
        output_names=["y"],
        source=_EXPERTS,
        header=_MULTIPLY,
    )


_RESULTS = 2


def _multiply_experts(
    nets: Sequence[Any], x: mx.array, chosen: mx.array, shares: mx.array
) -> mx.array:
    """[projections, pairs, outs] for x [pairs or rows, ins]"""
    pairs, k = chosen.size, chosen.shape[-1]
    outs, ins = int(nets[0].weight.shape[1]), x.shape[-1]
    a, b = nets[0], nets[-1]
    return cast(
        mx.array,
        _experts_kernel()(
            inputs=[
                *(a.weight, a.scales, a.biases),
                *(b.weight, b.scales, b.biases),
                *(x, chosen, shares, ins, outs),
            ],
            template=[
                ("T", x.dtype),
                ("GROUP", a.group_size),
                ("ROWS", pairs // k),
                ("K", k),
                ("PAIRS_PER_INPUT", pairs // x.shape[0]),
                ("RESULTS", _RESULTS),
            ],
            grid=(32 * pairs, 8 // _RESULTS * len(nets) * (outs // 8), 1),
            threadgroup=(32, 8 // _RESULTS, 1),
            output_shapes=[(len(nets), pairs, outs)],
            output_dtypes=[x.dtype],
        )[0],
    )


def _routes(block: Qwen4SparseMoeBlock, x: mx.array) -> bool:
    """Whether the kernels fit this block"""
    nets = [block.switch_mlp[name] for name in ("gate_proj", "up_proj", "down_proj")]
    return (
        _on_gpu()
        and x.dtype == mx.bfloat16
        and block.norm_topk_prob
        and x.shape[1] <= 32
        and block.num_experts % 32 == 0
        and block.top_k % 4 == 0
        and block.top_k <= 32
        and all(
            getattr(net, "bits", None) == 8
            and net.mode == "affine"
            and net.group_size == nets[0].group_size
            and "bias" not in net
            and net.scales.dtype == mx.bfloat16
            and net.weight.shape[2] * 4 % 256 == 0
            and net.weight.shape[1] % 8 == 0
            for net in nets
        )
    )


def _switch(block: Qwen4SparseMoeBlock, x: mx.array) -> tuple[mx.array, mx.array]:
    """The outputs [1, rows, k, size] of each row's experts, and their weights [1, rows, k]"""
    rows, k = x.shape[1], block.top_k
    gates, net = project(block.gate, x), block.switch_mlp
    if _routes(block, x):
        chosen, scores, shares = _route_kernel()(
            inputs=[gates[0]],
            template=[
                ("T", x.dtype),
                ("E", block.num_experts),
                ("K", k),
                ("ROWS", rows),
            ],
            grid=(32 * rows, 1, 1),
            threadgroup=(32 * rows, 1, 1),
            output_shapes=[(rows, k), (rows, k), (rows * k, rows + 1)],
            output_dtypes=[mx.uint32, x.dtype, mx.int16],
        )
        both = _multiply_experts([net.gate_proj, net.up_proj], x[0], chosen, shares)
        y = _multiply_experts([net.down_proj], swiglu(both[0], both[1]), chosen, shares)
        return y.reshape(1, rows, k, -1), scores[None]
    chosen = mx.argpartition(gates, kth=-k, axis=-1)[..., -k:]
    if block.norm_topk_prob:
        scores = mx.take_along_axis(gates, chosen, axis=-1)
        scores = mx.softmax(scores, axis=-1, precise=True)
    else:
        scores = mx.softmax(gates, axis=-1, precise=True)
        scores = mx.take_along_axis(scores, chosen, axis=-1)
    return cast(mx.array, net(x, chosen)), scores


def experts(block: Qwen4SparseMoeBlock, x: mx.array) -> mx.array:
    y, scores = _switch(block, x)
    shared = block.shared_expert
    shared_y = project(
        shared.down_proj,
        swiglu(project(shared.gate_proj, x), project(shared.up_proj, x)),
    )
    shared_y = qwen4_moe._shared_scaled(shared_y, project(block.shared_expert_gate, x))
    return mx.addmm(shared_y[..., None, :], scores[..., None, :], y).squeeze(-2)


@final
@dataclass
class Pass:
    """What has been computed and isn't in the caches yet, or may have to go again"""

    layout: Layout
    caches: Sequence[Any]
    kept: list[list[_Kept]] = field(default_factory=list)

    def settle(self, taken: Sequence[int]) -> None:
        """So many rows of each reply stand, at least one"""
        for cache, those in zip(self.caches, self.kept, strict=True):
            for it in those:
                it.settle(cache, taken)

    def extract(self, reply: int, taken: int) -> list[Any]:
        """The caches of one reply after so many of its rows, before `settle`"""
        found: list[Any] = []
        for cache, those in zip(self.caches, self.kept, strict=True):
            one = cache
            for it in those:
                one = it.extract(one, reply, taken)
            found.append(one)
        return found


def run_layers(
    layers: Sequence[Qwen4DecoderLayer],
    hidden: mx.array,
    tokens: Sequence[Sequence[int]],
    caches: Sequence[Any],
    *,
    marks: Sequence[int] = (),
    waits: bool = False,
) -> tuple[mx.array, Pass, list[mx.array]]:
    """The hidden state [1, rows, streams * size] behind these layers. `tokens`: each reply's new
    ones, whose rows `hidden` has. The GPU gets what there is after each of the layers `marks` while
    Python builds the next ones; or, with `waits`, later: these parts are returned, too."""
    layout = Layout(tuple(len(it) for it in tokens))
    done = Pass(layout, caches)
    parts: list[mx.array] = []
    for index, (layer, cache) in enumerate(zip(layers, caches, strict=True)):
        kept: list[_Kept] = []
        ngrams = None
        if "ple" in layer:
            added, ngrams = _ngrams(layer.ple, hidden, tokens, layout, cache)
            hidden = hidden + added
        mixed, streams, gates = mix(layer.attn_hyper_connection, hidden)
        if layer.is_linear:
            branch, linear = _linear_attention(layer.linear_attn, mixed, layout, cache)
            kept.append(linear)
        else:
            branch = attention(layer.self_attn, mixed, layout, cache.rows)
            kept.append(_KeptSparse(layout))
        if ngrams is not None:
            kept.append(ngrams)
        done.kept.append(kept)
        mixed, streams, gates = mix(
            layer.mlp_hyper_connection, streams, (branch, gates)
        )
        hidden = qwen4_moe._inject(streams, experts(layer.mlp, mixed), gates)
        if index in marks:
            parts.append(hidden)
            if not waits:
                mx.async_eval(hidden)
    return hidden, done, parts
