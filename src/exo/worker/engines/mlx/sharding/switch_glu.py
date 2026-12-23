"""Switch-GLU experts with gate and up fused into one dispatch (tensor parallelism of the
MiniMax models and, with EXO_DSV4_MOE_FUSED_GATE_UP=1, of DeepSeek V4)."""

from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx.nn.layers.activations import silu
from mlx_lm.layers.moe import _gather_sort, _scatter_unsort

# mlx-lm's switch_layers helpers are private and untyped; aliased here so
# FusedSwitchGLU can use them without pyright complaining per use site.
_silu_any: Any = silu
_gather_sort_any: Any = _gather_sort
_scatter_unsort_any: Any = _scatter_unsort


class FusedSwitchGLU(nn.Module):
    """Drop-in SwitchGLU replacement that fuses gate_proj + up_proj into a
    single `mx.gather_qmm` dispatch.

    mlx-lm's stock SwitchGLU runs two `gather_qmm`s for gate and up (+ one
    for down). At MiniMax's 62 decoder layers that's 62 extra dispatches per
    decode token — each with ~100-200 µs of dispatch+sync overhead on the
    live cluster. Concatenating gate and up weights along the output axis
    lets a single `gather_qmm` produce both halves simultaneously; we split
    after, apply SwiGLU, then run down_proj unchanged.

    Uses `__class__ = FusedSwitchGLU` rebind (preserves all attributes of
    the pre-quantized/post-sharded SwitchGLU instance — we only override
    `__call__`).
    """

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:  # type: ignore[override]
        self_any: Any = self

        x = mx.expand_dims(x, (-2, -3))
        do_sort = indices.size >= 64
        idx: Any = indices
        inv_order: Any = None
        if do_sort:
            x, idx, inv_order = _gather_sort_any(x, indices)

        gu: Any = mx.gather_qmm(
            x,
            self_any._fused_w_gu,
            self_any._fused_s_gu,
            self_any._fused_b_gu,
            rhs_indices=idx,
            transpose=True,
            group_size=self_any._fused_group_size,
            bits=self_any._fused_bits,
            mode=self_any._fused_mode,
            sorted_indices=do_sort,
        )
        n: int = self_any._fused_n_inter
        x_gate = gu[..., :n]
        x_up = gu[..., n:]
        x = _silu_any(x_gate) * x_up

        x = self_any.down_proj(x, idx, sorted_indices=do_sort)
        if do_sort:
            x = _scatter_unsort_any(x, inv_order, indices.shape)
        return x.squeeze(-2)


def install_fused_gate_up(switch_mlp: nn.Module) -> None:
    """Pre-concatenate gate_proj + up_proj weights on `switch_mlp` for a
    single gather_qmm at forward time. Rebinds the instance to
    :class:`FusedSwitchGLU` so its `__call__` uses the fused path.

    Called after tensor-parallel sharding of gate_proj/up_proj — so the
    output-dim axis is already `intermediate_size / N` per rank. Concat is
    along that (local) output axis.
    """
    sm: Any = switch_mlp
    gp: Any = sm.gate_proj
    up: Any = sm.up_proj
    gp_bits = getattr(gp, "bits", None)
    up_bits = getattr(up, "bits", None)
    gp_group = getattr(gp, "group_size", None)
    up_group = getattr(up, "group_size", None)
    assert gp_bits is not None and gp_bits == up_bits, (
        f"gate/up bits mismatch: {gp_bits} vs {up_bits}"
    )
    assert gp_group is not None and gp_group == up_group, (
        f"gate/up group_size mismatch: {gp_group} vs {up_group}"
    )
    gp_mode = getattr(gp, "mode", "affine")
    up_mode = getattr(up, "mode", "affine")
    assert gp_mode == up_mode, f"gate/up mode mismatch: {gp_mode} vs {up_mode}"

    gp_w: mx.array = gp["weight"]
    gp_s: mx.array = gp["scales"]
    up_w: mx.array = up["weight"]
    up_s: mx.array = up["scales"]
    gp_b = gp.get("biases") if hasattr(gp, "get") else getattr(gp, "biases", None)
    up_b = up.get("biases") if hasattr(up, "get") else getattr(up, "biases", None)

    # Concat along output-dim axis (axis=1 of (num_experts, out_local, in_packed)).
    fused_w: mx.array = mx.concatenate([gp_w, up_w], axis=1)
    fused_s: mx.array = mx.concatenate([gp_s, up_s], axis=1)
    fused_b: mx.array | None = (
        mx.concatenate([gp_b, up_b], axis=1)
        if gp_b is not None and up_b is not None
        else None
    )
    mx.eval(fused_w, fused_s)
    if fused_b is not None:
        mx.eval(fused_b)

    sm._fused_w_gu = fused_w
    sm._fused_s_gu = fused_s
    sm._fused_b_gu = fused_b
    sm._fused_n_inter = int(gp_w.shape[1])
    sm._fused_group_size = int(gp_group)
    sm._fused_bits = int(gp_bits)
    sm._fused_mode = gp_mode

    # Free the now-redundant originals. Without this, gate_proj +
    # up_proj + fused together triples the MoE weight memory footprint
    # and blows the cluster per-node budget (OOM on MiniMax). After the
    # __class__ rebind below, FusedSwitchGLU only references
    # self.down_proj; gate_proj / up_proj are dead weight.
    sm.gate_proj = nn.Module()
    sm.up_proj = nn.Module()

    switch_mlp.__class__ = FusedSwitchGLU
