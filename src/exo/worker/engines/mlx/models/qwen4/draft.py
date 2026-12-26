# pyright: reportPrivateUsage=false, reportUnknownMemberType=false, reportAny=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false
"""Qwen4's own draft head: it guesses the next tokens, which the model then checks beside the one it
has written (adurham fork). It is one more layer, `mtp.*` in the model's own checkpoint.

From the hidden state of the model's last layer at a token, and the token after it, it guesses the
one after that; for the next guess it takes its own hidden state in place of the model's. It has a
sparse attention of its own, whose rows are such pairs: one for each token of the prompt and of the
reply. Reading a pair takes a fraction of a layer, since nobody needs what comes out of it.

What it guesses changes how fast a reply is written, never what is in it, so nothing here has to be
exact, and a reply for which some rows are missing (an old cached prompt) only gets worse guesses.

Its rows belong to a prompt as those of the model do: they have to come along when it is cached,
cut, or continued by another chat. So the cache of the model's last sparse layer carries them
(`LastCache.draft`)."""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Self, cast, final

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from mlx_lm.models.qwen4_exp_mtp import (  # pyright: ignore[reportMissingImports]
    ModelArgs,
    Qwen4ExpMTPDraftModel,
)
from mlx_lm.models.qwen4_moe import Model as Qwen4MoeModel
from mlx_lm.models.qwen4_moe import Qwen4GatedResidual, _gated_output, _inject
from mlx_lm.models.qwen4_qsa import (  # pyright: ignore[reportMissingImports]
    QSAKVCache,
    select_rows,
)

from exo.worker.engines.mlx.models.qwen4 import rows
from exo.worker.engines.mlx.models.qwen4.rows import Layout

_PREFIX: Final = "mtp."
# It guesses only among the first so many tokens of the vocabulary, and the last ones, which are
# marks such as the end of a turn. The LM head is the largest matrix of all (half a GB), and to read
# all of it takes longer than the draft head itself. The vocabulary's tokens are in the order in
# which its tokenizer was trained: these are the common ones
_COMMON: Final = 65_536
_MARKS: Final = 512


@final
class DraftRows(QSAKVCache):
    """The rows of the draft head's attention, for one reply: of each token but the first one"""

    def __init__(self) -> None:
        super().__init__()
        # The model's hidden state [1, 1, size] at the last token of each part of the prompt, and
        # how many rows there were then. The next token makes a row of it. Prompts are cut where a
        # part ended (what the linear attention had there is kept), and go on from there
        self.ends: tuple[tuple[int, mx.array], ...] = ()

    @property
    def open(self) -> mx.array | None:
        """The hidden state at the last token, whose row waits for the next one"""
        return next((it for rows, it in self.ends if rows == self.offset), None)

    def end(self, hidden: mx.array) -> None:
        """All tokens but the last one have a row. `hidden`: of that one"""
        before = (it for it in self.ends if it[0] < self.offset)
        self.ends = (*before, (self.offset, mx.contiguous(hidden)))

    def trim(self, n: int) -> int:
        n = super().trim(n)
        self.ends = tuple(it for it in self.ends if it[0] <= self.offset)
        return n

    def arrays(self) -> list[mx.array]:
        """What has been written last hangs on these"""
        return self.history.arrays() + [it for _, it in self.ends[-1:]]

    @property
    def nbytes(self) -> int:
        return super().nbytes + sum(it.nbytes for _, it in self.ends)


@final
class LastCache(QSAKVCache):
    """The cache of the model's last sparse layer, which brings the draft head's rows along"""

    def __init__(self) -> None:
        super().__init__()
        self.draft = DraftRows()

    def share(self) -> Self:
        other = cast(Self, super().share())
        other.draft = cast(DraftRows, self.draft.share())
        return other

    def assign(self, other: QSAKVCache) -> None:
        super().assign(other)
        self.draft = cast(DraftRows, cast(LastCache, other).draft.share())

    def trim(self, n: int) -> int:
        n = super().trim(n)
        if self.offset:
            self.draft.trim(n)
        else:
            self.draft = DraftRows()
        return n

    @property
    def nbytes(self) -> int:
        return super().nbytes + self.draft.nbytes

    def to_quantized(self, group_size: int = 64, bits: int = 4) -> QSAKVCache:
        raise NotImplementedError("a quantized cache has no rows of the draft head")


def _part(linear: nn.Module, start: int, stop: int) -> nn.Module:
    """Some rows of a projection's outputs, without a copy"""
    if not isinstance(linear, nn.QuantizedLinear):
        part = nn.Linear(1, 1, bias=False)
        part.weight = linear["weight"][start:stop]
        return part
    part = nn.QuantizedLinear(64, 1, bias=False, group_size=64, bits=8)
    part.group_size, part.bits, part.mode = (
        linear.group_size,
        linear.bits,
        linear.mode,
    )
    for name in ("weight", "scales", "biases"):
        part[name] = linear[name][start:stop]
    return part


@final
@dataclass(frozen=True)
class News:
    """What a reply has got since its last draft: hidden states [1, rows, size] of the model, and
    the token after each. The last of these is the one behind which to guess."""

    cache: DraftRows
    hidden: mx.array
    tokens: Sequence[int]


# Keys and values of one reply, [1, heads, rows, size]
type _KeysAndValues = tuple[mx.array, mx.array]


@final
class DraftHead:
    def __init__(self, head: Qwen4ExpMTPDraftModel, model: Qwen4MoeModel) -> None:
        self._head = head
        self._embed: nn.Module = model.model.embed_tokens
        lm_head = cast(nn.Module, model.language_model.lm_head)
        size = int(lm_head["weight"].shape[0])
        self._places = [(0, size)]
        if size > 2 * (_COMMON + _MARKS):
            self._places = [(0, _COMMON), (size - _MARKS, size)]
        self._parts = [_part(lm_head, *place) for place in self._places]

    def parameters(self) -> list[mx.array]:
        """Its own: the embeddings and the LM head are the model's"""
        leaves = cast(list[tuple[str, mx.array]], tree_flatten(self._head.parameters()))
        return [it for _, it in leaves]

    def _fuse(self, tokens: mx.array, hidden: mx.array) -> mx.array:
        """The pairs [1, rows] and [1, rows, size] as the layer's input"""
        return self._head.fuse_inputs(self._embed(tokens), hidden)

    def read(self, cache: DraftRows, hidden: mx.array, tokens: mx.array) -> None:
        """A part of a prompt: the model's hidden states [1, rows, size] at `tokens` [1, rows]"""
        behind, before = tokens[:, 1:], hidden[:, :-1]
        if (known := cache.open) is not None:
            behind, before = tokens, mx.concatenate([known, before], axis=1)
        if behind.shape[1]:
            self._append(cache, self._fuse(behind, before))
        cache.end(hidden[:, -1:])

    def complete(
        self, cache: DraftRows, hidden: mx.array, tokens: mx.array, last: mx.array
    ) -> None:
        """A reply is over: the pairs of `hidden` and `tokens` that nobody has guessed from, and
        the hidden state at the last token"""
        if tokens.shape[1]:
            self._append(cache, self._fuse(tokens, hidden))
        cache.end(last)

    def _append(self, cache: DraftRows, fused: mx.array) -> None:
        """Pairs that nobody guesses from: only the rows of the attention are made of them"""
        layer = self._head.layers[0]
        attn, count = layer.self_attn, fused.shape[1]
        x = _input_of(layer.attn_hyper_connection, fused)
        indexer, heads = attn.indexer, attn.num_key_value_heads
        keys = attn.k_norm(attn.k_proj(x).reshape(1, count, heads, -1))
        values = attn.v_proj(x).reshape(1, count, heads, -1)
        raw = indexer.index_qk_proj(x).reshape(
            1, count, indexer.n_heads + indexer.kv_heads, indexer.head_dim
        )[:, :, indexer.n_heads]
        cache.update_indexer(raw, None)
        cache.block_keys(indexer.compress_ratio, indexer._pool)
        keys = attn.rotary_emb.rotate(keys.transpose(0, 2, 1, 3), cache.offset)
        cache.append(keys, values.transpose(0, 2, 1, 3))

    def guess(self, news: Sequence[News], count: int) -> tuple[mx.array, mx.array]:
        """The next `count` tokens of each reply [replies, count], and how likely the head finds
        each of them"""
        layout = Layout(tuple(len(it.tokens) for it in news))
        caches = [it.cache for it in news]
        tokens = mx.array([[token for it in news for token in it.tokens]])
        hidden = mx.concatenate([it.hidden for it in news], axis=1)
        chosen: list[mx.array] = []
        likely: list[mx.array] = []
        # Of each reply the rows of the guesses in this round
        own: list[_KeysAndValues | None] = [None] * len(caches)
        for n in range(count):
            fused = self._fuse(tokens, hidden)
            hidden = self._layer(fused, caches, own if n else layout)
            best, chance = self._choose(hidden)
            if n + 1 < count:
                # The GPU makes this one while Python builds the next
                mx.async_eval(best, chance, hidden)
            chosen.append(best)
            likely.append(chance)
            tokens = best[None]
        return mx.stack(chosen, axis=1), mx.stack(likely, axis=1)

    def _layer(
        self,
        x: mx.array,
        caches: Sequence[DraftRows],
        what: Layout | list[_KeysAndValues | None],
    ) -> mx.array:
        """The hidden state [1, replies, size] at the last row of each reply. `what`: which rows are
        whose, of those that stay; or the rows of the guesses before this one"""
        layer = self._head.layers[0]
        mixed, streams, gates = rows.mix(layer.attn_hyper_connection, x)
        if isinstance(what, Layout):
            branch = rows.attention(
                layer.self_attn, mixed, what, caches, only_lasts=True
            )
            if what.rows > len(caches):
                lasts = mx.array(what.lasts())
                streams, gates = streams[:, lasts], gates[:, lasts]
        else:
            branch = self._attend_beside(mixed, caches, what)
        mixed, streams, gates = rows.mix(
            layer.mlp_hyper_connection, streams, (branch, gates)
        )
        return _inject(streams, rows.experts(layer.mlp, mixed), gates)

    def _attend_beside(
        self,
        x: mx.array,
        caches: Sequence[DraftRows],
        own: list[_KeysAndValues | None],
    ) -> mx.array:
        """The attention for a further guess of each reply, [1, replies, size]: it reads what is in
        `caches`, and the guesses before it, which it joins (`own`).

        These rows are thrown away after the round. In the cache they would cost a copy of all its
        rows each time: MLX writes into a buffer in place only if no work on the GPU still reads it,
        and the guess before does. At 200,000 tokens that was 0.9 GB and 4 ms a round."""
        net = self._head.layers[0].self_attn
        indexer, count = net.indexer, len(caches)
        heads, kv_heads = net.num_attention_heads, net.num_key_value_heads
        before = 0 if own[0] is None else own[0][0].shape[2]
        places = [cache.offset + before for cache in caches]
        at = places[0] if count == 1 else mx.array(places, dtype=mx.int32)

        def rotated(parts: mx.array) -> mx.array:
            """[1, replies, heads, size] as [replies, heads, 1, size]"""
            return net.rotary_emb.rotate(parts.transpose(1, 2, 0, 3), at)

        queries, gate = mx.split(
            rows.project(net.q_proj, x).reshape(1, count, heads, -1), 2, axis=-1
        )
        queries = rotated(net.q_norm(queries))
        keys = rows.project(net.k_proj, x).reshape(1, count, kv_heads, -1)
        keys = rotated(net.k_norm(keys))
        values = rows.project(net.v_proj, x).reshape(1, count, kv_heads, -1)
        values = values.transpose(1, 2, 0, 3)
        asked = rows.project(indexer.index_qk_proj, x).reshape(
            1, count, indexer.n_heads + indexer.kv_heads, indexer.head_dim
        )[:, :, : indexer.n_heads]
        asked = rotated(indexer.q_layernorm(asked))

        outs: list[mx.array] = []
        for n, cache in enumerate(caches):
            one = slice(n, n + 1)
            mine = (keys[one], values[one])
            if (known := own[n]) is not None:
                mine = _joined(known, mine)
            own[n] = mine
            # The rows of a block that isn't complete yet are always among these
            found = select_rows(
                asked[one],
                cache.history.pooled,
                cache.offset - 1,
                ratio=indexer.compress_ratio,
                topk=indexer.block_topk,
            )
            theirs = (
                cache.keys_and_values() if found is None else cache.take(found.rows)
            )
            outs.append(
                mx.fast.scaled_dot_product_attention(
                    queries[one], *_joined(theirs, mine), scale=net.scale
                )
            )
        out = outs[0] if count == 1 else mx.concatenate(outs, axis=0)
        out = out.transpose(2, 0, 1, 3).reshape(1, count, -1)
        out = _gated_output(out, gate.reshape(1, count, -1))
        return rows.project(net.o_proj, out)

    def _choose(self, hidden: mx.array) -> tuple[mx.array, mx.array]:
        final = rows.mix_down(self._head.hyper_connection_mixer, hidden)
        logits = mx.concatenate(
            [rows.project(part, final)[0] for part in self._parts], axis=-1
        ).astype(mx.float32)
        best = mx.argmax(logits, axis=-1)
        chance = mx.exp(
            mx.take_along_axis(logits, best[:, None], axis=-1)[:, 0]
            - mx.logsumexp(logits, axis=-1)
        )
        if len(self._places) > 1:
            (_, common), (marks, _) = self._places
            best = mx.where(best < common, best, best + (marks - common))
        return best, chance


def _joined(some: _KeysAndValues, more: _KeysAndValues) -> _KeysAndValues:
    return (
        mx.concatenate([some[0], more[0]], axis=2),
        mx.concatenate([some[1], more[1]], axis=2),
    )


def _input_of(site: Qwen4GatedResidual, streams: mx.array) -> mx.array:
    """A block's input, for many rows"""
    return cast(mx.array, site.mix(streams)[0])


def load(directory: Path, model: Qwen4MoeModel) -> DraftHead | None:
    """The head that comes with the model's own checkpoint, if there is one. Its weights are read
    only when they are used, or evaluated."""
    index = directory / "model.safetensors.index.json"
    if not index.exists():
        return None
    files = cast(dict[str, str], json.loads(index.read_text())["weight_map"])
    names = [name for name in files if name.startswith(_PREFIX)]
    if not names:
        return None
    weights: dict[str, mx.array] = {}
    for file in sorted({files[name] for name in names}):
        there = cast(dict[str, mx.array], mx.load(str(directory / file)))
        weights |= {name: it for name, it in there.items() if name.startswith(_PREFIX)}
    config = cast(dict[str, Any], json.loads((directory / "config.json").read_text()))
    return DraftHead(_built(config, weights), model)


def _built(
    config: dict[str, Any], weights: dict[str, mx.array]
) -> Qwen4ExpMTPDraftModel:
    head = Qwen4ExpMTPDraftModel(ModelArgs.from_dict(config))
    weights = head.sanitize(weights)
    how = cast(
        dict[str, Any], config.get("quantization") or config.get("quantization_config")
    )
    if how:
        common = {
            name: how[name] for name in ("group_size", "bits", "mode") if name in how
        }

        def quantized(path: str, module: nn.Module) -> bool | dict[str, Any]:
            if not hasattr(module, "to_quantized") or f"{path}.scales" not in weights:
                return False
            return cast(dict[str, Any], how.get(_PREFIX + path, common))

        nn.quantize(head, class_predicate=quantized)
    head.load_weights(list(weights.items()), strict=True)
    head.eval()
    return head
