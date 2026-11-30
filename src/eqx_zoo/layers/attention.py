"""Grouped-query attention and its key/value cache."""

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Bool, DTypeLike, Float, Int, PRNGKeyArray

from eqx_zoo.layers._common import linear
from eqx_zoo.layers.norm import RMSNorm
from eqx_zoo.layers.rope import Llama3RopeScaling, apply_rope, rope_cos_sin


class KVCache(eqx.Module):
    """Preallocated key/value buffers for one attention layer.

    Attributes:
        k: Cached keys, after normalisation and RoPE.
        v: Cached values.
    """

    k: Float[Array, "max_len kv_heads head_dim"]
    v: Float[Array, "max_len kv_heads head_dim"]

    @classmethod
    def empty(cls, max_len: int, num_kv_heads: int, head_dim: int, dtype: DTypeLike) -> "KVCache":
        """Allocate a zero-filled cache.

        Args:
            max_len: Number of token slots.
            num_kv_heads: Number of key/value heads.
            head_dim: Per-head dimension.
            dtype: Buffer dtype.

        Returns:
            An empty cache.
        """
        shape = (max_len, num_kv_heads, head_dim)
        return cls(k=jnp.zeros(shape, dtype=dtype), v=jnp.zeros(shape, dtype=dtype))

    def update(
        self,
        k: Float[Array, "seq kv_heads head_dim"],
        v: Float[Array, "seq kv_heads head_dim"],
        start: Int[Array, ""],
    ) -> "KVCache":
        """Write new keys and values into consecutive slots.

        Writes past the end are not checked: JAX clamps out-of-range indices, so the
        caller must allocate enough slots.

        Args:
            k: New keys.
            v: New values.
            start: Slot at which to write the first new token.

        Returns:
            The updated cache.
        """
        return KVCache(
            k=jax.lax.dynamic_update_slice_in_dim(self.k, k.astype(self.k.dtype), start, axis=0),
            v=jax.lax.dynamic_update_slice_in_dim(self.v, v.astype(self.v.dtype), start, axis=0),
        )


class Cache(eqx.Module):
    """Per-layer caches for a decoder, and which slots hold real tokens.

    Attributes:
        layers: One entry per decoder layer: a `KVCache` for an attention layer, or a
            `DeltaNetState` for a Gated DeltaNet layer.
        length: Number of slots written so far, i.e. the slot of the next token.
        valid: Whether each slot holds a real token rather than padding.
    """

    layers: list
    length: Int[Array, ""]
    valid: Bool[Array, " max_len"]


def causal_mask(
    query_slots: Int[Array, " seq"],
    key_slots: Int[Array, " keys"],
    key_valid: Bool[Array, " keys"] | None = None,
    *,
    window: int | None = None,
) -> Bool[Array, "seq keys"]:
    """Mask allowing each query to attend to keys in the same or earlier slots.

    Args:
        query_slots: Slot of each query token.
        key_slots: Slot of each key.
        key_valid: Optional; keys marked `False`, e.g. padding, are masked out.
        window: Optional sliding window: a query attends to at most the `window` latest
            slots, itself included (`query - window < key <= query`). The window counts
            slots, as in Transformers. With left padding, counting slots and counting
            positions select the same real keys, so the distinction only matters for
            padding between real tokens, which isn't supported.

    Returns:
        `True` where a query may attend to a key.
    """
    mask = key_slots[None, :] <= query_slots[:, None]
    if window is not None:
        mask &= key_slots[None, :] > query_slots[:, None] - window
    return mask if key_valid is None else mask & key_valid[None, :]


def dot_product_attention(
    q: Float[Array, "q heads head_dim"],
    k: Float[Array, "k heads head_dim"],
    v: Float[Array, "k heads head_dim"],
    mask: Bool[Array, "q k"],
    *,
    softmax_dtype: DTypeLike = jnp.float32,
    scale: float | None = None,
) -> Float[Array, "q heads head_dim"]:
    """Scaled dot-product attention with a boolean mask, the softmax computed in float32.

    Args:
        q: Queries.
        k: Keys, with the same number of heads as `q`.
        v: Values, with the same number of heads as `q`.
        mask: `True` where a query may attend to a key.
        softmax_dtype: Dtype of the softmax. Decoders' references compute it in float32
            whatever the input dtype; encoders' use the input dtype, at least float32.
        scale: Factor applied to the query-key scores; `head_dim ** -0.5` by default.

    Returns:
        The attention output for each query.
    """
    scale = q.shape[-1] ** -0.5 if scale is None else scale
    scores = jnp.einsum("qhd,khd->hqk", q, k) * scale
    scores = jnp.where(mask[None], scores, jnp.finfo(scores.dtype).min)
    probs = jax.nn.softmax(scores.astype(softmax_dtype), axis=-1).astype(v.dtype)
    return jnp.einsum("hqk,khd->qhd", probs, v)


class Attention(eqx.Module):
    """Causal grouped-query attention with RoPE, optional per-head q/k norm and q/k/v bias.

    Each key/value head is shared by `num_heads // num_kv_heads` consecutive query heads.
    When enabled, queries and keys are normalised per head before the rotary embedding.

    Attributes:
        q_proj: Query projection to `num_heads * head_dim`.
        k_proj: Key projection to `num_kv_heads * head_dim`.
        v_proj: Value projection to `num_kv_heads * head_dim`.
        o_proj: Output projection back to the model dimension.
        q_norm: RMSNorm applied to each query head, or `None` if disabled.
        k_norm: RMSNorm applied to each key head, or `None` if disabled.
        num_heads: Number of query heads.
        num_kv_heads: Number of key/value heads.
        head_dim: Per-head dimension.
        rope_theta: RoPE base frequency.
        rope_scaling: RoPE frequency scaling, or `None`.
        rotary_dim: Number of leading dimensions of each head that RoPE rotates.
        output_gate: Whether `q_proj` also produces a gate, applied to the attention output
            through a sigmoid (Qwen3.5).
        scale: Factor applied to the query-key scores, or `None` for `head_dim ** -0.5`.
    """

    q_proj: eqx.nn.Linear
    k_proj: eqx.nn.Linear
    v_proj: eqx.nn.Linear
    o_proj: eqx.nn.Linear
    q_norm: RMSNorm | None
    k_norm: RMSNorm | None
    num_heads: int = eqx.field(static=True)
    num_kv_heads: int = eqx.field(static=True)
    head_dim: int = eqx.field(static=True)
    rope_theta: float = eqx.field(static=True)
    rope_scaling: Llama3RopeScaling | None = eqx.field(static=True)
    rotary_dim: int = eqx.field(static=True)
    output_gate: bool = eqx.field(static=True)
    scale: float | None = eqx.field(static=True)

    def __init__(
        self,
        dim: int,
        *,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        rope_theta: float,
        rope_scaling: Llama3RopeScaling | None = None,
        eps: float = 1e-6,
        qkv_bias: bool = False,
        qk_norm: bool = False,
        rotary_dim: int | None = None,
        output_gate: bool = False,
        zero_centered_norm: bool = False,
        scale: float | None = None,
        key: PRNGKeyArray,
        dtype: DTypeLike = jnp.float32,
    ):
        """Grouped-query attention with RoPE, optional per-head q/k norm and q/k/v bias.

        Args:
            dim: Model (input and output) dimension.
            num_heads: Number of query heads.
            num_kv_heads: Number of key/value heads; must divide `num_heads`.
            head_dim: Per-head dimension; independent of `dim // num_heads`.
            rope_theta: RoPE base frequency.
            rope_scaling: Optional Llama 3 RoPE frequency scaling.
            eps: Epsilon for the query/key RMSNorms.
            qkv_bias: Whether the query, key and value projections have a bias.
            qk_norm: Whether to apply RMSNorm to each query and key head.
            rotary_dim: Leading dimensions of each head to rotate; all of them by default.
            output_gate: Whether `q_proj` also produces a per-head output gate (Qwen3.5).
            zero_centered_norm: Whether the query/key norms are zero-centred (Qwen3.5).
            scale: Factor applied to the query-key scores, e.g. `query_pre_attn_scalar ** -0.5`
                in Gemma 3; `head_dim ** -0.5` by default.
            key: PRNG key for parameter initialisation.
            dtype: Parameter dtype.

        Raises:
            ValueError: If `num_kv_heads` does not divide `num_heads`.
        """
        if num_heads % num_kv_heads:
            raise ValueError("num_heads must be divisible by num_kv_heads")
        q_key, k_key, v_key, o_key = jax.random.split(key, 4)
        q_dim, kv_dim = num_heads * head_dim, num_kv_heads * head_dim
        self.q_proj = linear(
            dim, q_dim * (2 if output_gate else 1), key=q_key, dtype=dtype, bias=qkv_bias
        )
        self.k_proj = linear(dim, kv_dim, key=k_key, dtype=dtype, bias=qkv_bias)
        self.v_proj = linear(dim, kv_dim, key=v_key, dtype=dtype, bias=qkv_bias)
        self.o_proj = linear(q_dim, dim, key=o_key, dtype=dtype)
        norm = lambda: RMSNorm(head_dim, eps=eps, dtype=dtype, zero_centered=zero_centered_norm)  # noqa: E731
        self.q_norm = norm() if qk_norm else None
        self.k_norm = norm() if qk_norm else None
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.rope_theta = rope_theta
        self.rope_scaling = rope_scaling
        self.rotary_dim = head_dim if rotary_dim is None else rotary_dim
        self.output_gate = output_gate
        self.scale = scale

    def __call__(
        self,
        x: Float[Array, "seq dim"],
        positions: Int[Array, " seq"],
        mask: Bool[Array, "seq keys"],
        cache: KVCache | None = None,
        cache_index: Int[Array, ""] | None = None,
    ) -> tuple[Float[Array, "seq dim"], KVCache | None]:
        """Attend over a sequence, optionally continuing from a cache.

        Args:
            x: Hidden states for each new token.
            positions: Position of each new token, used for the rotary embedding.
            mask: `True` where a new token may attend to a key. Keys are the tokens in `x`
                without a cache, or every cache slot with one.
            cache: Keys and values of earlier tokens, or `None` to attend only within `x`.
            cache_index: Cache slot for the first new token; required with a cache.

        Returns:
            The attention output for each new token (before the residual connection), and
            the updated cache, or `None` if no cache was given.
        """
        seq = x.shape[0]
        q = jax.vmap(self.q_proj)(x)
        if self.output_gate:
            # Each head's projection is [query, gate], interleaved per head as in the reference.
            q = q.reshape(seq, self.num_heads, 2 * self.head_dim)
            q, gate = q[..., : self.head_dim], q[..., self.head_dim :]
            gate = gate.reshape(seq, self.num_heads * self.head_dim)
        else:
            q = q.reshape(seq, self.num_heads, self.head_dim)
        k = jax.vmap(self.k_proj)(x).reshape(seq, self.num_kv_heads, self.head_dim)
        v = jax.vmap(self.v_proj)(x).reshape(seq, self.num_kv_heads, self.head_dim)

        if self.q_norm is not None and self.k_norm is not None:
            q, k = self.q_norm(q), self.k_norm(k)
        r = self.rotary_dim
        cos, sin = rope_cos_sin(positions, r, self.rope_theta, self.rope_scaling)
        if r == self.head_dim:
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        else:
            q = jnp.concatenate([apply_rope(q[..., :r], cos, sin), q[..., r:]], axis=-1)
            k = jnp.concatenate([apply_rope(k[..., :r], cos, sin), k[..., r:]], axis=-1)

        if cache is not None:
            if cache_index is None:
                raise ValueError("cache_index is required when a cache is given")
            cache = cache.update(k, v, cache_index)
            k, v = cache.k, cache.v

        groups = self.num_heads // self.num_kv_heads
        k = jnp.repeat(k, groups, axis=1)
        v = jnp.repeat(v, groups, axis=1)

        out = dot_product_attention(q, k, v, mask, scale=self.scale).reshape(
            seq, self.num_heads * self.head_dim
        )
        if self.output_gate:
            out = out * jax.nn.sigmoid(gate)
        return jax.vmap(self.o_proj)(out), cache
