"""Decoder-only causal language models (Llama, Qwen, Mistral, Gemma 3).

Example:
    >>> import jax.numpy as jnp
    >>> from eqx_zoo import CausalLM
    >>> model = CausalLM.from_pretrained("Qwen/Qwen3-0.6B")
    >>> logits, _ = model(jnp.array([785, 6722, 315, 9625, 374]))
"""

import json
import os
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
from huggingface_hub import snapshot_download
from jaxtyping import Array, Bool, DTypeLike, Float, Int, PRNGKeyArray

from eqx_zoo._loading import (
    config_with_dtype,
    load_safetensors,
    refuse_adapters,
    save_safetensors,
)
from eqx_zoo.layers import (
    Attention,
    Cache,
    GatedDeltaNet,
    GeGLU,
    KVCache,
    RMSNorm,
    SparseMoE,
    SwiGLU,
    causal_mask,
    scale_embedding,
)
from eqx_zoo.models.causal_lm.config import CHECKPOINT_LAYOUTS, TEXT_ONLY_ARCHITECTURES, Config


def attention_masks(
    config: Config,
    query_slots: Int[Array, " seq"],
    key_slots: Int[Array, " keys"],
    key_valid: Bool[Array, " keys"] | None = None,
) -> tuple[Bool[Array, "seq keys"], Bool[Array, "seq keys"] | None]:
    """The attention masks a decoder's layers need.

    Args:
        config: Model hyperparameters.
        query_slots: Slot of each query token.
        key_slots: Slot of each key.
        key_valid: Optional; keys marked `False`, e.g. padding, are masked out.

    Returns:
        The mask for most layers, and the mask for `"sliding_attention"` layers, or `None`
        when there are none. A model with a window on every layer, such as Mistral, has it
        in the first mask. A model that mixes sliding-window and full attention, such as
        Gemma 3, has full causal attention in the first and the windowed mask in the second.
    """
    if "sliding_attention" in config.layer_types:
        return (
            causal_mask(query_slots, key_slots, key_valid),
            causal_mask(query_slots, key_slots, key_valid, window=config.sliding_window),
        )
    return causal_mask(query_slots, key_slots, key_valid, window=config.sliding_window), None


class DecoderLayer(eqx.Module):
    """Pre-norm transformer block: a token mixer, then an MLP, each with a residual connection.

    The token mixer is attention, or Gated DeltaNet linear attention in hybrid models such as
    Qwen3.5; the other is `None`, so parameter names match the checkpoint's.

    With `Config.sandwich_norm` (Gemma 3) each sub-block's output is also normalised before
    its residual connection, and the MLP is normalised on its input by a norm of its own:
    `x + post_attention_layernorm(attn(input_layernorm(x)))`, then
    `h + post_feedforward_layernorm(mlp(pre_feedforward_layernorm(h)))`. There
    `post_attention_layernorm` acts on the attention output, where in the other models it is the
    norm applied before the MLP.

    Attributes:
        input_layernorm: Norm applied before the token mixer.
        self_attn: Grouped-query attention, or `None` in a Gated DeltaNet layer.
        linear_attn: Gated DeltaNet, or `None` in an attention layer.
        post_attention_layernorm: Norm applied before the MLP (named as in Hugging Face), or
            after the token mixer with sandwich norms.
        mlp: Feed-forward block: a SwiGLU or GeGLU, or a sparse mixture of SwiGLU experts.
        pre_feedforward_layernorm: Norm applied before the MLP, with sandwich norms; else `None`.
        post_feedforward_layernorm: Norm applied after the MLP, with sandwich norms; else `None`.
    """

    input_layernorm: RMSNorm
    self_attn: Attention | None
    linear_attn: GatedDeltaNet | None
    post_attention_layernorm: RMSNorm
    mlp: SwiGLU | GeGLU | SparseMoE
    pre_feedforward_layernorm: RMSNorm | None
    post_feedforward_layernorm: RMSNorm | None

    def __init__(
        self,
        config: Config,
        *,
        moe: bool = False,
        linear_attention: bool = False,
        sliding: bool = False,
        key: PRNGKeyArray,
        dtype: DTypeLike = jnp.float32,
    ):
        """Create a randomly initialised layer.

        Args:
            config: Model hyperparameters.
            moe: Whether the feed-forward block is a mixture of experts.
            linear_attention: Whether the token mixer is Gated DeltaNet rather than attention.
            sliding: Whether this is a sliding-window attention layer, which uses the local
                RoPE base when the model has one (Gemma 3).
            key: PRNG key for parameter initialisation.
            dtype: Parameter dtype.
        """
        attn_key, mlp_key = jax.random.split(key)
        eps, zero_centered = config.rms_norm_eps, config.zero_centered_norm
        self.input_layernorm = RMSNorm(
            config.hidden_size, eps=eps, dtype=dtype, zero_centered=zero_centered
        )
        if linear_attention:
            self.self_attn = None
            self.linear_attn = GatedDeltaNet(
                config.hidden_size,
                num_k_heads=config.linear_num_key_heads,
                num_v_heads=config.linear_num_value_heads,
                k_dim=config.linear_key_head_dim,
                v_dim=config.linear_value_head_dim,
                conv_kernel=config.linear_conv_kernel_dim,
                eps=eps,
                key=attn_key,
                dtype=dtype,
            )
        else:
            self.linear_attn = None
            self.self_attn = Attention(
                config.hidden_size,
                num_heads=config.num_attention_heads,
                num_kv_heads=config.num_key_value_heads,
                head_dim=config.head_dim,
                rope_theta=config.rope_local_theta
                if sliding and config.rope_local_theta is not None
                else config.rope_theta,
                rope_scaling=config.rope_scaling,
                eps=eps,
                qkv_bias=config.attention_bias,
                qk_norm=config.qk_norm,
                rotary_dim=config.rotary_dim,
                output_gate=config.attn_output_gate,
                zero_centered_norm=zero_centered,
                scale=None
                if config.query_pre_attn_scalar is None
                else config.query_pre_attn_scalar**-0.5,
                key=attn_key,
                dtype=dtype,
            )
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=eps, dtype=dtype, zero_centered=zero_centered
        )
        if moe:
            self.mlp = SparseMoE(
                config.hidden_size,
                config.moe_intermediate_size,
                num_experts=config.num_experts,
                num_experts_per_tok=config.num_experts_per_tok,
                norm_topk_prob=config.norm_topk_prob,
                key=mlp_key,
                dtype=dtype,
            )
        else:
            gated = GeGLU if config.hidden_act == "gelu_pytorch_tanh" else SwiGLU
            self.mlp = gated(config.hidden_size, config.intermediate_size, key=mlp_key, dtype=dtype)
        # Norms only the sandwich arrangement has don't exist, as parameters, in other models.
        sandwich = lambda: RMSNorm(  # noqa: E731
            config.hidden_size, eps=eps, dtype=dtype, zero_centered=zero_centered
        )
        self.pre_feedforward_layernorm = sandwich() if config.sandwich_norm else None
        self.post_feedforward_layernorm = sandwich() if config.sandwich_norm else None

    def __call__(
        self,
        x: Float[Array, "seq dim"],
        positions: Int[Array, " seq"],
        mask: Bool[Array, "seq keys"],
        cache=None,
        cache_index: Int[Array, ""] | None = None,
        valid: Bool[Array, " seq"] | None = None,
    ):
        """Apply the layer to a sequence.

        Args:
            x: Residual stream for each token.
            positions: Position of each token, used for the rotary embedding.
            mask: Attention mask; see `Attention`.
            cache: This layer's key/value cache or Gated DeltaNet state, or `None`.
            cache_index: Cache slot for the first token; required with an attention cache.
            valid: `True` for real tokens; Gated DeltaNet zeroes padding. Defaults to all real.

        Returns:
            The updated residual stream, and the updated cache or state (`None` for an
            attention layer without a cache).
        """
        h = self.input_layernorm(x)
        if self.linear_attn is not None:
            mixed, cache = self.linear_attn(h, cache, valid)
        else:
            mixed, cache = self.self_attn(h, positions, mask, cache, cache_index)
        if self.pre_feedforward_layernorm is None or self.post_feedforward_layernorm is None:
            x = x + mixed
            h = self.post_attention_layernorm(x)
        else:
            x = x + self.post_attention_layernorm(mixed)
            h = self.pre_feedforward_layernorm(x)
        # A gated MLP acts on one token, so it is vmapped; the MoE routes the whole sequence.
        out = self.mlp(h) if isinstance(self.mlp, SparseMoE) else jax.vmap(self.mlp)(h)
        if self.post_feedforward_layernorm is not None:
            out = self.post_feedforward_layernorm(out)
        return x + out, cache


class DecoderModel(eqx.Module):
    """Decoder stack: token embedding, decoder layers and a final norm.

    Attributes:
        embed_tokens: Token embedding table.
        layers: Decoder layers, applied in order.
        norm: Final RMSNorm.
        pad_token_id: Id of the padding token, whose embedding is never trained, or `None`.
        scale_embeddings: Whether embeddings are multiplied by `sqrt(hidden_size)` (Gemma 3).
        sliding_layers: Whether each layer is a sliding-window attention layer in a model that
            mixes them with full attention; those layers take the sliding mask.
    """

    embed_tokens: eqx.nn.Embedding
    layers: list[DecoderLayer]
    norm: RMSNorm
    pad_token_id: int | None = eqx.field(static=True)
    scale_embeddings: bool = eqx.field(static=True)
    sliding_layers: tuple[bool, ...] = eqx.field(static=True)

    def __init__(self, config: Config, *, key: PRNGKeyArray, dtype: DTypeLike = jnp.float32):
        """Create a randomly initialised decoder stack.

        Args:
            config: Model hyperparameters.
            key: PRNG key for parameter initialisation.
            dtype: Parameter dtype.
        """
        embed_key, *layer_keys = jax.random.split(key, config.num_hidden_layers + 1)
        self.embed_tokens = eqx.nn.Embedding(
            config.vocab_size, config.hidden_size, key=embed_key, dtype=dtype
        )
        layer_types = config.layer_types or ("full_attention",) * config.num_hidden_layers
        self.sliding_layers = tuple(kind == "sliding_attention" for kind in layer_types)
        self.layers = [
            DecoderLayer(
                config,
                moe=i in config.moe_layers,
                linear_attention=layer_types[i] == "linear_attention",
                sliding=self.sliding_layers[i],
                key=k,
                dtype=dtype,
            )
            for i, k in enumerate(layer_keys)
        ]
        self.norm = RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
            dtype=dtype,
            zero_centered=config.zero_centered_norm,
        )
        self.pad_token_id = config.pad_token_id
        self.scale_embeddings = config.scale_embeddings

    def __call__(
        self,
        input_ids: Int[Array, " seq"],
        positions: Int[Array, " seq"],
        mask: Bool[Array, "seq keys"],
        caches: list | None = None,
        cache_index: Int[Array, ""] | None = None,
        valid: Bool[Array, " seq"] | None = None,
        sliding_mask: Bool[Array, "seq keys"] | None = None,
    ) -> tuple[Float[Array, "seq dim"], list | None]:
        """Compute final hidden states.

        Args:
            input_ids: Token ids.
            positions: Position of each token, used for the rotary embedding.
            mask: Attention mask; see `Attention`. Used by every layer except sliding-window
                ones in a model that has both kinds (see `attention_masks`).
            caches: One key/value cache per layer, or `None`.
            cache_index: Cache slot for the first token; required with caches.
            valid: True for real tokens, passed to Gated DeltaNet layers. Defaults to all real.
            sliding_mask: Attention mask of the sliding-window layers of a model that mixes
                them with full-attention layers; required for such a model.

        Raises:
            ValueError: If the model has sliding-window layers and no `sliding_mask` is given.

        Returns:
            Normalised hidden states for each token, and the updated caches (or `None`).
        """
        x = self.embed_tokens.weight[input_ids]
        if self.pad_token_id is not None:
            # As with PyTorch's `padding_idx`: the padding token's embedding is used as is but
            # never trained through the lookup, so no gradient reaches it from here.
            is_pad = (input_ids == self.pad_token_id)[:, None]
            x = jnp.where(is_pad, jax.lax.stop_gradient(x), x)
        if self.scale_embeddings:
            x = scale_embedding(x)
        if any(self.sliding_layers) and sliding_mask is None:
            raise ValueError("this model has sliding-window layers: pass a sliding_mask")
        masks = [sliding_mask if sliding else mask for sliding in self.sliding_layers]
        if caches is None:
            for layer, layer_mask in zip(self.layers, masks, strict=True):
                x, _ = layer(x, positions, layer_mask, valid=valid)
            return self.norm(x), None

        new_caches = []
        for layer, layer_mask, cache in zip(self.layers, masks, caches, strict=True):
            x, cache = layer(x, positions, layer_mask, cache, cache_index, valid)
            new_caches.append(cache)
        return self.norm(x), new_caches


class CausalLM(eqx.Module):
    """Decoder-only language model with a vocabulary projection head.

    Attributes:
        model: The decoder stack.
        lm_head: Output projection, or `None` when tied to the token embedding.
        config: Model hyperparameters.
        hf_config: The checkpoint's `config.json` text, kept for `save_pretrained`, or `None`
            for a model that wasn't loaded with `from_pretrained`.
    """

    model: DecoderModel
    lm_head: eqx.nn.Linear | None
    config: Config = eqx.field(static=True)
    hf_config: str | None = eqx.field(static=True)

    def __init__(
        self,
        config: Config,
        *,
        hf_config: str | None = None,
        key: PRNGKeyArray,
        dtype: DTypeLike = jnp.float32,
    ):
        """Create a randomly initialised model.

        Args:
            config: Model hyperparameters.
            hf_config: The checkpoint's config.json text, or None.
            key: PRNG key for parameter initialisation.
            dtype: Parameter dtype.
        """
        model_key, head_key = jax.random.split(key)
        self.model = DecoderModel(config, key=model_key, dtype=dtype)
        if config.tie_word_embeddings:
            self.lm_head = None
        else:
            self.lm_head = eqx.nn.Linear(
                config.hidden_size, config.vocab_size, use_bias=False, key=head_key, dtype=dtype
            )
        self.config = config
        self.hf_config = hf_config

    def __call__(
        self,
        input_ids: Int[Array, " seq"],
        cache: Cache | None = None,
        attention_mask: Bool[Array, " seq"] | Int[Array, " seq"] | None = None,
        last_only: bool = False,
    ) -> tuple[Float[Array, "seq vocab"], Cache | None]:
        """Compute next-token logits, optionally continuing from a cache.

        Args:
            input_ids: Token ids.
            cache: State from earlier calls, created with `init_cache`, or `None`.
            attention_mask: `1` or `True` for real tokens and `0` or `False` for padding, as
                produced by tokenizers. Padding is ignored by attention and does not advance
                positions; the logits at padding tokens are unspecified. Defaults to all real.
            last_only: Compute logits only for the last position, as generation needs for a
                prompt. Saves the output head's cost for every other position, which for large
                vocabularies is a substantial share of the forward pass.

        Returns:
            Unnormalised next-token logits for each position, and the updated cache (or
            `None` if no cache was given).
        """
        seq = input_ids.shape[0]
        if attention_mask is None:
            valid = jnp.ones(seq, dtype=bool)
        else:
            valid = attention_mask.astype(bool)

        if cache is None:
            slots = jnp.arange(seq)
            positions = jnp.maximum(jnp.cumsum(valid) - 1, 0)
            mask, sliding_mask = attention_masks(self.config, slots, slots, valid)
            hidden, layer_caches = self.model(
                input_ids, positions, mask, valid=valid, sliding_mask=sliding_mask
            )
        else:
            slots = cache.length + jnp.arange(seq)
            positions = jnp.maximum(cache.valid.sum() + jnp.cumsum(valid) - 1, 0)
            key_valid = jax.lax.dynamic_update_slice(cache.valid, valid, (cache.length,))
            mask, sliding_mask = attention_masks(
                self.config, slots, jnp.arange(key_valid.shape[0]), key_valid
            )
            hidden, layer_caches = self.model(
                input_ids,
                positions,
                mask,
                cache.layers,
                cache_index=cache.length,
                valid=valid,
                sliding_mask=sliding_mask,
            )

        if last_only:
            hidden = hidden[-1:]

        if self.lm_head is None:
            logits = hidden @ self.model.embed_tokens.weight.T
        else:
            logits = jax.vmap(self.lm_head)(hidden)

        if cache is not None:
            cache = Cache(layers=layer_caches, length=cache.length + seq, valid=key_valid)
        return logits, cache

    def init_cache(self, max_len: int) -> Cache:
        """Allocate an empty key/value cache.

        Args:
            max_len: Maximum total number of tokens (prompt plus generated) it can hold.

        Returns:
            An empty cache in the model's parameter dtype.
        """
        c = self.config
        dtype = self.model.embed_tokens.weight.dtype
        layers = [
            layer.linear_attn.init_state()
            if layer.linear_attn is not None
            else KVCache.empty(max_len, c.num_key_value_heads, c.head_dim, dtype)
            for layer in self.model.layers
        ]
        return Cache(
            layers=layers,
            length=jnp.array(0, dtype=jnp.int32),
            valid=jnp.zeros(max_len, dtype=bool),
        )

    @classmethod
    def from_pretrained(
        cls,
        repo_id: str | os.PathLike[str],
        *,
        dtype: DTypeLike = jnp.float32,
        revision: str | None = None,
    ) -> "CausalLM":
        """Load a pretrained checkpoint from the Hugging Face Hub or a local directory.

        The architecture is read from the checkpoint's `config.json`; see `Config.from_hf`
        for the supported architectures.

        Args:
            repo_id: Hub repository, e.g. `"Qwen/Qwen3-0.6B"`, or a local directory
                containing `config.json` and safetensors files. An existing directory takes
                precedence over a Hub repository of the same name.
            dtype: Dtype to cast the parameters to.
            revision: Optional git revision of a Hub repository; ignored for directories.

        Returns:
            The model with pretrained weights.
        """
        if Path(repo_id).is_dir():
            path = Path(repo_id)
        else:
            path = Path(
                snapshot_download(
                    str(repo_id),
                    revision=revision,
                    allow_patterns=["config.json", "*.safetensors"],
                )
            )
        hf_config = (path / "config.json").read_text()
        config = Config.from_hf(json.loads(hf_config))
        skeleton = eqx.filter_eval_shape(
            cls, config, hf_config=hf_config, key=jax.random.key(0), dtype=dtype
        )
        ignore = ["lm_head.weight"] if config.tie_word_embeddings else []
        stacked = [f"model.layers.{i}.mlp.experts" for i in config.moe_layers]
        prefixes, ignore_prefixes = CHECKPOINT_LAYOUTS.get(config.architecture, ({}, ()))
        return load_safetensors(
            skeleton,
            sorted(path.glob("*.safetensors")),
            ignore=ignore,
            stacked=stacked,
            prefixes=prefixes,
            ignore_prefixes=ignore_prefixes,
        )

    def save_pretrained(self, directory: str | os.PathLike[str]) -> None:
        """Save in Hugging Face format, as `config.json` and `model.safetensors`.

         Writes back the `config.json` the model was loaded with, with its dtype set to that
         of the saved parameters, so Hugging Face Transformers loads it like the original.

        A multimodal checkpoint, such as Qwen3.5's, is saved as its text-only language model
        (for example `Qwen3_5ForCausalLM`), since only the language model is loaded.

        Args:
             directory: Destination directory; created if needed.

        Raises:
             ValueError: If the model has a LoRA adapter (merge it with `eqx_zoo.lora.merge`),
                 or wasn't loaded with `from_pretrained`, so there is no original
                 `config.json` to write back.
        """
        refuse_adapters(self)
        if self.hf_config is None:
            raise ValueError(
                "only models loaded with from_pretrained can be saved: there is no original "
                "config.json to write back"
            )
        hf_config = self.hf_config
        text_only = TEXT_ONLY_ARCHITECTURES.get(self.config.architecture)
        if text_only is not None:
            # Only the language model is loaded, so save it as a text-only checkpoint: its
            # weights are already named as that architecture expects.
            outer = json.loads(hf_config)
            text = outer["text_config"]
            hf_config = json.dumps(
                text
                | {
                    "architectures": [text_only],
                    "tie_word_embeddings": text.get(
                        "tie_word_embeddings", outer.get("tie_word_embeddings", False)
                    ),
                }
            )
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        (path / "config.json").write_text(
            config_with_dtype(hf_config, self.model.embed_tokens.weight.dtype)
        )
        stacked = [f"model.layers.{i}.mlp.experts" for i in self.config.moe_layers]
        save_safetensors(self, path / "model.safetensors", stacked=stacked)
