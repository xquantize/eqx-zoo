"""Model configuration, translated from Hugging Face `config.json` files."""

import dataclasses
from typing import Any

from eqx_zoo.layers import Llama3RopeScaling

# Attention features implied by each architecture rather than stated in `config.json`.
_ARCHITECTURES: dict[str, dict[str, Any]] = {
    "LlamaForCausalLM": {"attention_bias": False, "qk_norm": False},
    # Mistral: Llama-style attention, plus a sliding window in some checkpoints (see below).
    "MistralForCausalLM": {"attention_bias": False, "qk_norm": False, "sliding_window": True},
    "Qwen2ForCausalLM": {"attention_bias": True, "qk_norm": False},
    "Qwen3ForCausalLM": {"attention_bias": False, "qk_norm": True},
    # Qwen3.5: hybrid Gated DeltaNet / attention layers. The multimodal checkpoints keep the
    # language model's settings in `text_config`.
    "Qwen3_5ForCausalLM": {"attention_bias": False, "qk_norm": True, "hybrid": True},
    "Qwen3_5ForConditionalGeneration": {"attention_bias": False, "qk_norm": True, "hybrid": True},
    "Qwen3MoeForCausalLM": {"attention_bias": False, "qk_norm": True},
    # Gemma 3 (text): sandwich norms, alternating sliding-window and full attention with their
    # own RoPE bases, GELU, a scaled embedding. Its settings are read by `_gemma3_settings`.
    "Gemma3ForCausalLM": {"attention_bias": False, "qk_norm": True, "gemma3": True},
}

# The layer types of Gemma 3's attention, as Transformers names them, which also key its
# per-layer-type `rope_parameters`.
_ATTENTION_TYPES = frozenset({"full_attention", "sliding_attention"})


# Decoders saved without a language-model head, as embedding models often are, use their
# base-model architecture names; they share the settings of the full models.
_ARCHITECTURES |= {
    "LlamaModel": _ARCHITECTURES["LlamaForCausalLM"],
    "Qwen2Model": _ARCHITECTURES["Qwen2ForCausalLM"],
    "Qwen3Model": _ARCHITECTURES["Qwen3ForCausalLM"],
}


# Checkpoints whose language model is stored under another prefix, next to weights eqx-zoo
# doesn't use: (our prefix -> checkpoint prefix, checkpoint prefixes to ignore).
CHECKPOINT_LAYOUTS: dict[str, tuple[dict[str, str], tuple[str, ...]]] = {
    "Qwen3_5ForConditionalGeneration": (
        {"model.": "model.language_model."},
        ("model.visual.", "mtp."),  # the vision encoder, and multi-token prediction
    ),
}

# The text-only architecture that a multimodal checkpoint's language model is saved as.
TEXT_ONLY_ARCHITECTURES: dict[str, str] = {
    "Qwen3_5ForConditionalGeneration": "Qwen3_5ForCausalLM",
}


@dataclasses.dataclass(frozen=True)
class Config:
    """Hyperparameters of a decoder-only language model.

    Field names follow Hugging Face conventions. Build one from a checkpoint's
    `config.json` with `Config.from_hf`.

    Attributes:
        architecture: Hugging Face architecture name, e.g. `"Qwen3ForCausalLM"`.
        vocab_size: Number of tokens in the vocabulary.
        hidden_size: Model (residual stream) dimension.
        intermediate_size: Inner dimension of each MLP.
        num_hidden_layers: Number of decoder layers.
        num_attention_heads: Number of query heads.
        num_key_value_heads: Number of key/value heads.
        head_dim: Per-head dimension.
        rms_norm_eps: Epsilon for every RMSNorm.
        rope_theta: RoPE base frequency.
        tie_word_embeddings: Whether the output head reuses the embedding matrix.
        attention_bias: Whether the query, key and value projections have a bias.
        qk_norm: Whether each query and key head is RMS-normalised.
        rope_scaling: RoPE frequency scaling, or None for standard RoPE.
        num_experts: Number of experts in each mixture-of-experts layer; 0 for dense models.
        num_experts_per_tok: Number of experts each token is routed to.
        moe_intermediate_size: Inner dimension of each expert's MLP.
        norm_topk_prob: Whether the selected experts' routing weights are renormalised to
            sum to one.
        moe_layers: Indices of the decoder layers that are mixture-of-experts; the others
            use a dense MLP.
        pad_token_id: Id of the padding token, whose embedding is never trained, or `None`.
        layer_types: Each layer's token mixer: `"linear_attention"` (Gated DeltaNet),
            `"full_attention"` or `"sliding_attention"` (attention within `sliding_window`).
            Empty means full attention everywhere, or, with a `sliding_window`, sliding-window
            attention everywhere (Mistral).
        linear_num_key_heads: Number of DeltaNet query/key heads.
        linear_num_value_heads: Number of DeltaNet value heads.
        linear_key_head_dim: DeltaNet query/key head dimension.
        linear_value_head_dim: DeltaNet value head dimension.
        linear_conv_kernel_dim: Length of DeltaNet's causal convolution.
        rotary_dim: Leading dimensions of each attention head that RoPE rotates, or `None`
            for all of them.
        attn_output_gate: Whether attention has a per-head sigmoid output gate.
        zero_centered_norm: Whether RMSNorms scale by `1 + weight`, as in Qwen3.5.
        sliding_window: Keys each query may attend to, counting itself, on sliding-window
            layers (every layer when `layer_types` is empty), or None for full causal attention.
        rope_local_theta: RoPE base frequency of `"sliding_attention"` layers (Gemma 3), whose
            `"full_attention"` layers use `rope_theta`; None when every layer uses `rope_theta`.
        query_pre_attn_scalar: Attention scores are scaled by this to the power -1/2 (Gemma 3),
            or by `head_dim` to the power -1/2 when None.
        hidden_act: The MLP's gate activation: `"silu"`, or `"gelu_pytorch_tanh"` (GELU with the
            tanh approximation, as in Gemma 3).
        scale_embeddings: Whether token embeddings are multiplied by `sqrt(hidden_size)`
            (Gemma 3).
        sandwich_norm: Whether each sub-block's output is normalised too before its residual
            connection, with the MLP also normalised on its input (Gemma 3): the layer then has
            four norms, and `post_attention_layernorm` acts on the attention output.
    """

    architecture: str
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rms_norm_eps: float
    rope_theta: float
    tie_word_embeddings: bool
    attention_bias: bool
    qk_norm: bool
    rope_scaling: Llama3RopeScaling | None
    num_experts: int = 0
    num_experts_per_tok: int = 0
    moe_intermediate_size: int = 0
    norm_topk_prob: bool = False
    moe_layers: tuple[int, ...] = ()
    pad_token_id: int | None = None
    layer_types: tuple[str, ...] = ()
    linear_num_key_heads: int = 0
    linear_num_value_heads: int = 0
    linear_key_head_dim: int = 0
    linear_value_head_dim: int = 0
    linear_conv_kernel_dim: int = 0
    rotary_dim: int | None = None
    attn_output_gate: bool = False
    zero_centered_norm: bool = False
    sliding_window: int | None = None
    rope_local_theta: float | None = None
    query_pre_attn_scalar: float | None = None
    hidden_act: str = "silu"
    scale_embeddings: bool = False
    sandwich_norm: bool = False

    @classmethod
    def from_hf(cls, config: dict[str, Any]) -> "Config":
        """Translate a parsed Hugging Face `config.json`.

        Args:
            config: The parsed JSON.

        Returns:
            The corresponding config.

        Raises:
            ValueError: If the architecture is not supported.
            NotImplementedError: If the checkpoint needs a feature not implemented yet.
        """
        architecture = (config.get("architectures") or ["<missing>"])[0]
        if architecture not in _ARCHITECTURES:
            supported = ", ".join(sorted(_ARCHITECTURES))
            raise ValueError(f"unsupported architecture {architecture!r}; supported: {supported}")
        features = _ARCHITECTURES[architecture]
        # Multimodal checkpoints keep the language model's settings in `text_config`.
        outer, config = config, config.get("text_config", config)

        gemma3 = bool(features.get("gemma3"))
        # RoPE settings live in `rope_scaling` (transformers 4.x) or `rope_parameters` (5.x).
        rope = config.get("rope_scaling") or config.get("rope_parameters") or {}
        if not gemma3 and set(rope) & _ATTENTION_TYPES:
            # Parameters keyed by layer type are read only by architectures that have them;
            # reading them as one flat dict would silently use the default RoPE.
            raise NotImplementedError(
                f"RoPE parameters per layer type are not supported for {architecture}"
            )
        rope_type = rope.get("rope_type", rope.get("type", "default"))
        if rope_type == "default" or gemma3:  # Gemma 3's are checked in `_gemma3_settings`
            rope_scaling = None
        elif rope_type == "llama3":
            rope_scaling = Llama3RopeScaling(
                factor=rope["factor"],
                low_freq_factor=rope["low_freq_factor"],
                high_freq_factor=rope["high_freq_factor"],
                original_max_position_embeddings=rope["original_max_position_embeddings"],
            )
        else:
            raise NotImplementedError(f"RoPE scaling type {rope_type!r} is not supported yet")
        if config.get("mlp_bias", False):
            raise NotImplementedError("MLP bias is not supported yet")
        if config.get("use_sliding_window", False):
            raise NotImplementedError("sliding-window attention is not supported yet")
        # Mistral's window is stored whatever the context length, as Transformers applies it
        # unconditionally. Mistral-7B v0.3 has none (`None`).
        sliding_window = config.get("sliding_window") if features.get("sliding_window") else None
        # Llama-style models name the activation `hidden_act`, Gemma `hidden_activation`; either
        # key must name the one this architecture's MLP computes.
        hidden_act = "gelu_pytorch_tanh" if gemma3 else "silu"
        for key in ("hidden_act", "hidden_activation"):
            if config.get(key) not in (None, hidden_act):
                raise NotImplementedError(
                    f"activation {config[key]!r} (`{key}`) is not supported for "
                    f"{architecture}; it computes {hidden_act!r}"
                )
        rope_theta = config.get("rope_theta", rope.get("rope_theta", 10_000.0))

        num_heads = config["num_attention_heads"]
        num_layers = config["num_hidden_layers"]
        # Saved as `num_experts` by transformers 4.x and `num_local_experts` by 5.x.
        num_experts = config.get("num_experts") or config.get("num_local_experts", 0)
        if num_experts:
            # A layer is mixture-of-experts unless listed in `mlp_only_layers`, and only
            # every `decoder_sparse_step`-th layer is; as in the Hugging Face implementation.
            step = config.get("decoder_sparse_step", 1)
            dense = set(config.get("mlp_only_layers", []))
            moe_layers = tuple(
                i for i in range(num_layers) if i not in dense and (i + 1) % step == 0
            )
        else:
            moe_layers = ()

        head_dim = config.get("head_dim") or config["hidden_size"] // num_heads
        factor = rope.get("partial_rotary_factor", config.get("partial_rotary_factor", 1.0))
        rotary_dim = None if factor == 1.0 else int(head_dim * factor)

        extra: dict[str, Any] = {}
        if gemma3:
            extra, rope_theta, sliding_window = _gemma3_settings(config)
        if features.get("hybrid"):
            layer_types = tuple(config["layer_types"])
            unknown = set(layer_types) - {"linear_attention", "full_attention"}
            if unknown:
                raise NotImplementedError(f"layer types {sorted(unknown)} are not supported")
            if not config.get("attn_output_gate", True):
                raise NotImplementedError(
                    "Qwen3.5 attention without an output gate is not supported"
                )
            extra = dict(
                layer_types=layer_types,
                linear_num_key_heads=config["linear_num_key_heads"],
                linear_num_value_heads=config["linear_num_value_heads"],
                linear_key_head_dim=config["linear_key_head_dim"],
                linear_value_head_dim=config["linear_value_head_dim"],
                linear_conv_kernel_dim=config["linear_conv_kernel_dim"],
                attn_output_gate=True,
                zero_centered_norm=True,
            )
        return cls(
            architecture=architecture,
            vocab_size=config["vocab_size"],
            hidden_size=config["hidden_size"],
            intermediate_size=config["intermediate_size"],
            num_hidden_layers=num_layers,
            num_attention_heads=num_heads,
            num_key_value_heads=config.get("num_key_value_heads", num_heads),
            head_dim=head_dim,
            rms_norm_eps=config["rms_norm_eps"],
            rope_theta=rope_theta,
            tie_word_embeddings=config.get(
                "tie_word_embeddings", outer.get("tie_word_embeddings", gemma3)
            ),
            attention_bias=config.get("attention_bias", features["attention_bias"]),
            qk_norm=features["qk_norm"],
            rope_scaling=rope_scaling,
            num_experts=num_experts,
            num_experts_per_tok=config.get("num_experts_per_tok", 0),
            moe_intermediate_size=config.get("moe_intermediate_size", 0),
            norm_topk_prob=config.get("norm_topk_prob", False),
            moe_layers=moe_layers,
            # Transformers' default pad id is 0 for Gemma 3 only.
            pad_token_id=config.get("pad_token_id", 0 if gemma3 else None),
            rotary_dim=rotary_dim,
            sliding_window=sliding_window,
            hidden_act=hidden_act,
            **extra,
        )


def _gemma3_settings(config: dict[str, Any]) -> tuple[dict[str, Any], float, int]:
    """Read the Gemma 3 settings that other architectures don't have, refusing unverified ones.

    Args:
        config: The parsed `config.json`, or its `text_config`.

    Returns:
        Config fields for Gemma 3, the global (full-attention) RoPE base, and the sliding window.

    Raises:
        ValueError: If the layer pattern or sliding window is invalid.
        NotImplementedError: If the checkpoint needs a feature not implemented yet.
    """
    for key in ("attn_logit_softcapping", "final_logit_softcapping"):
        if config.get(key) is not None:
            raise NotImplementedError(f"{key} is not supported yet")
    if config.get("use_bidirectional_attention", False):
        raise NotImplementedError("bidirectional attention is not supported yet")
    # Transformers' output projection has a bias too when `attention_bias` is set; ours doesn't.
    if config.get("attention_bias", False):
        raise NotImplementedError("attention bias is not supported for Gemma 3 yet")

    # RoPE: `rope_parameters` keyed by layer type (5.x), or `rope_theta` for full attention and
    # `rope_local_base_freq` for sliding-window attention (4.x), with `rope_scaling` for full
    # attention. Any scaling, or partial rotary embedding, is refused.
    params = config.get("rope_parameters") or {}
    if set(params) - _ATTENTION_TYPES:
        raise NotImplementedError(
            f"RoPE parameters {sorted(set(params) - _ATTENTION_TYPES)} outside the per-layer-type "
            "format are not supported for Gemma 3"
        )
    per_type = {kind: params.get(kind) or {} for kind in _ATTENTION_TYPES}
    for rope in (config.get("rope_scaling") or {}, *per_type.values()):
        rope_type = rope.get("rope_type", rope.get("type", "default"))
        if rope_type != "default":
            raise NotImplementedError(f"RoPE scaling type {rope_type!r} is not supported yet")
    for rope in (config, *per_type.values()):
        if rope.get("partial_rotary_factor", 1.0) != 1.0:
            raise NotImplementedError("partial rotary embeddings are not supported for Gemma 3")
    theta = per_type["full_attention"].get("rope_theta", config.get("rope_theta", 1_000_000.0))
    local_theta = per_type["sliding_attention"].get(
        "rope_theta", config.get("rope_local_base_freq", 10_000.0)
    )

    # Layer types: as listed, else every `sliding_window_pattern`-th layer is full attention,
    # as Transformers derives them (it defaults the pattern to 6, and never reads the
    # `_sliding_window_pattern` it writes next to an explicit list).
    num_layers = config["num_hidden_layers"]
    layer_types = config.get("layer_types")
    if layer_types is None:
        if "sliding_window_pattern" not in config and "_sliding_window_pattern" in config:
            raise ValueError(
                "config has `_sliding_window_pattern`, which Transformers ignores, but neither "
                "`layer_types` nor `sliding_window_pattern`: the layer pattern is ambiguous"
            )
        pattern = config.get("sliding_window_pattern", 6)
        if not isinstance(pattern, int) or pattern < 1:
            raise ValueError(f"sliding_window_pattern must be a positive integer, not {pattern!r}")
        layer_types = [
            "sliding_attention" if (i + 1) % pattern else "full_attention"
            for i in range(num_layers)
        ]
    layer_types = tuple(layer_types)
    if len(layer_types) != num_layers:
        raise ValueError(f"{len(layer_types)} layer types for {num_layers} layers")
    if unknown := set(layer_types) - _ATTENTION_TYPES:
        raise NotImplementedError(f"layer types {sorted(unknown)} are not supported")
    sliding_window = config.get("sliding_window", 4096)
    if "sliding_attention" in layer_types and not (
        isinstance(sliding_window, int) and sliding_window > 0
    ):
        raise ValueError(f"sliding_window must be a positive integer, not {sliding_window!r}")

    extra = dict(
        layer_types=layer_types,
        rope_local_theta=float(local_theta),
        query_pre_attn_scalar=float(config.get("query_pre_attn_scalar", 256)),
        scale_embeddings=True,
        sandwich_norm=True,
        zero_centered_norm=True,
    )
    return extra, float(theta), sliding_window
