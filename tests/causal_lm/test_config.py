"""Tests for translating Hugging Face configs."""

import dataclasses
import json

import pytest

from eqx_zoo import Config

QWEN3 = {
    "architectures": ["Qwen3ForCausalLM"],
    "vocab_size": 151936,
    "hidden_size": 1024,
    "intermediate_size": 3072,
    "num_hidden_layers": 28,
    "num_attention_heads": 16,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1_000_000,
    "tie_word_embeddings": True,
    "attention_bias": False,
}


def test_qwen3():
    config = Config.from_hf(QWEN3)
    assert config.qk_norm and not config.attention_bias
    assert config.head_dim == 128


def test_qwen2_defaults():
    qwen2 = {k: v for k, v in QWEN3.items() if k not in ("head_dim", "attention_bias")}
    config = Config.from_hf(qwen2 | {"architectures": ["Qwen2ForCausalLM"]})
    assert config.attention_bias and not config.qk_norm
    assert config.head_dim == 1024 // 16  # derived when not given explicitly


def test_rejects_unknown_architecture():
    with pytest.raises(ValueError, match="unsupported architecture"):
        Config.from_hf(QWEN3 | {"architectures": ["MysteryForCausalLM"]})


@pytest.mark.parametrize(
    "extra",
    [
        {"rope_scaling": {"rope_type": "yarn", "factor": 4.0}},
        {"use_sliding_window": True},
        {"hidden_act": "gelu"},
    ],
)
def test_rejects_unsupported_features(extra):
    with pytest.raises(NotImplementedError):
        Config.from_hf(QWEN3 | extra)


def test_llama3_rope_scaling():
    rope = {
        "rope_type": "llama3",
        "factor": 32.0,
        "low_freq_factor": 1.0,
        "high_freq_factor": 4.0,
        "original_max_position_embeddings": 8192,
    }
    config = Config.from_hf(QWEN3 | {"architectures": ["LlamaForCausalLM"], "rope_scaling": rope})
    assert config.rope_scaling is not None and config.rope_scaling.factor == 32.0
    assert not config.qk_norm and not config.attention_bias


def test_rejects_mlp_bias():
    with pytest.raises(NotImplementedError, match="MLP bias"):
        Config.from_hf(QWEN3 | {"mlp_bias": True})


QWEN3_MOE = QWEN3 | {
    "architectures": ["Qwen3MoeForCausalLM"],
    "num_experts": 128,
    "num_experts_per_tok": 8,
    "moe_intermediate_size": 768,
    "norm_topk_prob": True,
    "decoder_sparse_step": 1,
    "mlp_only_layers": [],
}


def test_qwen3_moe():
    config = Config.from_hf(QWEN3_MOE)
    assert (config.num_experts, config.num_experts_per_tok) == (128, 8)
    assert config.moe_intermediate_size == 768 and config.norm_topk_prob
    assert config.qk_norm and not config.attention_bias
    assert config.moe_layers == tuple(range(28))  # every layer is MoE


def test_moe_layer_selection():
    config = Config.from_hf(QWEN3_MOE | {"decoder_sparse_step": 2, "mlp_only_layers": [1]})
    # With a step of 2, layers 1, 3, 5, ... are MoE; layer 1 is then forced to be dense.
    assert config.moe_layers == tuple(i for i in range(28) if (i + 1) % 2 == 0 and i != 1)


def test_dense_configs_have_no_experts():
    config = Config.from_hf(QWEN3)
    assert config.num_experts == 0 and config.moe_layers == ()


@pytest.mark.parametrize("key", ["num_experts", "num_local_experts"])
def test_expert_count_under_either_name(key):
    moe = {k: v for k, v in QWEN3_MOE.items() if k != "num_experts"}
    config = Config.from_hf(moe | {key: 128})
    assert config.num_experts == 128 and config.moe_layers == tuple(range(28))


QWEN35_TEXT = {
    "hidden_size": 1024,
    "intermediate_size": 3584,
    "num_hidden_layers": 4,
    "num_attention_heads": 8,
    "num_key_value_heads": 2,
    "head_dim": 256,
    "rms_norm_eps": 1e-6,
    "vocab_size": 248320,
    "hidden_act": "silu",
    "attn_output_gate": True,
    "tie_word_embeddings": True,
    "layer_types": ["linear_attention"] * 3 + ["full_attention"],
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 16,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
    "linear_conv_kernel_dim": 4,
    "rope_parameters": {
        "rope_type": "default",
        "rope_theta": 10_000_000,
        "partial_rotary_factor": 0.25,
        "mrope_section": [11, 11, 10],
    },
}
QWEN35 = {
    "architectures": ["Qwen3_5ForConditionalGeneration"],
    "tie_word_embeddings": True,
    "text_config": QWEN35_TEXT,
    "vision_config": {"depth": 12},
}


def test_qwen35_nested_config():
    config = Config.from_hf(QWEN35)
    assert config.layer_types == ("linear_attention",) * 3 + ("full_attention",)
    assert (config.rotary_dim, config.attn_output_gate, config.zero_centered_norm) == (
        64,
        True,
        True,
    )
    assert (config.linear_num_value_heads, config.linear_key_head_dim) == (16, 128)
    assert config.rope_theta == 10_000_000 and config.tie_word_embeddings


def test_qwen35_text_only_config():
    flat = QWEN35_TEXT | {"architectures": ["Qwen3_5ForCausalLM"]}
    assert Config.from_hf(flat) == dataclasses.replace(
        Config.from_hf(QWEN35), architecture="Qwen3_5ForCausalLM"
    )


def test_qwen35_rejects_unknown_layer_type():
    bad = QWEN35 | {"text_config": QWEN35_TEXT | {"layer_types": ["sliding_attention"] * 4}}
    with pytest.raises(NotImplementedError, match="layer types"):
        Config.from_hf(bad)


def test_dense_configs_are_not_hybrid():
    config = Config.from_hf(QWEN3_MOE)
    assert config.layer_types == () and config.rotary_dim is None
    assert not config.zero_centered_norm


MISTRAL_V03 = {
    "architectures": ["MistralForCausalLM"],
    "hidden_size": 4096,
    "intermediate_size": 14336,
    "num_hidden_layers": 32,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "max_position_embeddings": 32768,
    "rms_norm_eps": 1e-5,
    "rope_theta": 1_000_000.0,
    "sliding_window": None,
    "tie_word_embeddings": False,
    "vocab_size": 32768,
}


def test_mistral():
    config = Config.from_hf(MISTRAL_V03)
    assert (config.head_dim, config.attention_bias, config.qk_norm) == (128, False, False)
    assert config.rope_theta == 1_000_000.0


def test_mistral_stores_an_effective_sliding_window():
    """Mistral-7B v0.1: a 4,096-token window in a 32,768-token context."""
    assert Config.from_hf(MISTRAL_V03 | {"sliding_window": 4096}).sliding_window == 4096


def test_mistral_stores_a_window_longer_than_the_context():
    """nano-mistral: Transformers applies the window whatever the context length."""
    config = Config.from_hf(MISTRAL_V03 | {"sliding_window": 4096, "max_position_embeddings": 2048})
    assert config.sliding_window == 4096


def test_mistral_without_a_window():
    assert Config.from_hf(MISTRAL_V03).sliding_window is None


def test_new_fields_default_to_nothing():
    """Models without Gemma 3's features keep the defaults that leave their computation alone."""
    config = Config.from_hf(QWEN3)
    assert config.rope_local_theta is None and config.query_pre_attn_scalar is None
    assert config.hidden_act == "silu"
    assert not config.scale_embeddings and not config.sandwich_norm
    assert config.layer_types == () and config.pad_token_id is None
    untied = {k: v for k, v in QWEN3.items() if k != "tie_word_embeddings"}
    assert not Config.from_hf(untied).tie_word_embeddings  # Transformers' default for these


@pytest.mark.parametrize("key", ["hidden_act", "hidden_activation"])
@pytest.mark.parametrize("activation", ["gelu", "gelu_pytorch_tanh", "relu"])
def test_unsupported_activation_under_either_key_is_refused(key, activation):
    """Llama-style models compute SiLU, whichever key a config states another activation under."""
    for architecture in ("LlamaForCausalLM", "Qwen3ForCausalLM"):
        with pytest.raises(NotImplementedError, match="activation"):
            Config.from_hf(QWEN3 | {"architectures": [architecture], key: activation})


def test_silu_is_accepted_under_either_key():
    assert Config.from_hf(QWEN3 | {"hidden_activation": "silu"}).hidden_act == "silu"
    assert Config.from_hf(QWEN3 | {"hidden_act": "silu"}).hidden_act == "silu"


PER_LAYER_TYPE_ROPE = {
    "sliding_attention": {"rope_type": "default", "rope_theta": 10_000.0},
    "full_attention": {"rope_type": "default", "rope_theta": 1_000_000.0},
}


@pytest.mark.parametrize("key", ["rope_parameters", "rope_scaling"])
@pytest.mark.parametrize("architecture", ["LlamaForCausalLM", "Qwen3ForCausalLM"])
def test_rope_per_layer_type_is_refused_where_not_expected(architecture, key):
    """Read as one flat dict it would have been taken for the default RoPE, silently."""
    with pytest.raises(NotImplementedError, match="per layer type"):
        Config.from_hf(QWEN3 | {"architectures": [architecture], key: PER_LAYER_TYPE_ROPE})


def test_rope_per_layer_type_is_refused_for_qwen35():
    text = QWEN35_TEXT | {"rope_parameters": PER_LAYER_TYPE_ROPE}
    with pytest.raises(NotImplementedError, match="per layer type"):
        Config.from_hf(QWEN35 | {"text_config": text})


# google/gemma-3-270m/config.json, as published.
GEMMA3_270M = json.loads(
    """
{
  "_sliding_window_pattern": 6,
  "architectures": [
    "Gemma3ForCausalLM"
  ],
  "attention_bias": false,
  "attention_dropout": 0.0,
  "attn_logit_softcapping": null,
  "bos_token_id": 2,
  "eos_token_id": 1,
  "final_logit_softcapping": null,
  "head_dim": 256,
  "hidden_activation": "gelu_pytorch_tanh",
  "hidden_size": 640,
  "initializer_range": 0.02,
  "intermediate_size": 2048,
  "layer_types": [
    "sliding_attention",
    "sliding_attention",
    "sliding_attention",
    "sliding_attention",
    "sliding_attention",
    "full_attention",
    "sliding_attention",
    "sliding_attention",
    "sliding_attention",
    "sliding_attention",
    "sliding_attention",
    "full_attention",
    "sliding_attention",
    "sliding_attention",
    "sliding_attention",
    "sliding_attention",
    "sliding_attention",
    "full_attention"
  ],
  "max_position_embeddings": 32768,
  "model_type": "gemma3_text",
  "num_attention_heads": 4,
  "num_hidden_layers": 18,
  "num_key_value_heads": 1,
  "pad_token_id": 0,
  "query_pre_attn_scalar": 256,
  "rms_norm_eps": 1e-06,
  "rope_local_base_freq": 10000.0,
  "rope_scaling": null,
  "rope_theta": 1000000.0,
  "sliding_window": 512,
  "torch_dtype": "bfloat16",
  "transformers_version": "4.55.0.dev0",
  "use_bidirectional_attention": false,
  "use_cache": true,
  "vocab_size": 262144
}
"""
)

# google/gemma-3-1b-pt/config.json, as published.
GEMMA3_1B = json.loads(
    """
{
  "architectures": [
    "Gemma3ForCausalLM"
  ],
  "attention_bias": false,
  "attention_dropout": 0.0,
  "attn_logit_softcapping": null,
  "bos_token_id": 2,
  "cache_implementation": "hybrid",
  "eos_token_id": 1,
  "final_logit_softcapping": null,
  "head_dim": 256,
  "hidden_activation": "gelu_pytorch_tanh",
  "hidden_size": 1152,
  "initializer_range": 0.02,
  "intermediate_size": 6912,
  "max_position_embeddings": 32768,
  "model_type": "gemma3_text",
  "num_attention_heads": 4,
  "num_hidden_layers": 26,
  "num_key_value_heads": 1,
  "pad_token_id": 0,
  "query_pre_attn_scalar": 256,
  "rms_norm_eps": 1e-06,
  "rope_local_base_freq": 10000,
  "rope_scaling": null,
  "rope_theta": 1000000,
  "sliding_window": 512,
  "sliding_window_pattern": 6,
  "torch_dtype": "bfloat16",
  "transformers_version": "4.50.0.dev0",
  "use_cache": true,
  "vocab_size": 262144
}
"""
)

FULL_LAYERS_6 = (5, 11, 17, 23)  # every 6th layer is full attention; the others slide


def layer_types(num_layers: int, full: tuple[int, ...]) -> tuple[str, ...]:
    return tuple("full_attention" if i in full else "sliding_attention" for i in range(num_layers))


def to_5x_rope(config: dict) -> dict:
    """The same config as Transformers 5.x saves it: RoPE parameters keyed by layer type."""
    rope = {
        "full_attention": {"rope_type": "default", "rope_theta": config["rope_theta"]},
        "sliding_attention": {"rope_type": "default", "rope_theta": config["rope_local_base_freq"]},
    }
    drop = {"rope_theta", "rope_local_base_freq", "rope_scaling"}
    return {k: v for k, v in config.items() if k not in drop} | {"rope_parameters": rope}


def test_gemma3_270m():
    config = Config.from_hf(GEMMA3_270M)
    assert config.architecture == "Gemma3ForCausalLM"
    assert (config.vocab_size, config.hidden_size, config.intermediate_size) == (262144, 640, 2048)
    assert (config.num_hidden_layers, config.num_attention_heads) == (18, 4)
    assert (config.num_key_value_heads, config.head_dim) == (1, 256)
    assert config.layer_types == layer_types(18, (5, 11, 17))
    assert (config.sliding_window, config.rope_theta, config.rope_local_theta) == (512, 1e6, 1e4)
    assert config.query_pre_attn_scalar == 256.0 and config.rms_norm_eps == 1e-6
    assert config.hidden_act == "gelu_pytorch_tanh"
    assert config.scale_embeddings and config.sandwich_norm and config.zero_centered_norm
    assert config.qk_norm and not config.attention_bias and config.rope_scaling is None
    assert config.pad_token_id == 0
    assert config.tie_word_embeddings  # not in the config file: Transformers' default


def test_gemma3_1b_derives_its_layer_types_from_the_pattern():
    """gemma-3-1b-pt has no `layer_types`, only `sliding_window_pattern`."""
    assert "layer_types" not in GEMMA3_1B and GEMMA3_1B["sliding_window_pattern"] == 6
    config = Config.from_hf(GEMMA3_1B)
    assert (config.hidden_size, config.intermediate_size) == (1152, 6912)
    assert config.layer_types == layer_types(26, FULL_LAYERS_6)
    assert (config.sliding_window, config.rope_theta, config.rope_local_theta) == (512, 1e6, 1e4)
    assert config.tie_word_embeddings and config.scale_embeddings and config.sandwich_norm


@pytest.mark.parametrize("original", [GEMMA3_270M, GEMMA3_1B], ids=["270m", "1b"])
def test_gemma3_rope_parameters_format_gives_the_same_config(original):
    assert Config.from_hf(to_5x_rope(original)) == Config.from_hf(original)


def test_gemma3_5x_rope_defaults_when_a_theta_is_missing():
    """As in Transformers: the 4.x keys, then 1,000,000 (global) and 10,000 (local)."""
    bare = {k: v for k, v in GEMMA3_270M.items() if not k.startswith("rope_")}
    config = Config.from_hf(
        bare | {"rope_parameters": {"full_attention": {"rope_type": "default"}}}
    )
    assert (config.rope_theta, config.rope_local_theta) == (1e6, 1e4)
    assert Config.from_hf(bare) == config


def test_gemma3_explicit_layer_types_win_over_the_pattern():
    explicit = layer_types(18, (0, 17))
    config = Config.from_hf(GEMMA3_270M | {"layer_types": list(explicit)})
    assert config.layer_types == explicit


@pytest.mark.parametrize("key", ["sliding_window_pattern", None])
def test_gemma3_pattern_key_and_its_default(key):
    """The pattern is `sliding_window_pattern`, which Transformers defaults to 6."""
    without = {
        k: v for k, v in GEMMA3_270M.items() if k not in ("layer_types", "_sliding_window_pattern")
    }
    config = Config.from_hf(without | ({key: 6} if key else {}))
    assert config.layer_types == layer_types(18, (5, 11, 17))
    assert Config.from_hf(without | {"sliding_window_pattern": 4}).layer_types == layer_types(
        18, (3, 7, 11, 15)
    )


def test_gemma3_refuses_an_ambiguous_private_pattern():
    """Transformers writes `_sliding_window_pattern` next to `layer_types` but never reads it."""
    only_private = {k: v for k, v in GEMMA3_270M.items() if k != "layer_types"}
    with pytest.raises(ValueError, match="ambiguous"):
        Config.from_hf(only_private)


@pytest.mark.parametrize(
    ("extra", "error", "match"),
    [
        ({"attn_logit_softcapping": 50.0}, NotImplementedError, "attn_logit_softcapping"),
        ({"final_logit_softcapping": 30.0}, NotImplementedError, "final_logit_softcapping"),
        ({"use_bidirectional_attention": True}, NotImplementedError, "bidirectional"),
        ({"attention_bias": True}, NotImplementedError, "attention bias"),
        ({"rope_scaling": {"rope_type": "linear", "factor": 8.0}}, NotImplementedError, "linear"),
        ({"rope_scaling": {"type": "linear", "factor": 8.0}}, NotImplementedError, "linear"),
        ({"partial_rotary_factor": 0.5}, NotImplementedError, "partial rotary"),
        ({"hidden_activation": "gelu"}, NotImplementedError, "activation"),
        ({"hidden_act": "gelu"}, NotImplementedError, "activation"),
        ({"hidden_activation": "silu"}, NotImplementedError, "activation"),
        ({"layer_types": ["linear_attention"] * 18}, NotImplementedError, "layer types"),
        ({"layer_types": ["full_attention"] * 5}, ValueError, "5 layer types for 18"),
        ({"sliding_window": None}, ValueError, "sliding_window"),
        ({"layer_types": None, "sliding_window_pattern": 0}, ValueError, "positive integer"),
    ],
)
def test_gemma3_refuses_what_it_doesnt_support(extra, error, match):
    with pytest.raises(error, match=match):
        Config.from_hf(GEMMA3_270M | extra)


@pytest.mark.parametrize("scaled", ["full_attention", "sliding_attention"])
def test_gemma3_refuses_rope_scaling_in_either_layer_type(scaled):
    rope = to_5x_rope(GEMMA3_270M)["rope_parameters"]
    rope[scaled] = rope[scaled] | {"rope_type": "linear", "factor": 8.0}
    with pytest.raises(NotImplementedError, match="linear"):
        Config.from_hf(to_5x_rope(GEMMA3_270M) | {"rope_parameters": rope})


def test_gemma3_refuses_a_flat_rope_parameters_dict():
    """Transformers 5 would ignore it, using its defaults; so would we, silently."""
    flat = {"rope_type": "default", "rope_theta": 123.0}
    with pytest.raises(NotImplementedError, match="per-layer-type"):
        Config.from_hf(GEMMA3_270M | {"rope_parameters": flat})


def test_gemma3_without_sliding_layers_needs_no_window():
    config = Config.from_hf(
        GEMMA3_270M | {"layer_types": ["full_attention"] * 18, "sliding_window": None}
    )
    assert config.layer_types == ("full_attention",) * 18


def test_gemma3_honours_an_explicit_untied_head():
    assert not Config.from_hf(GEMMA3_270M | {"tie_word_embeddings": False}).tie_word_embeddings


def test_gemma3_pad_token_defaults_to_zero_as_in_transformers():
    without = {k: v for k, v in GEMMA3_270M.items() if k != "pad_token_id"}
    assert Config.from_hf(without).pad_token_id == 0
    assert Config.from_hf(GEMMA3_270M | {"pad_token_id": None}).pad_token_id is None
