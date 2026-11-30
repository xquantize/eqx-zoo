"""Gemma 3's building blocks, against Transformers' own modules.

Each block is loaded with the reference module's weights, by name, and compared in float32 (and,
where the arithmetic is decided by the dtype, in bfloat16): the attention scale and the two RoPE
bases with their masks, the tanh-GELU gated MLP, the scaled embedding, and the zero-centred norm.
"""

import inspect

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from eqx_zoo._loading import load_safetensors
from eqx_zoo.layers import Attention, GeGLU, RMSNorm, causal_mask, scale_embedding

reference = pytest.importorskip(
    "transformers.models.gemma3.modeling_gemma3", reason="needs transformers with Gemma 3"
)
config_module = pytest.importorskip("transformers.models.gemma3.configuration_gemma3")

# Float32 tolerances, chosen from measurement (5 seeds): correct code differs from Transformers
# by at most 6.6e-7 in the attention output (scale about 2) and 1.9e-6 in the MLP output (scale
# about 16), under a tenth of this tolerance, while every mutation tested is off by more than a
# thousand times it in attention (scaling by head_dim, the other layer type's RoPE base, no
# window) and 39 times it in the MLP (exact GELU: 1.6e-3 to 2.1e-3 off; SiLU: about 1 off).
RTOL, ATOL = 1e-4, 1e-5

HIDDEN = 64
HEADS, KV_HEADS, HEAD_DIM = 4, 2, 32
# Different from the head dimension, so that scaling by it is caught.
QUERY_PRE_ATTN_SCALAR = 48
WINDOW = 4
SEQ = 12  # longer than the window
GLOBAL_THETA, LOCAL_THETA = 1_000_000.0, 10_000.0


def randomise(module):
    with torch.no_grad():
        for _, param in module.named_parameters():
            param.copy_(0.1 * torch.randn_like(param))


def load_into(skeleton, module, tmp_path):
    save_file(
        {n: p.detach().contiguous() for n, p in module.state_dict().items()},
        tmp_path / "w.safetensors",
    )
    return load_safetensors(skeleton, [tmp_path / "w.safetensors"])


def to_numpy(x) -> np.ndarray:
    return np.asarray(jnp.asarray(x).astype(jnp.float32))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_zero_centered_rmsnorm_matches_gemma3_rmsnorm(dtype, tmp_path):
    torch.manual_seed(0)
    hf = reference.Gemma3RMSNorm(HIDDEN, eps=1e-6)
    randomise(hf)
    hf = hf.to(dtype)
    jdtype = jnp.float32 if dtype == torch.float32 else jnp.bfloat16
    ours = load_into(
        eqx.filter_eval_shape(RMSNorm, HIDDEN, eps=1e-6, dtype=jdtype, zero_centered=True),
        hf,
        tmp_path,
    )
    x = (30 * torch.randn(5, HIDDEN)).to(dtype)  # large, so that rounding is visible in bf16
    with torch.no_grad():
        expected = hf(x).float().numpy()
    out = to_numpy(ours(jnp.asarray(x.float().numpy()).astype(jdtype)))
    if dtype == torch.bfloat16:
        np.testing.assert_array_equal(out, expected)
    else:
        np.testing.assert_allclose(out, expected, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("dim", [64, 640, 1152])
def test_scaled_embedding_matches_gemma3(dim, dtype, tmp_path):
    """The factor `sqrt(dim)` is rounded to the weights' dtype first: 34.0, not 33.94, for 1152."""
    torch.manual_seed(0)
    vocab = 50
    hf = reference.Gemma3TextScaledWordEmbedding(vocab, dim, padding_idx=0, embed_scale=dim**0.5)
    randomise(hf)
    hf = hf.to(dtype)
    jdtype = jnp.float32 if dtype == torch.float32 else jnp.bfloat16
    ours = load_into(
        eqx.filter_eval_shape(eqx.nn.Embedding, vocab, dim, key=jax.random.key(0), dtype=jdtype),
        hf,
        tmp_path,
    )
    ids = torch.randint(0, vocab, (9,))
    with torch.no_grad():
        expected = hf(ids).float().numpy()
    out = to_numpy(scale_embedding(ours.weight[jnp.asarray(ids.numpy())]))
    np.testing.assert_array_equal(out, expected)
    if dtype == torch.bfloat16 and dim in (640, 1152):
        # The test must be able to see the rounding: the exact factor gives other values.
        unrounded = to_numpy(ours.weight[jnp.asarray(ids.numpy())]) * np.float32(dim**0.5)
        assert not np.array_equal(unrounded.astype(jnp.bfloat16).astype(np.float32), expected)


def test_scaled_embedding_factor_is_rounded_to_the_dtype():
    ones = jnp.ones((1, 1152), dtype=jnp.bfloat16)
    assert float(scale_embedding(ones)[0, 0]) == 34.0
    assert float(scale_embedding(ones.astype(jnp.float32))[0, 0]) == np.float32(1152**0.5)
    assert scale_embedding(ones).dtype == jnp.bfloat16


def test_gelu_mlp_matches_gemma3_mlp(tmp_path):
    config = config_module.Gemma3TextConfig(
        hidden_size=HIDDEN, intermediate_size=128, hidden_activation="gelu_pytorch_tanh"
    )
    torch.manual_seed(0)
    hf = reference.Gemma3MLP(config).eval()
    randomise(hf)
    ours = load_into(eqx.filter_eval_shape(GeGLU, HIDDEN, 128, key=jax.random.key(0)), hf, tmp_path)
    # Large enough that the gate reaches GELU's curved region on both sides of zero.
    x = 3 * torch.randn(1, 7, HIDDEN)
    with torch.no_grad():
        expected = hf(x)[0].numpy()
    out = np.asarray(jax.vmap(ours)(jnp.asarray(x[0].numpy())))
    np.testing.assert_allclose(out, expected, rtol=RTOL, atol=ATOL)


def has_per_layer_type_rope() -> bool:
    """Whether this Transformers has Gemma 3 layer types, and a rotary embedding per type (5.x)."""
    rotary = inspect.signature(reference.Gemma3RotaryEmbedding.forward).parameters
    return "layer_type" in rotary and hasattr(config_module.Gemma3TextConfig(), "layer_types")


needs_per_type_rotary = pytest.mark.skipif(
    not has_per_layer_type_rope(),
    reason="needs a Transformers whose Gemma 3 has layer types and per-layer-type RoPE (5.x)",
)


@needs_per_type_rotary
@pytest.mark.parametrize("layer_type", ["sliding_attention", "full_attention"])
def test_attention_matches_gemma3_attention(layer_type, tmp_path):
    """Scale by `query_pre_attn_scalar`, with each layer type's RoPE base and mask."""
    masking_utils = pytest.importorskip("transformers.masking_utils")
    sliding = layer_type == "sliding_attention"
    config = config_module.Gemma3TextConfig(
        hidden_size=HIDDEN,
        num_attention_heads=HEADS,
        num_key_value_heads=KV_HEADS,
        head_dim=HEAD_DIM,
        query_pre_attn_scalar=QUERY_PRE_ATTN_SCALAR,
        sliding_window=WINDOW,
        num_hidden_layers=2,
        layer_types=["sliding_attention", "full_attention"],
        rope_theta=GLOBAL_THETA,
        rope_local_base_freq=LOCAL_THETA,
        rms_norm_eps=1e-6,
    )
    config._attn_implementation = "eager"
    torch.manual_seed(0)
    layer_idx = 0 if sliding else 1
    hf = reference.Gemma3Attention(config, layer_idx=layer_idx).eval()
    randomise(hf)
    rotary = reference.Gemma3RotaryEmbedding(config)

    x = torch.randn(1, SEQ, HIDDEN)
    position_ids = torch.arange(SEQ)[None]
    cos, sin = rotary(x, position_ids, layer_type)
    # The mask from Transformers' own mask functions: a window beyond which keys are hidden.
    allow = masking_utils.sliding_window_causal_mask_function(WINDOW) if sliding else None
    allow = allow or masking_utils.causal_mask_function
    allowed = torch.tensor(
        [
            [bool(allow(0, 0, torch.tensor(q), torch.tensor(k))) for k in range(SEQ)]
            for q in range(SEQ)
        ]
    )
    additive = torch.zeros(SEQ, SEQ).masked_fill(~allowed, torch.finfo(torch.float32).min)
    with torch.no_grad():
        expected, _ = hf(
            hidden_states=x, position_embeddings=(cos, sin), attention_mask=additive[None, None]
        )

    skeleton = eqx.filter_eval_shape(
        Attention,
        HIDDEN,
        num_heads=HEADS,
        num_kv_heads=KV_HEADS,
        head_dim=HEAD_DIM,
        rope_theta=LOCAL_THETA if sliding else GLOBAL_THETA,
        qk_norm=True,
        zero_centered_norm=True,
        scale=QUERY_PRE_ATTN_SCALAR**-0.5,
        key=jax.random.key(0),
    )
    ours = load_into(skeleton, hf, tmp_path)
    positions = jnp.arange(SEQ)
    mask = causal_mask(positions, positions, window=WINDOW if sliding else None)
    np.testing.assert_array_equal(np.asarray(mask), allowed.numpy())
    out, _ = ours(jnp.asarray(x[0].numpy()), positions, mask)
    np.testing.assert_allclose(out, expected[0].numpy(), rtol=RTOL, atol=ATOL)

    if sliding:
        # The window matters here: without it the output is far off.
        unwindowed, _ = ours(
            jnp.asarray(x[0].numpy()), positions, causal_mask(positions, positions)
        )
        assert not np.allclose(unwindowed, expected[0].numpy(), rtol=RTOL, atol=ATOL)


def test_default_attention_scale_is_head_dim():
    def attention(**kwargs):
        return Attention(
            HIDDEN,
            num_heads=HEADS,
            num_kv_heads=KV_HEADS,
            head_dim=HEAD_DIM,
            rope_theta=10_000.0,
            key=jax.random.key(0),
            **kwargs,
        )

    x = jax.random.normal(jax.random.key(1), (SEQ, HIDDEN))
    positions = jnp.arange(SEQ)
    mask = causal_mask(positions, positions)
    default = attention()(x, positions, mask)[0]
    np.testing.assert_array_equal(default, attention(scale=HEAD_DIM**-0.5)(x, positions, mask)[0])
    assert not np.allclose(default, attention(scale=0.5)(x, positions, mask)[0])
