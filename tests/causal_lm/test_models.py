"""End-to-end parity tests against Hugging Face, for every registered model."""

import equinox as eqx
import jax.numpy as jnp
import numpy as np

from eqx_zoo.layers import causal_mask, scale_embedding
from eqx_zoo.models.causal_lm.model import attention_masks
from eqx_zoo.models.gpt2 import GPT2
from eqx_zoo.models.gpt_neox import GPTNeoX

TOL = dict(rtol=1e-3, atol=1e-3)

# Each layer's absolute tolerance is at least 1e-3, and at least this fraction of the layer's
# largest reference magnitude. float32 can't represent a vector's small entries more finely than
# its large ones' rounding: Gemma 3 1B's residual stream reaches about 9.8e4, where float32 values
# are 7.8e-3 apart, so an absolute 1e-3 fails on rounding alone, for entries of a few tenths in the
# same vector. Measured on gemma-3-1b-pt, our error is at most 4.4e-7 of a layer's largest
# magnitude, and Transformers' own `sdpa` attention differs from its `eager` attention by at most
# 1.7e-7: 1e-6 is 2.3 times our worst error there, and 6 times that yardstick. It is not a bound
# on every model's error: Qwen3-0.6B's is 1.35e-6 of its layer maximum at one layer (1,451), a
# little above 1e-6, and passes because the relative term `rtol` covers its large entries (the
# worst error is 0.044 of the tolerance). A layer whose largest magnitude is under 1,000 keeps the
# absolute 1e-3. One whose magnitude exceeds 1,000 (GPT-2, Qwen2.5, Qwen3, SmolLM2 and Gemma 3) has
# a larger absolute tolerance, by design: that is where float32 rounding of the large entries
# exceeds 1e-3.
LAYER_ATOL_FRACTION = 1e-6


def layer_tol(expected: np.ndarray) -> dict[str, float]:
    """Tolerances for a layer's output: `TOL`, with the absolute one scaled to a large stream."""
    return dict(
        rtol=TOL["rtol"], atol=max(TOL["atol"], LAYER_ATOL_FRACTION * np.abs(expected).max())
    )


def test_layer_by_layer(case):
    model, ref = case.model, case.reference
    ids = jnp.asarray(ref["input_ids"])
    positions = jnp.arange(ids.shape[0])

    if isinstance(model, GPT2):
        # Hugging Face's `wte` gives the token embedding alone; positions are added after it.
        mask = causal_mask(positions, positions)
        x = model.wte.weight[ids]
        np.testing.assert_array_equal(x, ref["embed"])
        x = x + model.wpe.weight[positions]
        for i, block in enumerate(model.h):
            x, _ = block(x, mask)
            np.testing.assert_allclose(
                x,
                ref[f"layer{i}"],
                **layer_tol(ref[f"layer{i}"]),
                err_msg=f"{case.name}: layer {i}",
            )
        np.testing.assert_allclose(model.ln_f(x), ref["final_norm"], **TOL)
        return

    if isinstance(model, GPTNeoX):
        # Same wiring as the Llama-style decoders (positions, mask), under GPT-NeoX's names.
        embedding, layers, norm = (
            model.gpt_neox.embed_in,
            model.gpt_neox.layers,
            model.gpt_neox.final_layer_norm,
        )
        mask, sliding_mask = causal_mask(positions, positions), None
    else:
        embedding, layers, norm = model.model.embed_tokens, model.model.layers, model.model.norm
        # The masks the model builds itself, window included; Gemma 3's sliding-window layers
        # take a different mask from its full-attention layers.
        mask, sliding_mask = attention_masks(model.config, positions, positions)
    config = model.config

    x = embedding.weight[ids]
    if getattr(config, "scale_embeddings", False):
        x = scale_embedding(x)  # Hugging Face's embedding module scales its output
    np.testing.assert_array_equal(x, ref["embed"])

    layer_types = getattr(config, "layer_types", ())
    for i, layer in enumerate(layers):
        sliding = bool(layer_types) and layer_types[i] == "sliding_attention"
        x, _ = layer(x, positions, sliding_mask if sliding else mask)
        np.testing.assert_allclose(
            x, ref[f"layer{i}"], **layer_tol(ref[f"layer{i}"]), err_msg=f"{case.name}: layer {i}"
        )

    np.testing.assert_allclose(norm(x), ref["final_norm"], **TOL)


def test_logits(case):
    ref = case.reference
    logits = eqx.filter_jit(lambda m, ids: m(ids)[0])(case.model, jnp.asarray(ref["input_ids"]))
    np.testing.assert_allclose(logits, ref["logits"], rtol=1e-3, atol=1e-2)
    np.testing.assert_array_equal(logits.argmax(-1), ref["logits"].argmax(-1))


def test_last_only_logits(case):
    """Logits for the last position only match the last row of the full logits.

    Not bit-identical: multiplying one row takes a different path through the matrix library
    than multiplying every row. Measured on CI (x86): at most 3.2e-5 on logits reaching the
    tens (Llama 3.2 1B), under 2e-6 of the largest logit. Computing the wrong row is off by
    order one.
    """
    ids = jnp.asarray(case.reference["input_ids"])
    full, _ = case.model(ids)
    last, _ = case.model(ids, last_only=True)
    assert last.shape == (1, full.shape[-1])
    error = float(jnp.abs(last - full[-1:]).max() / jnp.abs(full[-1:]).max())
    assert error <= 1e-5, f"last-only logits differ by {error:.1e} of the largest logit"
