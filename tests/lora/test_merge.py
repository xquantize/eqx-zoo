"""Merging adapters, and refusing to save adapted models, on the tiny models, against PEFT.

Every adapter is random and non-zero. The base model is float32, or bfloat16 with float32
adapters (as PEFT keeps them). Tolerances come from measurement: over 8 seeds, 28 model/option
cases per dtype (112 adapters per dtype, 136 with tiny-gemma3), the largest disagreements were

- merged weights and biases against PEFT's merge_and_unload: exactly 0, in both dtypes;
- logits of the merged model against the adapted model: 2.5e-6 in float32 (9.1e-6 for
  tiny-gemma3);
- logits of the merged model against PEFT's merged model: 1.5e-6 in float32 (7.6e-6 for
  tiny-gemma3);
- logits of the saved merged model, reloaded in Transformers, against PEFT's merged model:
  exactly 0 (the same weights).

Each float32 tolerance is 2-7x the measurement. In bfloat16 a fixed limit can't work: how far
bfloat16 logits stray from float32 depends on the model (tiny-gemma3's PEFT merge is off by
6.4e-2 in RMS, tiny-gpt2's by 1.5e-4), so, as in `tests/causal_lm/test_bf16.py`, the bfloat16
logits are compared with float32 ones, relative to Hugging Face's own error (see
`MERGED_FACTOR`).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

pytest.importorskip("peft")
import peft  # noqa: E402
import torch  # noqa: E402
import transformers  # noqa: E402
from support.gradients import gradients_by_name  # noqa: E402

from eqx_zoo.lora import add_adapter, load_adapter, merge, trainable  # noqa: E402
from eqx_zoo.lora.adapt import adapter_layers  # noqa: E402
from lora.helpers import IDS, MODELS, adapted, float32_limit, load  # noqa: E402
from lora.peft_adapters import (  # noqa: E402
    OPTIONS,
    hf_model,
    make_peft_adapter,
    peft_logits,
    relative_error,
)

DTYPES = {"float32": (torch.float32, jnp.float32), "bfloat16": (torch.bfloat16, jnp.bfloat16)}

# Merged weights and biases against PEFT's, relative to the largest magnitude. Measured: exactly
# 0 in both dtypes, over all 136 adapters per dtype. In bfloat16 the limit is exact, because a
# looser one lets a bad merge through: computing the update in bfloat16 and then adding it
# (instead of in float32) changes some weight of every one of the 136 adapters, but by more than
# 2**-7 of the largest weight in only 32 of them.
WEIGHT_TOLERANCE = {"float32": 1e-6, "bfloat16": 0.0}
# Float32 logits, relative to the largest logit: the merged model against the adapted model; our
# merged model against PEFT's merged model; and the saved merged model, loaded in Transformers,
# against PEFT's merged model (the same weights, so only the weights' rounding can differ).
# The first two are at most `float32_limit(yardstick)` (see `lora/helpers.py`): measured at
# most 9.9 (merged against adapted, tiny-qwen2, oldest dependencies) and 6.0 times the
# yardstick, and 5.9 for tiny-gemma3, whose logits are 1.6e-6 to 2.1e-6 from Transformers' even
# without an adapter. The saved model's weights are PEFT's, so only the rounding can differ.
SAVED_TOLERANCE = {"float32": 1e-6, "bfloat16": 1e-2}

# bfloat16 logits are compared with PEFT's float32 merged model (the same adapter), by RMS error
# over all logits, and may be at most a multiple of PEFT's own bfloat16 error against the same
# reference. Measured over the 136 adapters (8 seeds, every model and option, tiny-gemma3
# included), the ratio of our merged model's error to PEFT's merged model's was at most 1.55
# (median 1.04-1.12 by model). Mutations of the merge give, at the smallest: no scaling 15.7
# (adapters whose scaling is 1 excluded), adapter dropped (a base model passed off as merged)
# 15.6. A merge computed in bfloat16 has a ratio of up to 2.5, no more than correct code in the
# median, so only the exact weight comparison catches it; so does casting the merged weight to
# float32, which makes the model more accurate, and the dtype assertion catches that.
MERGED_FACTOR = 2.0
# The adapted (unmerged) model against the float32 reference, relative to PEFT's unmerged
# bfloat16 model's error. The measured worst case is 1.85 (tiny-gemma3), which leaves 2.0 too
# little headroom; the model without its adapter has a ratio of at least 13.
ADAPTED_FACTOR = 3.0

# `lora_B` biases need a bias to merge into: Llama and Qwen2 have layers without one.
HAS_BIASES = ("tiny-gpt2", "tiny-gpt-neox")
CASES = [
    pytest.param(name, option, dtype, id=f"{name}-{option}-{dtype}")
    for name in MODELS
    for option in OPTIONS
    for dtype in DTYPES
    if option != "lora-bias" or name in HAS_BIASES
]


def parameters(model) -> dict[str, np.ndarray]:
    """The model's parameters by name, keeping their dtype."""
    return gradients_by_name(model)


def hf_name(model, name: str) -> str:
    """Our parameter name as Hugging Face's: GPT-2 keeps everything under `transformer.`."""
    return ("transformer." if type(model).__name__ == "GPT2" else "") + name


def float32(array) -> np.ndarray:
    return np.asarray(array, dtype=np.float32)


def rms(a, b) -> float:
    """Root-mean-square difference over all logits."""
    return float(np.sqrt(np.mean((float32(a) - float32(b)) ** 2)))


def float32_reference(checkpoint, tmp_path, name) -> np.ndarray:
    """Logits of PEFT's float32 model with the adapter in `tmp_path / "adapter"` merged."""
    model = peft.PeftModel.from_pretrained(
        hf_model(checkpoint, name, torch.float32), tmp_path / "adapter"
    )
    return peft_logits(model.merge_and_unload().eval())


def scenario(checkpoint, tmp_path, name, option, dtype, seed=0):
    """PEFT's random adapter, loaded here and merged by both libraries.

    Returns:
        The base model, the adapted model, our merged model, PEFT's merged model, and the logits
        of PEFT's adapted model before it was merged.
    """
    torch_dtype, jax_dtype = DTYPES[dtype]
    reference = make_peft_adapter(checkpoint, name, OPTIONS[option], seed, torch_dtype)
    reference.save_pretrained(tmp_path / "adapter")
    base = load(checkpoint, name, dtype=jax_dtype)
    model = load_adapter(base, tmp_path / "adapter")
    unmerged = peft_logits(reference)  # merge_and_unload changes the model in place
    return base, model, merge(model), reference.merge_and_unload().eval(), unmerged


@pytest.mark.parametrize(("name", "option", "dtype"), CASES)
def test_merged_weights_match_pefts_merge(checkpoint, tmp_path, name, option, dtype):
    base, model, merged, unloaded, _ = scenario(checkpoint, tmp_path, name, option, dtype)
    expected = {n: p.detach().float().numpy() for n, p in unloaded.named_parameters()}
    before, after = parameters(base), parameters(merged)
    assert before.keys() == after.keys()
    adapted_modules = set(adapter_layers(model))
    changed_weights = set()
    for key, value in after.items():
        assert value.dtype == before[key].dtype, f"{key}: the dtype must not change"
        module = hf_name(merged, key).rsplit(".", 1)[0]
        unchanged = np.array_equal(float32(value), float32(before[key]))
        if module not in adapted_modules:
            assert unchanged, f"{key} changed, but its layer has no adapter"
            continue
        reference = expected[hf_name(merged, key)]
        error = np.abs(float32(value) - reference).max() / np.abs(reference).max()
        assert error <= WEIGHT_TOLERANCE[dtype], f"{key}: relative error {error:.3g}"
        if key.endswith(".weight"):
            assert not unchanged, f"{key} should have changed"
            changed_weights.add(module)
    assert changed_weights == adapted_modules


def assert_as_accurate_as_peft(ours, peft_merged, reference, factor=MERGED_FACTOR):
    """`ours` strays from the float32 `reference` by at most `factor` times PEFT's own error."""
    error, yardstick = rms(ours, reference), rms(peft_merged, reference)
    assert error <= factor * yardstick, (
        f"RMS error {error:.4g} against float32 exceeds {factor} x PEFT's {yardstick:.4g}"
    )


@pytest.mark.parametrize(("name", "option", "dtype"), CASES)
def test_merged_logits(checkpoint, yardstick, tmp_path, name, option, dtype):
    base, model, merged, unloaded, unmerged = scenario(checkpoint, tmp_path, name, option, dtype)
    adapted_logits = float32(model(IDS)[0])
    assert relative_error(base(IDS)[0], adapted_logits) > 1e-2, "the adapter must matter"
    if dtype == "float32":
        limit = float32_limit(yardstick(name))
        assert relative_error(merged(IDS)[0], adapted_logits) <= limit
        assert relative_error(merged(IDS)[0], peft_logits(unloaded)) <= limit
        return
    reference = float32_reference(checkpoint, tmp_path, name)
    assert_as_accurate_as_peft(merged(IDS)[0], peft_logits(unloaded), reference)
    assert_as_accurate_as_peft(adapted_logits, unmerged, reference, ADAPTED_FACTOR)


@pytest.mark.parametrize(("name", "option", "dtype"), CASES)
def test_saved_merged_model_loads_in_transformers(
    checkpoint, yardstick, tmp_path, name, option, dtype
):
    torch_dtype, _ = DTYPES[dtype]
    _, _, merged, unloaded, _ = scenario(checkpoint, tmp_path, name, option, dtype)
    merged.save_pretrained(tmp_path / "merged")
    # Loaded and then converted, as in `hf_model`: exact here, since the saved weights are
    # float32 or bfloat16, and it works with every transformers version.
    reloaded = transformers.AutoModelForCausalLM.from_pretrained(
        tmp_path / "merged", attn_implementation="eager"
    )
    reloaded = reloaded.to(torch_dtype).eval()
    assert relative_error(peft_logits(reloaded), peft_logits(unloaded)) <= SAVED_TOLERANCE[dtype]
    if dtype == "float32":
        limit = float32_limit(yardstick(name))
        assert relative_error(merged(IDS)[0], peft_logits(reloaded)) <= limit
    else:
        reference = float32_reference(checkpoint, tmp_path, name)
        assert_as_accurate_as_peft(merged(IDS)[0], peft_logits(reloaded), reference)


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_merging_a_fresh_adapter_changes_nothing(checkpoint, name, dtype):
    base = load(checkpoint, name, dtype=DTYPES[dtype][1])
    model = add_adapter(
        base,
        r=4,
        alpha=8,
        target_modules="all-linear",
        key=jax.random.key(0),
        lora_bias=name in HAS_BIASES,
    )
    merged = merge(model)
    before, after = parameters(base), parameters(merged)
    assert before.keys() == after.keys()
    for key in before:
        assert after[key].dtype == before[key].dtype
        assert np.array_equal(float32(after[key]), float32(before[key])), key
    assert np.array_equal(float32(merged(IDS)[0]), float32(base(IDS)[0]))


@pytest.mark.parametrize("name", MODELS)
def test_a_merged_model_is_a_plain_model(checkpoint, name):
    base, model = adapted(checkpoint, name)
    merged = merge(model)
    assert jax.tree_util.tree_structure(merged) == jax.tree_util.tree_structure(base)
    assert type(merged) is type(base)
    assert not adapter_layers(merged)
    assert not any(jax.tree_util.tree_leaves(trainable(merged)))
    with pytest.raises(ValueError, match="no adapter to merge"):
        merge(merged)


def test_merging_needs_a_base_bias_for_lora_bias(checkpoint, tmp_path):
    """PEFT raises too: a `lora_B` bias has nowhere to go in a layer without a bias."""
    with pytest.warns(UserWarning, match="no bias"):
        _, model = adapted(checkpoint, "tiny-llama", lora_bias=True)
    with pytest.raises(ValueError, match="no bias"):
        merge(model)
    reference = make_peft_adapter(checkpoint, "tiny-llama", OPTIONS["lora-bias"])
    # PEFT 0.18 raises a RuntimeError that says so; 0.16 and 0.17 fail with an AttributeError
    # (there is no bias to update). Either way, PEFT can't merge it.
    with pytest.raises((RuntimeError, AttributeError)):
        reference.merge_and_unload()


# --- saving ---


@pytest.mark.parametrize("name", MODELS)
def test_adapted_models_cannot_be_saved_as_checkpoints(checkpoint, tmp_path, name):
    _, model = adapted(checkpoint, name)
    with pytest.raises(
        ValueError, match=r"eqx_zoo\.lora\.merge\(model\).*eqx_zoo\.lora\.save_adapter"
    ):
        model.save_pretrained(tmp_path / "out")
    assert not (tmp_path / "out").exists(), "nothing may be written before refusing"
    merge(model).save_pretrained(tmp_path / "out")  # the merged model saves as usual
    assert (tmp_path / "out" / "model.safetensors").exists()


@pytest.mark.parametrize("name", MODELS)
def test_one_adapted_layer_is_enough_to_refuse(checkpoint, tmp_path, name):
    target = {
        "tiny-llama": ["model.layers.0.self_attn.q_proj"],
        "tiny-qwen2": ["model.layers.1.mlp.up_proj"],
        "tiny-gemma3": ["model.layers.1.mlp.up_proj"],
        "tiny-gpt2": ["transformer.h.1.mlp.c_fc"],
        "tiny-gpt-neox": ["gpt_neox.layers.1.attention.dense"],
    }[name]
    _, model = adapted(checkpoint, name, target_modules=target)
    assert len(adapter_layers(model)) == 1
    with pytest.raises(ValueError, match="LoRA adapter"):
        model.save_pretrained(tmp_path / "out")


def test_merging_a_plain_model_is_refused(checkpoint):
    with pytest.raises(ValueError, match="no adapter to merge"):
        merge(load(checkpoint, "tiny-llama"))


def first_linear(model):
    """The first `eqx.nn.Linear` in a model, by identity (for `eqx.tree_at`)."""
    import equinox as eqx

    def is_linear(node):
        return isinstance(node, eqx.nn.Linear)

    return next(n for n in jax.tree_util.tree_leaves(model, is_leaf=is_linear) if is_linear(n))


@pytest.mark.parametrize("kind", ["encoder", "embedder"])
def test_encoders_and_embedders_refuse_before_writing_anything(tmp_path, kind):
    """No model class may write part of a directory and then fail on an adapter layer."""
    import equinox as eqx
    from support.tiny import build_embedder, build_encoder

    from eqx_zoo import DecoderEmbedder, Encoder
    from eqx_zoo.lora import LoRALinear

    source = tmp_path / "source"
    if kind == "encoder":
        build_encoder("tiny-bert", source)
        cls = Encoder
    else:
        build_embedder("tiny-qwen3-embedder", source)
        cls = DecoderEmbedder
    model = cls.from_pretrained(source)

    # `add_adapter` doesn't take these models, so wrap a layer by hand.
    linear = first_linear(model)
    layer = LoRALinear(
        linear, jnp.zeros((2, linear.in_features)), jnp.zeros((linear.out_features, 2)), alpha=1.0
    )
    adapted_model = eqx.tree_at(first_linear, model, layer)

    with pytest.raises(ValueError, match="LoRA adapter"):
        adapted_model.save_pretrained(tmp_path / "out")
    assert not (tmp_path / "out").exists()
    model.save_pretrained(tmp_path / "ok")  # without the adapter layer, the model saves
    assert (tmp_path / "ok" / "model.safetensors").exists()
