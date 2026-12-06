"""Helpers shared by the LoRA tests."""

import equinox as eqx
import jax
import jax.numpy as jnp
from support.models import model_class
from support.tiny import PROMPT_IDS

from eqx_zoo.lora import add_adapter
from eqx_zoo.lora.adapt import adapter_layers

MODELS = ["tiny-llama", "tiny-qwen2", "tiny-gpt2", "tiny-gpt-neox", "tiny-gemma3"]
IDS = jnp.array(PROMPT_IDS)

# Float32 limits on how far we may stray from PEFT or Transformers: the larger of FLOAT32_FLOOR
# and FLOAT32_FACTOR times a yardstick measured on the same model, since each model has its own
# float32 noise (the `yardstick` and `gradient_yardstick` fixtures in conftest.py). The yardstick
# is the error of the base model, without an adapter, against Transformers (logits) or PyTorch
# (gradients), in the metric of the comparison. Measured over 10 seeds and every option, with
# the oldest (transformers 4.51.3, peft 0.16.0, jax 0.5.0) and the newest dependencies
# (transformers 5.22.1, peft 0.22.0, jax 0.12.0.1):
# - logits yardsticks: 2.9e-7 to 4.7e-7 for tiny-llama, qwen2, gpt2 and gpt-neox, and 1.6e-6
#   (newest) to 2.1e-6 (oldest) for tiny-gemma3, which is 5-6x noisier even without an adapter;
# - the errors of the logits comparisons below, in multiples of the yardstick: at most 9.9
#   (tiny-qwen2, oldest; merged against adapted model), and for tiny-gemma3 at most 5.9;
# - gradient yardsticks: 5e-7 to 1.5e-6, and 1.6e-5 for tiny-gemma3; the gradients of the
#   adapter weights are off by at most 4.3 times that (tiny-qwen2) and by 7.4 times for
#   tiny-gemma3 (1.2e-4 at the worst seed, over the fixed limit of 1e-4).
# The weakest margin at a factor of 12 was 1.22x (tiny-qwen2, merged against adapted model,
# oldest dependencies), and numerics on other platforms (CI's x86) haven't been measured, so the
# factor is 15: at least 1.5x headroom on every measurement. Mutations that matter in float32
# (no scaling, rslora's scaling taken as alpha / r, the adapter dropped) change the logits by at
# least 0.07 of the largest logit, over 2,000x the limit on tiny-gemma3 (about 3e-5).
FLOAT32_FLOOR = 1e-5
FLOAT32_FACTOR = 15.0


def float32_limit(yardstick: float, floor: float = FLOAT32_FLOOR) -> float:
    """The error allowed against PEFT or Transformers on a model with this yardstick."""
    return max(floor, FLOAT32_FACTOR * yardstick)


def loss(model):
    """Mean next-token cross-entropy, as transformers computes it with labels=ids."""
    logp = jax.nn.log_softmax(model(IDS)[0][:-1].astype(jnp.float32), axis=-1)
    return -jnp.mean(jnp.take_along_axis(logp, IDS[1:, None], axis=-1))


def load(checkpoint, name, **kwargs):
    directory = checkpoint(name)
    return model_class(directory).from_pretrained(directory, **kwargs)


def leaves(tree) -> dict[str, object]:
    flat = jax.tree_util.tree_flatten_with_path(tree)[0]
    return {jax.tree_util.keystr(path): leaf for path, leaf in flat}


def adapted(checkpoint, name, **kwargs):
    model = load(checkpoint, name)
    options = {"r": 4, "alpha": 8, "target_modules": "all-linear", "key": jax.random.key(0)}
    return model, add_adapter(model, **(options | kwargs))


def randomise(model, seed: int = 0, scale: float = 0.1):
    """The model with every adapter weight (A, B and any bias) replaced by random values."""
    layers = adapter_layers(model)
    keys = iter(jax.random.split(jax.random.key(seed), 3 * len(layers)))

    def fresh(array):
        return None if array is None else scale * jax.random.normal(next(keys), array.shape)

    def pick(m):
        return [
            leaf
            for layer in adapter_layers(m).values()
            for leaf in (layer.lora_A, layer.lora_B, layer.lora_B_bias)
            if leaf is not None
        ]

    new = [
        fresh(leaf)
        for layer in layers.values()
        for leaf in (layer.lora_A, layer.lora_B, layer.lora_B_bias)
        if leaf is not None
    ]
    return eqx.tree_at(pick, model, new)
