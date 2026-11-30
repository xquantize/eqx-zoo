"""Token embedding helpers."""

import jax.numpy as jnp
from jaxtyping import Array, Float


def scale_embedding(x: Float[Array, "*batch dim"]) -> Float[Array, "*batch dim"]:
    """Multiply looked-up token embeddings by `sqrt(dim)`, as Gemma does.

    The factor is rounded to float32 and then to the embeddings' dtype before the product,
    as Hugging Face's `Gemma3TextScaledWordEmbedding` does: for bfloat16 embeddings with
    `dim = 1152` it is 34.0 rather than 33.94, and the product is a bfloat16 one.

    Args:
        x: Embeddings, with the model dimension last.

    Returns:
        The scaled embeddings, in the input dtype.
    """
    factor = jnp.asarray(jnp.float32(x.shape[-1] ** 0.5), dtype=x.dtype)
    return x * factor
