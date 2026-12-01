"""Sliding-window attention on real weights, on an input longer than the window.

The shared prompts and the long decision input are no longer than Gemma 3's 512-token window,
so on them its sliding layers attend as full attention does. This test uses an input of
window + 200 tokens (see `capture_window`), where a sliding layer that ignored its window would
differ from Transformers' beyond position 512.
"""

import equinox as eqx
import jax.numpy as jnp
import numpy as np
import pytest

from eqx_zoo.models.causal_lm.model import attention_masks

# Limits on our error relative to the largest absolute value of Hugging Face's. Measured on
# gemma-3-270m: the short-prompt comparison (the yardstick) is off by 2.3e-6 in the logits and
# 1.1e-6 in the final hidden states; on this input correct code is off by at most 4.3e-6 in the
# hidden states (2.7e-6 before the window) and 3.4e-6 in the logits. Giving the sliding layers
# full attention changes nothing before position 512, then is off by 0.79 in the hidden states
# and by 2.3e-2 to 0.52 in the logits. The limit is ten times the worst correct error and under
# a five-hundredth of the smallest error of that mutation. On gemma-3-1b-pt: yardstick 2.3e-6
# (logits) and 1.4e-6 (hidden states); correct code at most 1.7e-6 and 2.5e-6; the mutation 0.69
# in the hidden states and 1.6e-2 to 0.51 in the logits.
HIDDEN_LIMIT = 5e-5
LOGITS_LIMIT = 5e-5


def window_input(case) -> jnp.ndarray:
    if "window_input_ids" not in case.reference:
        pytest.skip("no sliding window shorter than the context")
    return jnp.asarray(case.reference["window_input_ids"])


def relative_error(ours: np.ndarray, expected: np.ndarray) -> float:
    """Largest absolute difference, over the largest absolute value of the reference."""
    return float(np.abs(ours - expected).max() / np.abs(expected).max())


def test_hidden_states_beyond_the_window(case):
    """The final norm's output at every position matches Hugging Face's.

    Positions before the window are the yardstick: there sliding and full attention agree, so
    their error is that of the arithmetic alone.
    """
    ids = window_input(case)
    window = case.model.config.sliding_window
    positions = jnp.arange(ids.shape[0])
    mask, sliding_mask = attention_masks(case.model.config, positions, positions)
    hidden, _ = eqx.filter_jit(lambda m: m.model(ids, positions, mask, sliding_mask=sliding_mask))(
        case.model
    )
    ours, expected = np.asarray(hidden), case.reference["window_hidden"]
    inside = relative_error(ours[:window], expected[:window])
    beyond = relative_error(ours[window:], expected[window:])
    assert inside <= HIDDEN_LIMIT, f"{case.name}: error before the window {inside:.2e}"
    assert beyond <= HIDDEN_LIMIT, (
        f"{case.name}: error beyond the window {beyond:.2e} (before it: {inside:.2e}, "
        f"limit {HIDDEN_LIMIT:.0e})"
    )


def test_logits_on_both_sides_of_the_window(case):
    """The model's own logits match Hugging Face's at positions before, at and beyond the window."""
    ids = window_input(case)
    ref = case.reference
    logits, _ = eqx.filter_jit(lambda m: m(ids))(case.model)
    positions = ref["window_positions"]
    errors = [
        relative_error(np.asarray(logits[p]), ref["window_logits"][i])
        for i, p in enumerate(positions)
    ]
    worst = max(errors)
    per_position = dict(zip(positions.tolist(), errors, strict=True))
    assert worst <= LOGITS_LIMIT, (
        f"{case.name}: logits error {worst:.2e} (limit {LOGITS_LIMIT:.0e}); by position: "
        f"{per_position}"
    )
    for i, p in enumerate(positions):
        assert int(logits[p].argmax()) == int(ref["window_logits"][i].argmax()), (
            f"{case.name}: top-1 token differs at position {p}"
        )
