"""Fixtures shared by the LoRA tests."""

import numpy as np
import pytest
from support.tiny import build


@pytest.fixture(scope="session")
def checkpoint(tmp_path_factory):
    """A function giving the directory of a tiny checkpoint, built once per model."""
    cache = {}

    def get(name):
        if name not in cache:
            directory = tmp_path_factory.mktemp(name)
            build(name, directory)
            cache[name] = directory
        return cache[name]

    return get


@pytest.fixture(scope="session")
def yardstick(checkpoint):
    """A function giving a model's float32 noise: its base model's logits against Transformers'.

    The relative error (largest difference over the largest logit) of our model without an
    adapter, measured once per model.
    """
    cache = {}

    def get(name):
        if name not in cache:
            pytest.importorskip("peft")
            from lora.helpers import IDS, load
            from lora.peft_adapters import hf_model, peft_logits, relative_error

            ours = np.asarray(load(checkpoint, name)(IDS)[0], dtype=np.float32)
            cache[name] = relative_error(ours, peft_logits(hf_model(checkpoint, name).eval()))
        return cache[name]

    return get


@pytest.fixture(scope="session")
def gradient_yardstick(checkpoint):
    """A function giving a model's gradient noise: its base model's gradients against PyTorch's.

    The worst error over the parameters, in the metric of `support.gradients.check_gradients`,
    of our model without an adapter against Transformers', measured once per model.
    """
    cache = {}

    def get(name):
        if name not in cache:
            pytest.importorskip("peft")
            import equinox as eqx
            import torch
            from support.gradients import gradient_errors, gradients_by_name
            from support.tiny import PROMPT_IDS

            from lora.helpers import load, loss
            from lora.peft_adapters import hf_model

            ours = gradients_by_name(eqx.filter_grad(loss)(load(checkpoint, name)))
            prefix = "transformer." if name == "tiny-gpt2" else ""  # GPT-2's HF names
            ours = {prefix + k: v for k, v in ours.items()}
            reference = hf_model(checkpoint, name).eval()
            ids = torch.tensor([PROMPT_IDS])
            reference(ids, labels=ids).loss.backward()
            expected = {
                n: p.grad.numpy()
                for n, p in reference.named_parameters()
                if p.grad is not None and n in ours  # tied weights have one name here
            }
            cache[name] = max(gradient_errors(ours, expected).values())
        return cache[name]

    return get
