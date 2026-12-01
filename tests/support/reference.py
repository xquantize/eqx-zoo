"""Capture reference activations from Hugging Face transformers."""

import numpy as np

PROMPT = "The capital of France is"
NEW_TOKENS = 20
# A (title, abstract) pair: the second segment has token type 1 in BERT-style tokenizers.
PAIR = (
    "Lighthouse keepers and their logbooks",
    "Each night the keeper recorded the wind, the waves and every passing ship.",
)


def capture(repo_id: str) -> dict[str, np.ndarray]:
    """Load a Hub checkpoint in float32 and record its reference activations."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(repo_id)
    # Load directly in float32. Loading in the stored dtype and upcasting afterwards would
    # round any float32 weights of a mixed-precision checkpoint (such as Qwen3.5's gated-norm
    # weights) to bf16. References are only captured with recent transformers, which call
    # this argument `dtype`.
    model = AutoModelForCausalLM.from_pretrained(
        repo_id, dtype=torch.float32, attn_implementation="eager"
    )
    model = model.float().eval()
    ids = tok(PROMPT, return_tensors="pt").input_ids
    return {**capture_model(model, ids), "bf16_logits": bf16_logits(model, ids)}


def decoder_parts(model):
    """A Transformers causal LM's token embedding, layers and final norm.

    Llama-style models keep their decoder in `model.model`, GPT-2 in `model.transformer`, and
    GPT-NeoX in `model.gpt_neox`.

    Args:
        model: A Transformers causal language model.

    Returns:
        The embedding module, the list of layers, and the final norm module.
    """
    if hasattr(model, "transformer"):
        m = model.transformer
        return m.wte, m.h, m.ln_f
    if hasattr(model, "gpt_neox"):
        m = model.gpt_neox
        return m.embed_in, m.layers, m.final_layer_norm
    m = model.model
    return m.embed_tokens, m.layers, m.norm


def capture_model(model, input_ids) -> dict[str, np.ndarray]:
    """Record activations and a greedy continuation for `input_ids` of shape (1, seq).

    The batch axis is removed from every array.
    """
    import torch

    acts: dict[str, np.ndarray] = {}
    handles = []

    def record(module, name):
        def hook(module, args, output):
            out = output[0] if isinstance(output, tuple) else output
            acts[name] = out[0].detach().float().numpy()

        handles.append(module.register_forward_hook(hook))

    embedding, layers, final_norm = decoder_parts(model)
    record(embedding, "embed")
    for i, layer in enumerate(layers):
        record(layer, f"layer{i}")
    record(final_norm, "final_norm")
    l0 = layers[0]
    # Layer 0's blocks, for block-level tests. Its token mixer is attention or, in hybrid
    # models such as Qwen3.5, Gated DeltaNet.
    for name in (
        "input_layernorm",
        "self_attn",
        "linear_attn",
        "post_attention_layernorm",
        "pre_feedforward_layernorm",  # Gemma 3's, with the sandwich norms
        "post_feedforward_layernorm",
        "mlp",
    ):
        if hasattr(l0, name):
            record(getattr(l0, name), f"layer0.{name}")
    attention = getattr(l0, "self_attn", None)
    for name in ("q_norm", "k_norm"):
        if attention is not None and hasattr(attention, name):
            record(getattr(attention, name), f"layer0.self_attn.{name}")

    with torch.no_grad():
        logits = model(input_ids).logits

    # Remove hooks so generation doesn't overwrite the captured activations.
    for handle in handles:
        handle.remove()
    with torch.no_grad():
        out = model.generate(
            input_ids,
            attention_mask=torch.ones_like(input_ids),
            max_new_tokens=NEW_TOKENS,
            do_sample=False,
        )

    return {
        "input_ids": input_ids[0].numpy(),
        "logits": logits[0].float().numpy(),
        "generated": out[0, input_ids.shape[1] :].numpy(),
        **acts,
    }


def capture_adapter(base_repo: str, adapter_repo: str, revision: str) -> dict[str, np.ndarray]:
    """Record PEFT's outputs for a Hub LoRA adapter on its base model, in float32.

    Loads the base model directly in float32 and the adapter with `PeftModel.from_pretrained`.
    Records the logits and greedy continuation with the adapter, the logits of the same model
    with the adapter disabled (to show that the adapter matters), the logits after
    `merge_and_unload`, and the names of the layers PEFT adapted.
    """
    import peft
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(base_repo)
    base = AutoModelForCausalLM.from_pretrained(
        base_repo, dtype=torch.float32, attn_implementation="eager"
    )
    model = peft.PeftModel.from_pretrained(base.float().eval(), adapter_repo, revision=revision)
    model = model.eval()
    ids = tok(PROMPT, return_tensors="pt").input_ids

    with torch.no_grad():
        logits = model(ids).logits
        with model.disable_adapter():
            base_logits = model(ids).logits
        # Plain greedy decoding: an instruct model's generation_config can set a repetition
        # penalty (Qwen2.5-Instruct: 1.1), which `generate` applies even when not sampling.
        out = model.generate(
            ids,
            attention_mask=torch.ones_like(ids),
            max_new_tokens=NEW_TOKENS,
            do_sample=False,
            repetition_penalty=1.0,
        )
    adapted = [
        name.removeprefix("base_model.model.")
        for name, module in model.named_modules()
        if isinstance(module, peft.tuners.lora.LoraLayer)
    ]
    with torch.no_grad():
        merged_logits = model.merge_and_unload()(ids).logits
    return {
        "input_ids": ids[0].numpy(),
        "logits": logits[0].float().numpy(),
        "base_logits": base_logits[0].float().numpy(),
        "merged_logits": merged_logits[0].float().numpy(),
        "generated": out[0, ids.shape[1] :].numpy(),
        "adapted_modules": np.array(sorted(adapted)),
    }


def bf16_logits(model, input_ids) -> np.ndarray:
    """Logits after casting `model` to bfloat16 in place: the yardstick for bf16 accuracy."""
    import torch

    model = model.to(torch.bfloat16)
    with torch.no_grad():
        return model(input_ids).logits[0].float().numpy()


def bf16_hidden(model, input_ids) -> np.ndarray:
    """Final hidden states after casting `model` to bfloat16 in place: the bf16 yardstick."""
    import torch

    model = model.to(torch.bfloat16)
    with torch.no_grad():
        return model(input_ids).last_hidden_state[0].float().numpy()


def capture_encoder(model, input_ids) -> dict[str, np.ndarray]:
    """Record an encoder's embeddings, every layer's output and its final hidden states.

    The batch axis is removed from every array.
    """
    import torch

    acts: dict[str, np.ndarray] = {}
    handles = []

    def record(module, name):
        def hook(module, args, output):
            out = output[0] if isinstance(output, tuple) else output
            acts[name] = out[0].detach().float().numpy()

        handles.append(module.register_forward_hook(hook))

    record(model.embeddings, "embed")
    for i, layer in enumerate(model.encoder.layer):
        record(layer, f"layer{i}")
    with torch.no_grad():
        hidden = model(input_ids).last_hidden_state
    for handle in handles:
        handle.remove()

    return {"input_ids": input_ids[0].numpy(), "hidden": hidden[0].float().numpy(), **acts}


SENTENCES = [
    "The capital of France is Paris.",
    "A quick brown fox jumps over the lazy dog, again and again and again.",
    "Hello!",
]


def capture_sentence_transformers(repo_id: str) -> dict[str, np.ndarray]:
    """Capture sentence-transformers' tokenization and embeddings, in float32 and bf16."""
    import torch
    from sentence_transformers import SentenceTransformer

    # Load in float32 explicitly: sentence-transformers otherwise uses the checkpoint's
    # stored dtype, which would make a bf16-stored model's reference bf16.
    st = SentenceTransformer(repo_id, device="cpu").to(torch.float32)
    # `tokenize` was renamed `preprocess`; older releases only have `tokenize`.
    tokenize = st.preprocess if hasattr(st, "preprocess") else st.tokenize
    features = tokenize(SENTENCES)
    types = features.get("token_type_ids", torch.zeros_like(features["input_ids"]))
    embeddings = st.encode(SENTENCES, convert_to_numpy=True)
    bf16 = st.to(torch.bfloat16).encode(SENTENCES, convert_to_tensor=True).float().numpy()
    return {
        "st_input_ids": features["input_ids"].numpy(),
        "st_attention_mask": features["attention_mask"].numpy(),
        "st_token_type_ids": types.numpy(),
        "st_embeddings": embeddings,
        "st_bf16_embeddings": bf16,
    }


def capture_encoder_checkpoint(repo_id: str, pooling: str | None = None) -> dict[str, np.ndarray]:
    """Capture an encoder's HF activations, a sentence pair's, and reference embeddings.

    Embeddings come from sentence-transformers, or, for checkpoints without a pipeline
    (`pooling` given), from Transformers pooled as their model cards say: sentence-transformers
    would silently fall back to mean pooling for them.
    """
    import torch
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(repo_id)
    model = AutoModel.from_pretrained(
        repo_id, dtype=torch.float32, attn_implementation="eager"
    ).eval()
    ids = tok(PROMPT, return_tensors="pt").input_ids
    reference = {**capture_encoder(model, ids), **capture_pair(model, tok)}
    if pooling is None:
        reference |= capture_sentence_transformers(repo_id)
    else:
        reference |= capture_pooled(model, tok, pooling)
    # Last: bf16_hidden converts the model to bfloat16 in place.
    reference["bf16_hidden"] = bf16_hidden(model, ids)
    return reference


def capture_pair(model, tok) -> dict[str, np.ndarray]:
    """Hidden states for a sentence pair, so the second segment's token type is exercised."""
    import torch

    batch = tok(*PAIR, return_tensors="pt")
    types = batch.get("token_type_ids", torch.zeros_like(batch["input_ids"]))
    with torch.no_grad():
        hidden = model(input_ids=batch["input_ids"], token_type_ids=types).last_hidden_state
    return {
        "pair_input_ids": batch["input_ids"][0].numpy(),
        "pair_token_type_ids": types[0].numpy(),
        "pair_hidden": hidden[0].numpy(),
    }


def capture_pooled(model, tok, pooling: str) -> dict[str, np.ndarray]:
    """Reference embeddings of `SENTENCES` from Transformers, pooled at [CLS] or by the mean."""
    import torch

    batch = tok(SENTENCES, padding=True, return_tensors="pt")
    types = batch.get("token_type_ids", torch.zeros_like(batch["input_ids"]))
    mask = batch["attention_mask"]
    with torch.no_grad():
        hidden = model(
            input_ids=batch["input_ids"], attention_mask=mask, token_type_ids=types
        ).last_hidden_state
    if pooling == "cls":
        pooled = hidden[:, 0]
    elif pooling == "mean":
        weights = mask[..., None].float()
        pooled = (hidden * weights).sum(1) / weights.sum(1)
    else:
        raise ValueError(f"no reference pooling for {pooling!r}")
    return {
        "pooled_input_ids": batch["input_ids"].numpy(),
        "pooled_attention_mask": mask.numpy(),
        "pooled_token_type_ids": types.numpy(),
        "pooled_embeddings": pooled.numpy(),
    }


def capture_decoder(model, input_ids) -> dict[str, np.ndarray]:
    """Record a headless decoder's embeddings, every layer's output and final hidden states.

    The batch axis is removed from every array.
    """
    import torch

    acts: dict[str, np.ndarray] = {}
    handles = []

    def record(module, name):
        def hook(module, args, output):
            out = output[0] if isinstance(output, tuple) else output
            acts[name] = out[0].detach().float().numpy()

        handles.append(module.register_forward_hook(hook))

    record(model.embed_tokens, "embed")
    for i, layer in enumerate(model.layers):
        record(layer, f"layer{i}")
    with torch.no_grad():
        hidden = model(input_ids).last_hidden_state
    for handle in handles:
        handle.remove()

    return {"input_ids": input_ids[0].numpy(), "hidden": hidden[0].float().numpy(), **acts}


def capture_embedder_checkpoint(repo_id: str) -> dict[str, np.ndarray]:
    """Capture a decoder embedder's HF activations and its sentence-transformers embeddings."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(repo_id)
    model = AutoModel.from_pretrained(
        repo_id, dtype=torch.float32, attn_implementation="eager"
    ).eval()
    ids = tok(PROMPT, return_tensors="pt").input_ids
    return {
        **capture_decoder(model, ids),
        "bf16_hidden": bf16_hidden(model, ids),
        **capture_sentence_transformers(repo_id),
    }


# An original passage used twice: repeated text gives many confident predictions in its second
# half, where position bugs are glaring. Positions beyond 256 matter because bf16 represents
# integers exactly only up to 256.
LONG_TEXT = (
    "The old lighthouse stood at the edge of the harbour for more than a century, and in that "
    "time it watched the town change around it. Fishing boats gave way to ferries, the wooden "
    "piers were rebuilt in concrete, and the narrow lanes behind the market filled with cafes "
    "and small shops. Every evening, the keeper climbed the spiral staircase, checked the lamp, "
    "and wrote a few lines in a logbook that had been kept since the first night the light was "
    "lit. The entries were short: the direction of the wind, the height of the waves, the ships "
    "that passed, and sometimes a note about a storm that kept the town awake. When the light "
    "was finally automated, the logbooks were moved to the town library, where students now "
    "read them to learn how the weather, the trade, and the people of the coast had changed "
    "over the years. Some of them noticed that the handwriting changed every few decades, as "
    "one keeper retired and another took over, but the habit of recording each night never "
    "stopped. In winter the storms were long and fierce, and the keepers wrote about waves "
    "breaking over the harbour wall, about boats that came home late, and about the lamp that "
    "had to be cleaned twice a night because of the salt. In summer the entries were calmer, "
    "describing clear evenings, visiting yachts, and children who came to watch the sunset from "
    "the rocks below the tower."
)
LONG_LENGTH = 512


def capture_long_decisions(repo_id: str) -> dict[str, np.ndarray]:
    """Float32 decisions and their margins on a long input, and Hugging Face's bf16 noise.

    Stores, for each position, float32's top-1 token and the gap between its top two logits,
    plus sigma: the RMS difference between Hugging Face's bf16 and float32 logits.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ids = AutoTokenizer.from_pretrained(repo_id)(LONG_TEXT + " " + LONG_TEXT).input_ids
    assert len(ids) >= LONG_LENGTH, f"long input has only {len(ids)} tokens"
    ids = ids[:LONG_LENGTH]
    model = AutoModelForCausalLM.from_pretrained(
        repo_id, dtype=torch.float32, attn_implementation="eager"
    )
    model = model.float().eval()
    x = torch.tensor([ids])
    with torch.no_grad():
        fp32 = model(x).logits[0]
        bf16 = model.to(torch.bfloat16)(x).logits[0].float()
    top2 = fp32.topk(2).values
    return {
        "long_input_ids": np.array(ids),
        "long_top1": fp32.argmax(-1).numpy(),
        "long_margin": (top2[:, 0] - top2[:, 1]).numpy(),
        "long_sigma": np.array(float((bf16 - fp32).pow(2).mean().sqrt())),
    }


# How far beyond a sliding window the input for `capture_window` runs.
WINDOW_MARGIN = 200


def capture_window(repo_id: str) -> dict[str, np.ndarray]:
    """Float32 outputs on an input longer than the model's sliding window, if it has one.

    Sliding-window attention only changes anything for inputs longer than its window, which no
    other reference input is for Gemma 3's 512 tokens. Returns nothing for a model without a
    window shorter than its context (nano-mistral's window exceeds it), and otherwise the
    final norm's output at every position, which is small, and the logits at a few positions
    on both sides of the window (the full logits of a large vocabulary would be hundreds of
    megabytes): `window_positions` and their `window_logits`.
    """
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    config = AutoConfig.from_pretrained(repo_id)
    config = getattr(config, "text_config", config)
    window = getattr(config, "sliding_window", None)
    layer_types = getattr(config, "layer_types", None) or []
    if (
        window is None
        or "sliding_attention" not in layer_types
        or window >= config.max_position_embeddings
    ):
        return {}

    length = window + WINDOW_MARGIN
    tok = AutoTokenizer.from_pretrained(repo_id)
    ids = tok(" ".join([LONG_TEXT] * (length // 200 + 1))).input_ids
    assert len(ids) >= length, f"window input has only {len(ids)} tokens"
    x = torch.tensor([ids[:length]])
    # Before the window (a few positions in, and its last position), at its edge, beyond it,
    # and the last position.
    positions = torch.tensor([100, window - 1, window, window + WINDOW_MARGIN // 2, length - 1])

    model = AutoModelForCausalLM.from_pretrained(
        repo_id, dtype=torch.float32, attn_implementation="eager"
    )
    model = model.float().eval()
    hidden = {}
    final_norm = decoder_parts(model)[2]
    handle = final_norm.register_forward_hook(
        lambda module, args, output: hidden.update(h=output[0].detach().float().numpy())
    )
    with torch.no_grad():
        logits = model(x, logits_to_keep=positions).logits[0]
    handle.remove()
    return {
        "window_input_ids": x[0].numpy(),
        "window_hidden": hidden["h"],
        "window_positions": positions.numpy(),
        "window_logits": logits.float().numpy(),
    }


def capture_gradients(model, input_ids) -> dict[str, np.ndarray]:
    """Gradients of the mean next-token cross-entropy, as `grad.<parameter name>`.

    Uses the loss transformers computes with `labels=input_ids`. Call this before anything
    converts `model` to another dtype.
    """
    model.zero_grad()
    model(input_ids, labels=input_ids).loss.backward()
    grads = {
        f"grad.{name}": param.grad.detach().float().numpy()
        for name, param in model.named_parameters()
        if param.grad is not None
    }
    model.zero_grad()
    return grads


def capture_hidden_gradients(model, input_ids) -> dict[str, np.ndarray]:
    """Gradients of sum(hidden * probe), for models without a language-model head.

    The probe is a fixed random array the shape of the final hidden states, stored as
    `grad_probe` so the JAX side uses the same one. Call before anything converts `model`
    to another dtype.
    """
    import torch

    model.zero_grad()
    hidden = model(input_ids).last_hidden_state[0]
    probe = np.random.default_rng(0).normal(size=tuple(hidden.shape)).astype(np.float32)
    (hidden * torch.from_numpy(probe)).sum().backward()
    grads = {
        f"grad.{name}": param.grad.detach().float().numpy()
        for name, param in model.named_parameters()
        if param.grad is not None
    }
    model.zero_grad()
    return {"grad_probe": probe, **grads}
