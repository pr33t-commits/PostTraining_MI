"""Generated teacher trajectories and exact chunk accumulation for CircuitKIT IB.

Chunking bounds vocabulary tensors, not the transformer's full-prefix workspace.
The existing CircuitKIT noise/gradient semantics are deliberately unchanged.
"""
from contextlib import contextmanager, nullcontext

import torch
import torch.nn.functional as F


@contextmanager
def selected_projection(model, positions):
    """Gather [batch, chunk] hidden positions before the existing output head."""
    original = getattr(model, "original_model", None)
    head = original.get_output_embeddings() if original is not None else model.unembed
    if head is None:
        raise ValueError("Selected-position projection requires a language-model output head")

    def select(_module, inputs):
        hidden = inputs[0]
        indices = positions.to(hidden.device)
        batch = torch.arange(hidden.shape[0], device=hidden.device)[:, None]
        return (hidden[batch, indices], *inputs[1:])

    handle = head.register_forward_pre_hook(select)
    try:
        yield
    finally:
        handle.remove()


def forward_kwargs(model, attention):
    kwargs = dict(attention_mask=attention)
    if getattr(model, "original_model", None) is not None:
        kwargs["use_cache"] = False
    return kwargs


def projected_forward(model, tokens, attention, positions, ib=None):
    with selected_projection(model, positions):
        kwargs = forward_kwargs(model, attention)
        if ib is not None:
            output, _, compression = ib.forward_with_ib(tokens, **kwargs)
            return output.logits, compression
        output = model(tokens, **kwargs)
        return output if isinstance(output, torch.Tensor) else output.logits


def generate_trajectories(model, prompts, args, reference_lengths=None, regeneration_counts=None):
    """Full-vocabulary sampling, isolated from the global IB training RNG."""
    length_ratios = (2.5, 5.0, 10.0)
    rng = torch.Generator(device=args.device).manual_seed(args.seed)
    eos = model.tokenizer.eos_token_id
    samples = []
    with torch.no_grad():
        for _ in range(args.num_samples):
            responses = []
            sample_regenerations = []
            for prompt_index, prompt in enumerate(prompts):
                response = []
                regenerations = 0
                while True:
                    sequence = list(prompt)
                    response = []
                    for _ in range(args.max_new_tokens):
                        tokens = torch.tensor([sequence], device=args.device)
                        pos = torch.tensor([[len(sequence) - 1]], device=args.device)
                        logits = projected_forward(model, tokens, torch.ones_like(tokens), pos)[0, 0].float()
                        token = (logits.argmax() if args.temperature == 0 else
                                 torch.multinomial((logits / args.temperature).softmax(-1), 1, generator=rng)[0])
                        token = int(token)
                        response.append(token)
                        sequence.append(token)
                        if token == eos:
                            break
                    too_long = (reference_lengths is not None and len(response) >
                                length_ratios[regenerations] * reference_lengths[prompt_index])
                    if not too_long or regenerations >= len(length_ratios) - 1:
                        break
                    regenerations += 1
                responses.append(response)
                sample_regenerations.append(regenerations)
            samples.append(responses)
            if regeneration_counts is not None:
                regeneration_counts.append(sample_regenerations)
    return samples


def pack_sample(prompts, responses, pad, device):
    sequences = [p + r[:-1] for p, r in zip(prompts, responses)]
    width = max(map(len, sequences))
    tokens = torch.tensor([s + [pad] * (width - len(s)) for s in sequences], device=device)
    attention = torch.tensor([[1] * len(s) + [0] * (width - len(s)) for s in sequences], device=device)
    return tokens, attention


def chunks(prompts, responses, size, device):
    lengths = torch.tensor([len(r) for r in responses], device=device)
    starts = torch.tensor([len(p) - 1 for p in prompts], device=device)
    for start in range(0, int(lengths.max()), size):
        offset = torch.arange(start, min(start + size, int(lengths.max())), device=device)
        valid = offset[None, :] < lengths[:, None]
        positions = starts[:, None] + torch.minimum(offset[None, :], lengths[:, None] - 1)
        weights = valid.float() / lengths[:, None] / len(prompts)
        yield positions, weights


def prepare_teacher(model, prompts, samples, args):
    pad = model.tokenizer.pad_token_id
    if pad is None:
        pad = model.tokenizer.eos_token_id
    if pad is None:
        raise ValueError("Tokenizer needs a padding or EOS token")
    prepared = []
    baseline_ce = 0.0
    with torch.no_grad():
        for responses in samples:
            tokens, attention = pack_sample(prompts, responses, pad, args.device)
            teacher = []
            offset = 0
            for positions, weights in chunks(prompts, responses, args.max_tokens, args.device):
                logits = projected_forward(model, tokens, attention, positions)
                log_probs = logits.float().log_softmax(-1)
                targets = torch.tensor([
                    [r[min(t, len(r) - 1)] for t in range(offset, offset + positions.shape[1])]
                    for r in responses
                ], device=args.device)
                baseline_ce += float((-log_probs.gather(-1, targets[..., None]).squeeze(-1) * weights).sum()) / len(samples)
                teacher.append(log_probs.cpu())
                offset += positions.shape[1]
                del logits, log_probs
            prepared.append((tokens, attention, responses, teacher))
    return prepared, baseline_ce


def backward_chunks(model, ib, prompts, prepared, chunk_size, beta):
    """Accumulate an exact full-loss gradient; caller owns zero_grad/step."""
    behavior_value = compression_value = 0.0
    device = next(model.parameters()).device
    for tokens, attention, responses, teacher in prepared:
        cpu_state = torch.random.get_rng_state()
        cuda_state = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
        for index, (positions, weights) in enumerate(chunks(prompts, responses, chunk_size, tokens.device)):
            # Same input shape and RNG state reproduce the full noisy forward.
            torch.random.set_rng_state(cpu_state)
            if cuda_state is not None:
                torch.cuda.set_rng_state(cuda_state, device)
            offload = torch.autograd.graph.save_on_cpu(pin_memory=True) if device.type == "cuda" else nullcontext()
            with offload:
                logits, compression = projected_forward(model, tokens, attention, positions, ib)
                target = teacher[index].to(device)
                token_kl = F.kl_div(logits.float().log_softmax(-1), target,
                                    reduction="none", log_target=True).sum(-1)
                behavior = (token_kl * weights).sum() / len(prepared)
                total = behavior + (beta * compression / len(prepared) if index == 0 else 0)
            if not torch.isfinite(total):
                raise FloatingPointError("Nonfinite chunked IBCircuit loss")
            total.backward()
            behavior_value += float(behavior.detach())
            if index == 0:
                compression_value += float(compression.detach()) / len(prepared)
            # The backend retains its per-layer compression tensors after forward.
            ib._kl_losses.clear()
            del logits, target, token_kl, behavior, compression, total
    return behavior_value, compression_value


def trained_node_scores(ib):
    """Exclude nodes whose CircuitKIT hook never participated in backprop."""
    scores = ib.extract_node_scores()
    inactive = []
    for layer, weight in enumerate(ib.attn_ib_weights):
        if weight.grad is None:
            names = [f"A{layer}.{head}" for head in range(ib.n_heads)]
            inactive.extend(names)
            for name in names:
                scores.pop(name, None)
    for layer, weight in enumerate(ib.mlp_ib_weights):
        if weight.grad is None:
            name = f"MLP {layer}"
            inactive.append(name)
            scores.pop(name, None)
    return scores, inactive


def fit_generated_batch(model, rows, args, template_kwargs, prompt_getter):
    from circuitkit.backends.ibcircuit.model_wrapper import IBHookedTransformer
    from tqdm.auto import trange

    for key, default in dict(max_tokens=5, max_new_tokens=512, temperature=1.0, num_samples=1, seed=42).items():
        if not hasattr(args, key):
            setattr(args, key, default)
    prompts = [model.tokenizer.encode(model.tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt_getter(row)}], tokenize=False,
        add_generation_prompt=True, **template_kwargs), add_special_tokens=False) for row in rows]
    if any(not p for p in prompts):
        raise ValueError("Each prompt must have at least one token")
    gpu = torch.device(args.device).type == "cuda"
    if gpu:
        torch.cuda.reset_peak_memory_stats(args.device)
    reference_lengths = [
        max(1, len(model.tokenizer.encode(row["answer"], add_special_tokens=False)))
        for row in rows
    ]
    regeneration_counts = []
    samples = generate_trajectories(
        model, prompts, args, reference_lengths, regeneration_counts,
    )
    trajectory_lengths = [[len(response) for response in sample] for sample in samples]
    print(
        "SQL IBCircuit generated trajectory lengths (tokens): "
        f"{trajectory_lengths}; regenerations: {regeneration_counts}",
        flush=True,
    )
    prepared, baseline_ce = prepare_teacher(model, prompts, samples, args)
    ib = IBHookedTransformer(model, batch_size=len(rows), device=args.device, scope=args.scope, level="node")
    params = ib.get_trainable_parameters()
    optimizer = torch.optim.Adam(params, lr=args.lr)
    history = []
    for step in trange(1, args.steps + 1, desc=getattr(args, "progress_desc", "SQL IB"), leave=False):
        optimizer.zero_grad(set_to_none=True)
        behavior, compression = backward_chunks(model, ib, prompts, prepared, args.max_tokens, args.beta)
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        history.append(dict(step=step, behavior=behavior, bottleneck=compression))
    eos = model.tokenizer.eos_token_id
    scores, inactive = trained_node_scores(ib)
    return scores, dict(
        examples=len(rows), answer_tokens=sum(len(r) for sample in samples for r in sample),
        baseline_ce=baseline_ce, history=history,
        generation=dict(max_new_tokens=args.max_new_tokens, temperature=args.temperature,
                        num_samples=args.num_samples, seed=args.seed,
                        max_answer_length_ratios=[2.5, 5.0, 10.0], max_regenerations=2),
        trajectory_regenerations=regeneration_counts,
        max_tokens=args.max_tokens, activation_offload=gpu, inactive_nodes=inactive,
        trajectories=[[dict(token_ids=r, length=len(r), termination="eos" if r[-1] == eos else "cap")
                       for r in sample] for sample in samples],
        peak_cuda_memory_bytes=torch.cuda.max_memory_allocated(args.device) if gpu else None,
    )
