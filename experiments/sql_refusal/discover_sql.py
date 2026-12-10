"""Discover an SQL circuit with CircuitKIT's IB gates and a full-answer loss."""

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm.auto import trange

from run import save, sql_prompt


def encode_prompt_answer_batch(
    rows, tokenizer, template_kwargs, device, prompt_getter, answer_getter,
    answer_scope="full",
):
    """Teacher-force either the first answer token or the complete answer span."""
    if answer_scope not in {"single", "full"}:
        raise ValueError("answer_scope must be single or full")
    sequences, targets = [], []
    for row in rows:
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt_getter(row)}],
            tokenize=False, add_generation_prompt=True, **template_kwargs,
        )
        prefix = tokenizer.encode(prompt, add_special_tokens=False)
        answer = tokenizer.encode(answer_getter(row), add_special_tokens=False)
        if not prefix or not answer:
            raise ValueError("Each example must have a nonempty prompt and answer.")
        # Logits at the last prompt position predict the first answer token.
        selected_answer = answer if answer_scope == "full" else answer[:1]
        sequences.append(prefix + selected_answer[:-1])
        targets.append([-100] * (len(prefix) - 1) + selected_answer)
    width = max(map(len, sequences))
    pad = tokenizer.pad_token_id
    if pad is None:
        pad = tokenizer.eos_token_id
    if pad is None:
        raise ValueError("Tokenizer needs a padding or EOS token.")
    tokens = torch.tensor([s + [pad] * (width - len(s)) for s in sequences], device=device)
    attention = torch.tensor([[1] * len(s) + [0] * (width - len(s)) for s in sequences], device=device)
    labels = torch.tensor([s + [-100] * (width - len(s)) for s in targets], device=device)
    return tokens, attention, labels


def encode_batch(rows, tokenizer, template_kwargs, device):
    return encode_prompt_answer_batch(
        rows, tokenizer, template_kwargs, device,
        prompt_getter=sql_prompt, answer_getter=lambda row: row["answer"],
        answer_scope="full",
    )


def answer_loss(logits, labels, clean_log_probs=None):
    """Average over tokens within each query, then give every query equal weight."""
    mask = labels.ne(-100)
    selected = logits[mask].float()
    if clean_log_probs is None:
        losses = F.cross_entropy(selected, labels[mask], reduction="none")
    else:
        losses = F.kl_div(
            selected.log_softmax(-1), clean_log_probs, reduction="none", log_target=True,
        ).sum(-1)
    per_query = losses.split(mask.sum(-1).tolist())
    return torch.stack([query.mean() for query in per_query]).mean()


def fit_prompt_answer_batch(
    model, rows, args, template_kwargs, prompt_getter, answer_getter,
    answer_scope="full",
):
    from circuitkit.backends.ibcircuit.model_wrapper import IBHookedTransformer

    tokens, attention, labels = encode_prompt_answer_batch(
        rows, model.tokenizer, template_kwargs, args.device,
        prompt_getter, answer_getter, answer_scope,
    )
    ib = IBHookedTransformer(
        model, batch_size=len(rows), device=args.device, scope=args.scope, level="node",
    )
    optimizer = torch.optim.Adam(ib.get_trainable_parameters(), lr=args.lr)
    clean = None
    with torch.no_grad():
        baseline = model(tokens, attention_mask=attention)
        if args.loss == "kl":
            clean = baseline[labels.ne(-100)].float().log_softmax(-1)
        baseline_ce = answer_loss(baseline, labels).item()
        del baseline

    history = []
    progress = trange(
        1, args.steps + 1,
        desc=getattr(args, "progress_desc", "IBCircuit"),
        unit="step",
        leave=False,
    )
    for step in progress:
        optimizer.zero_grad(set_to_none=True)
        output, _, bottleneck = ib.forward_with_ib(tokens, attention_mask=attention)
        behavior = answer_loss(output.logits, labels, clean)
        total = behavior + args.beta * bottleneck
        if not torch.isfinite(total):
            raise FloatingPointError(f"Nonfinite IBCircuit loss at step {step}")
        total.backward()
        torch.nn.utils.clip_grad_norm_(ib.get_trainable_parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        history.append(dict(step=step, behavior=behavior.item(), bottleneck=bottleneck.item()))
    from sql_ib_stream import trained_node_scores
    scores, inactive = trained_node_scores(ib)
    return scores, dict(
        examples=len(rows), answer_tokens=int(labels.ne(-100).sum()),
        baseline_ce=baseline_ce, history=history, inactive_nodes=inactive,
    )


def fit_batch(model, rows, args, template_kwargs):
    if args.loss == "kl":
        from sql_ib_stream import fit_generated_batch
        scores, diagnostics = fit_generated_batch(model, rows, args, template_kwargs, sql_prompt)
    else:
        scores, diagnostics = fit_prompt_answer_batch(
            model, rows, args, template_kwargs, sql_prompt, lambda row: row["answer"], "full",
        )
    diagnostics["sql_tokens"] = diagnostics["answer_tokens"]
    return scores, diagnostics


def discover(args):
    for key, default in dict(max_tokens=5, max_new_tokens=512, temperature=1.0, num_samples=1).items():
        if not hasattr(args, key):
            setattr(args, key, default)
    if min(args.max_tokens, args.max_new_tokens, args.num_samples) < 1:
        raise ValueError("max_tokens, max_new_tokens and num_samples must be positive")
    if not math.isfinite(args.temperature) or args.temperature < 0:
        raise ValueError("temperature must be finite and nonnegative")
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if torch.device(args.device).type not in {"cpu", "cuda"}:
        raise ValueError("Use cpu or one CUDA device.")
    if min(args.steps, args.top_k) < 1 or min(args.examples, args.batch_size) < 2:
        raise ValueError("Use at least two examples per IB batch and positive steps and top-k.")
    if not math.isfinite(args.beta) or args.beta <= 0 or not math.isfinite(args.lr) or args.lr <= 0:
        raise ValueError("beta and lr must be positive and finite.")
    required = [args.run_dir / name for name in ("config.json", "splits.json")]
    missing = [path.name for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Training run {args.run_dir.resolve()} is missing {', '.join(missing)}. "
            "Pass the output directory of an existing run.py training run, or generate "
            "a checkpoint and its data split with run.py in a new output directory first."
        )
    config = json.loads(required[0].read_text(encoding="utf-8"))
    rows = json.loads(required[1].read_text(encoding="utf-8"))["sql"]["train"]
    if len(rows) < args.examples:
        raise ValueError(f"Requested {args.examples} SQL training rows, but only {len(rows)} are available.")
    indices = random.Random(args.seed).sample(range(len(rows)), args.examples)
    n_batches = math.ceil(len(indices) / args.batch_size)
    if len(indices) < 2 * n_batches:
        raise ValueError("Choose examples and batch size so every batch has at least two rows.")
    batches = [indices[i::n_batches] for i in range(n_batches)]
    step = args.checkpoint_step if args.checkpoint_step is not None else config["steps"]
    checkpoint = args.run_dir / args.arm / f"step-{step}"
    if not (checkpoint / "config.json").is_file():
        raise FileNotFoundError(f"No saved checkpoint at {checkpoint}")
    if args.output.exists():
        raise FileExistsError(args.output)
    from qwen35_bridge_compat import install_qwen35_bridge_compat
    install_qwen35_bridge_compat()
    import circuitkit as ck

    torch.manual_seed(args.seed)
    gpu = torch.device(args.device).type == "cuda"
    if gpu:
        torch.cuda.synchronize(args.device)
    start = time.perf_counter()
    model = ck.load_model(
        str(checkpoint.resolve()),
        dtype=config["dtype"],
        device=args.device,
        algorithm="ibcircuit",
    )
    model.eval()
    progress_path = args.output.with_suffix(".progress.json")
    progress_path.parent.mkdir(parents=True, exist_ok=True)
    if progress_path.is_file():
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        if progress["indices"] != indices:
            raise ValueError(f"Discovery progress uses different examples: {progress_path}")
        scores, histories = progress["node_scores"], progress["batches"]
    else:
        scores, histories = {}, []
    for batch_index, batch in enumerate(batches[len(histories):], start=len(histories) + 1):
        torch.manual_seed(args.seed + batch_index)
        args.progress_desc = f"SQL IBCircuit batch {batch_index}/{len(batches)}"
        batch_scores, diagnostics = fit_batch(
            model, [rows[i] for i in batch], args, config.get("chat_template_kwargs", {}),
        )
        for name, value in batch_scores.items():
            scores[name] = scores.get(name, 0.0) + value * len(batch) / len(indices)
        histories.append(dict(indices=batch, **diagnostics))
        save(progress_path, dict(indices=indices, node_scores=scores, batches=histories))
    if args.top_k > len(scores):
        raise ValueError(f"top-k={args.top_k} exceeds the {len(scores)} scored nodes")
    if gpu:
        torch.cuda.synchronize(args.device)
    seconds = time.perf_counter() - start
    result = dict(
        algorithm="ibcircuit", task="sql_full_answer", checkpoint=str(checkpoint.resolve()),
        answer_source="generated" if args.loss == "kl" else "dataset",
        scope=args.scope, loss=args.loss, beta=args.beta, lr=args.lr, seed=args.seed, device=args.device,
        node_scores=scores, selected=sorted(scores, key=scores.get, reverse=True)[:args.top_k],
        batches=histories, seconds=seconds, gpu_hours=seconds / 3600 if gpu else 0.0,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save(args.output, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--arm", choices=("base", "sql_only", "refusal_only", "joint"), default="sql_only")
    parser.add_argument("--checkpoint-step", type=int)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--scope", choices=("mlp", "heads", "both"), default="both")
    parser.add_argument("--loss", choices=("kl", "ce"), default="kl")
    parser.add_argument("--max-tokens", type=int, default=5, help="Response positions per KL chunk (not generation length)")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature; 0 selects greedy")
    parser.add_argument("--num-samples", type=int, default=1, help="Fixed teacher responses per prompt")
    parser.add_argument("--examples", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--beta", type=float, default=0.01)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    try:
        discover(parser.parse_args())
    except FileNotFoundError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
